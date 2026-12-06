"""Train non-AI baselines and ML models, evaluate on the held-out test months.

Split (by time, never random):
  train = Jan-Sep 2023, val = Oct 2023 (early stopping + threshold choice),
  test  = Nov-Dec 2023 (touched once, for the final numbers).

Outputs: outputs/metrics.json, outputs/*.csv, outputs/figures/*.png, models/*.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (BOOKING_FEATURES, CAT_COLS, OPS_FEATURES, build_dataset)

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG, MOD = ROOT / "outputs", ROOT / "outputs" / "figures", ROOT / "models"
for p in (OUT, FIG, MOD):
    p.mkdir(parents=True, exist_ok=True)
SEED = 42
TOP_SHARE = 0.10  # ops can pre-position spare crew/aircraft for ~10% of flights

# reference palette (dataviz skill), fixed order
C = {"ops_lgbm": "#257de0", "booking_lgbm": "#f47230", "ops_logreg": "#00b894",
     "hist_rule": "#666666", "live_rule": "#6a4ce2", "always_on_time": "#b3b3b3"}
NAMES = {"always_on_time": "Always 'on time' (non-AI)",
         "hist_rule": "Historical-rate rule (non-AI)",
         "live_rule": "Live rule: hist. rate + recent airport delays (non-AI)",
         "ops_logreg": "Logistic regression (T-2h)",
         "booking_lgbm": "LightGBM, booking-time features",
         "ops_lgbm": "LightGBM (T-2h)  - chosen model"}


# ---------------------------------------------------------------- baselines
class HistoricalRateRule:
    """Non-AI rule an ops desk could keep in a spreadsheet: the delay rate of
    the same carrier x origin x scheduled hour in the training months, backing
    off to carrier x origin, then the overall rate when a cell is thin."""
    def __init__(self, min_n: int = 30):
        self.min_n = min_n

    def fit(self, df: pd.DataFrame):
        self.overall = df.delayed.mean()
        self.levels = []
        for keys in (["carrier", "origin", "sched_hour"], ["carrier", "origin"]):
            g = df.groupby(keys, observed=True).delayed.agg(["mean", "size"])
            self.levels.append((keys, g[g["size"] >= self.min_n]["mean"]))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = pd.Series(np.nan, index=df.index)
        for keys, rates in self.levels:
            idx = pd.MultiIndex.from_frame(df[keys].astype(object))
            vals = rates.reindex(idx).values
            p = p.fillna(pd.Series(vals, index=df.index))
        return p.fillna(self.overall).values


# ---------------------------------------------------------------- models
def make_logreg() -> Pipeline:
    num = [c for c in OPS_FEATURES if c not in CAT_COLS]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT_COLS),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num)])
    return Pipeline([("pre", pre),
                     ("lr", LogisticRegression(max_iter=2000, C=1.0))])


def fit_lgbm(tr, va, feats):
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63,
                           min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0,
                           random_state=SEED, verbose=-1)
    m.fit(tr[feats], tr.delayed, eval_set=[(va[feats], va.delayed)],
          eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


# ---------------------------------------------------------------- metrics
def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    return float(th[np.nanargmax(f1[:-1])])


def metrics(y, p, thr):
    y = np.asarray(y); p = np.asarray(p)
    pred = p >= thr
    tp = (pred & (y == 1)).sum()
    k = int(np.ceil(TOP_SHARE * len(p)))
    top = np.argsort(-p, kind="stable")[:k]
    const = p.std() == 0   # a constant score cannot rank flights: top-10% is undefined
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p) if p.std() > 0 else 0.5,
        "brier": brier_score_loss(y, p),
        "threshold": thr,
        "precision": tp / max(pred.sum(), 1),
        "recall": tp / max((y == 1).sum(), 1),
        "flagged_share": pred.mean(),
        "precision_top10": np.nan if const else y[top].mean(),
        "recall_top10": np.nan if const else y[top].sum() / max(y.sum(), 1),
    }


def day_bootstrap(df, p_a, p_b, n=300, seed=SEED):
    """95% CI of PR-AUC(a) - PR-AUC(b), resampling whole days (delays cluster by day)."""
    rng = np.random.default_rng(seed)
    days = df.sched_dt.dt.normalize().values
    uniq = np.unique(days)
    pos = {d: np.where(days == d)[0] for d in uniq}
    y = df.delayed.values
    diffs = []
    for _ in range(n):
        idx = np.concatenate([pos[d] for d in rng.choice(uniq, len(uniq))])
        diffs.append(average_precision_score(y[idx], p_a[idx]) -
                     average_precision_score(y[idx], p_b[idx]))
    return np.percentile(diffs, [2.5, 97.5]).tolist(), float(np.mean(diffs))


# ---------------------------------------------------------------- operational view
HOUR_BINS, HOUR_LABELS = [0, 9, 12, 15, 18, 24], ["5-9h", "9-12h", "12-15h", "15-18h", "18-24h"]


def _topk_daily(d, score, share=TOP_SHARE, by=("day", "origin")):
    """Each day and airport, flag the top `share` of that day's flights - a fixed daily
    alert budget per station, which is how an OCC desk is actually staffed."""
    g = d.assign(s=score).groupby(list(by), observed=True)["s"]
    r, n = g.rank(method="first", ascending=False), g.transform("size")
    flag = r <= np.ceil(share * n)
    y = d.delayed.values == 1
    return {"precision": float(y[flag].mean()), "recall": float(y[flag].sum() / y.sum()),
            "flagged_share": float(flag.mean())}


def daily_top10_bootstrap(te, preds, pairs=(("ops_lgbm", "hist_rule"), ("ops_lgbm", "live_rule"),
                                              ("ops_lgbm", "booking_lgbm")), n=300, seed=SEED):
    """95% CI for the gap in daily-per-airport top-10% precision, resampling whole days."""
    d = te.assign(day=te.sched_dt.dt.date, origin=te.origin.astype(str)).reset_index(drop=True)
    days = np.array(sorted(d.day.unique())); pos = {x: np.where(d.day.values == x)[0] for x in days}
    rng = np.random.default_rng(seed); out = {f"{a}-{b}": [] for a, b in pairs}
    for _ in range(n):
        pick = rng.choice(days, len(days)); idx = np.concatenate([pos[x] for x in pick])
        sub = d.iloc[idx].copy()
        sub["day"] = np.repeat(np.arange(len(pick)), [len(pos[x]) for x in pick])  # duplicates stay separate days
        for a, b in pairs:
            out[f"{a}-{b}"].append(_topk_daily(sub, preds[a][idx])["precision"] -
                                   _topk_daily(sub, preds[b][idx])["precision"])
    return {k: {"mean": float(np.mean(v)), "ci95": np.percentile(v, [2.5, 97.5]).tolist()} for k, v in out.items()}


def operational_view(te, preds):
    d = te.assign(day=te.sched_dt.dt.date, origin=te.origin.astype(str),
                  hour_bin=pd.cut(te.sched_hour, HOUR_BINS, labels=HOUR_LABELS))
    out = {"daily_top10_per_airport": {}, "by_hour": {}}
    for k in NAMES:
        if k == "always_on_time":
            continue
        out["daily_top10_per_airport"][k] = _topk_daily(d.assign(s=preds[k]), preds[k])
    # threshold-free, within each departure-hour bank
    for hb, g in d.groupby("hour_bin", observed=True):
        idx = g.index; pos = d.index.get_indexer(idx)
        row = {"n": int(len(g)), "base_rate": float(g.delayed.mean())}
        for k in ("hist_rule", "live_rule", "ops_logreg", "ops_lgbm"):
            p = preds[k][pos]
            row[k] = {"roc_auc": float(roc_auc_score(g.delayed, p)),
                      "pr_auc": float(average_precision_score(g.delayed, p)),
                      "pr_lift": float(average_precision_score(g.delayed, p) / g.delayed.mean()),
                      **{f"bank_{a}": b for a, b in
                         _topk_daily(g.assign(s=p), p, by=("day", "origin")).items()}}
        out["by_hour"][str(hb)] = row
    return out


# ---------------------------------------------------------------- main
def main():
    df = build_dataset()
    df = df[~df.cancelled].copy()   # cancellations are a different problem (see limitations)
    df["delayed"] = df.delayed.astype(int)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))

    preds_va, preds_te = {}, {}
    preds_va["always_on_time"] = np.zeros(len(va)); preds_te["always_on_time"] = np.zeros(len(te))

    rule = HistoricalRateRule().fit(tr)
    preds_va["hist_rule"], preds_te["hist_rule"] = rule.predict_proba(va), rule.predict_proba(te)
    # Non-AI rule that ALSO uses the real-time signal: a weighted average of the historical rate
    # and the share of flights delayed at the same airport in the last 3h. The single weight is
    # picked on October (like every threshold), then frozen. Separates "value of real-time data"
    # from "value of ML".
    def live(d, h, w):
        c = d.cong_share_delayed.values
        return np.where(np.isnan(c), h, (1 - w) * h + w * c)
    grid = np.round(np.arange(0, 1.01, 0.1), 1)
    LIVE_GRID = {float(w): float(average_precision_score(va.delayed, live(va, preds_va["hist_rule"], w))) for w in grid}
    LIVE_W = max(LIVE_GRID, key=LIVE_GRID.get)
    preds_va["live_rule"] = live(va, preds_va["hist_rule"], LIVE_W)
    preds_te["live_rule"] = live(te, preds_te["hist_rule"], LIVE_W)

    lr = make_logreg().fit(tr[OPS_FEATURES], tr.delayed)
    preds_va["ops_logreg"] = lr.predict_proba(va[OPS_FEATURES])[:, 1]
    preds_te["ops_logreg"] = lr.predict_proba(te[OPS_FEATURES])[:, 1]

    models = {}
    for name, feats in (("booking_lgbm", BOOKING_FEATURES), ("ops_lgbm", OPS_FEATURES)):
        m = fit_lgbm(tr, va, feats); models[name] = m
        preds_va[name] = m.predict_proba(va[feats])[:, 1]
        preds_te[name] = m.predict_proba(te[feats])[:, 1]

    # thresholds chosen on validation only (max F1), then frozen for test
    rows, res = [], {}
    for k in NAMES:
        thr = 0.5 if k == "always_on_time" else best_f1_threshold(va.delayed, preds_va[k])
        mv, mt = metrics(va.delayed, preds_va[k], thr), metrics(te.delayed, preds_te[k], thr)
        res[k] = {"val": mv, "test": mt}
        rows.append({"model": NAMES[k], **{f"test_{a}": b for a, b in mt.items()}})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "test_metrics.csv", index=False)

    ci, mean_diff = day_bootstrap(te, preds_te["ops_lgbm"], preds_te["hist_rule"])
    ci_lr, mean_lr = day_bootstrap(te, preds_te["ops_lgbm"], preds_te["ops_logreg"])
    ci_live, mean_live = day_bootstrap(te, preds_te["ops_lgbm"], preds_te["live_rule"])
    ci_live_h, mean_live_h = day_bootstrap(te, preds_te["live_rule"], preds_te["hist_rule"])
    ops_view = operational_view(te, preds_te)
    ops_view["live_rule_weight"] = LIVE_W
    ops_view["live_rule_weight_grid_val_prauc"] = LIVE_GRID
    ops_view["daily_top10_bootstrap"] = daily_top10_bootstrap(te, preds_te)
    pd.DataFrame({k: preds_te[k] for k in NAMES}, index=te.index).assign(
        sched_dt=te.sched_dt.values, origin=te.origin.astype(str).values,
        sched_hour=te.sched_hour.values, delayed=te.delayed.values).to_parquet(OUT / "test_predictions.parquet")

    # ------------- error analysis on test (chosen model)
    te = te.assign(p=preds_te["ops_lgbm"], p_rule=preds_te["hist_rule"])
    thr = res["ops_lgbm"]["val"]["threshold"]
    te["flag"] = te.p >= thr
    def seg(col, bins=None, labels=None):
        s = pd.cut(te[col], bins=bins, labels=labels) if bins is not None else te[col]
        g = te.groupby(s, observed=True)
        out = pd.DataFrame({
            "n": g.size(), "delay_rate": g.delayed.mean(),
            "pr_auc_model": g.apply(lambda d: average_precision_score(d.delayed, d.p) if d.delayed.nunique() > 1 else np.nan),
            "pr_auc_rule": g.apply(lambda d: average_precision_score(d.delayed, d.p_rule) if d.delayed.nunique() > 1 else np.nan),
            "recall_model": g.apply(lambda d: d.flag[d.delayed == 1].mean()),
        })
        return out
    seg_hour = seg("sched_hour", bins=[0, 9, 12, 15, 18, 24],
                   labels=["5-9h", "9-12h", "12-15h", "15-18h", "18-24h"])
    seg_hour.to_csv(OUT / "segment_by_hour.csv")
    seg_origin = seg("origin"); seg_origin.to_csv(OUT / "segment_by_origin.csv")
    seg_carrier = seg("carrier"); seg_carrier.to_csv(OUT / "segment_by_carrier.csv")
    te["delay_bucket"] = pd.cut(te.dep_delay, [14, 30, 60, 120, 10_000],
                                labels=["15-30 min", "30-60 min", "60-120 min", ">120 min"])
    recall_by_size = te[te.delayed == 1].groupby("delay_bucket", observed=True).flag.agg(["mean", "size"])
    recall_by_size.to_csv(OUT / "recall_by_delay_size.csv")
    # daily: does the model track bad days?
    daily = te.groupby(te.sched_dt.dt.date).agg(actual=("delayed", "mean"), predicted=("p", "mean"),
                                                rule=("p_rule", "mean"))
    daily.to_csv(OUT / "daily_rates.csv")

    # feature importance (mean |SHAP| on a test sample)
    m = models["ops_lgbm"]
    samp = te.sample(20000, random_state=SEED)
    contrib = m.booster_.predict(samp[OPS_FEATURES], pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=OPS_FEATURES).sort_values(ascending=False)
    imp.to_csv(OUT / "feature_importance_shap.csv", header=["mean_abs_shap"])

    # ------------- save models + metrics
    joblib.dump({"model": m, "features": OPS_FEATURES, "threshold": thr,
                 "categories": {c: list(tr[c].cat.categories) for c in CAT_COLS}},
                MOD / "ops_lgbm.joblib")
    summary = {
        "data": {"n_train": len(tr), "n_val": len(va), "n_test": len(te),
                 "delay_rate_train": tr.delayed.mean(), "delay_rate_val": va.delayed.mean(),
                 "delay_rate_test": te.delayed.mean(),
                 "n_cancelled_excluded": int(build_dataset().cancelled.sum())},
        "results": res,
        "bootstrap_prauc_diff_lgbm_minus_rule": {"mean": mean_diff, "ci95": ci},
        "bootstrap_prauc_diff_lgbm_minus_logreg": {"mean": mean_lr, "ci95": ci_lr},
        "bootstrap_prauc_diff_lgbm_minus_live_rule": {"mean": mean_live, "ci95": ci_live},
        "bootstrap_prauc_diff_live_rule_minus_hist_rule": {"mean": mean_live_h, "ci95": ci_live_h},
        "operational": ops_view,
        "lgbm_best_iteration": {k: int(v.best_iteration_) for k, v in models.items()},
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    make_figures(te, va, preds_te, res, imp, daily, recall_by_size, seg_hour, ops_view)
    print(table.round(3).to_string())
    print(json.dumps({k: summary[k] for k in ("data", "bootstrap_prauc_diff_lgbm_minus_rule",
                                              "bootstrap_prauc_diff_lgbm_minus_logreg",
                                              "lgbm_best_iteration")}, indent=1, default=float))


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors="#555555", labelsize=9)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8); ax.set_axisbelow(True)


def make_figures(te, va, preds_te, res, imp, daily, recall_by_size, seg_hour, ops):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    y = te.delayed.values

    # 1. precision-recall curves
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=160)
    for k in ["ops_lgbm", "booking_lgbm", "ops_logreg", "live_rule", "hist_rule"]:
        pr, rc, _ = precision_recall_curve(y, preds_te[k])
        ax.plot(rc, pr, color=C[k], lw=2, label=f"{NAMES[k]}  (PR-AUC {res[k]['test']['pr_auc']:.2f})")
    ax.axhline(y.mean(), color=C["always_on_time"], lw=1.5, ls="--",
               label=f"No-skill / base rate ({y.mean():.2f})")
    ax.set_xlabel("Recall (share of delayed flights caught)")
    ax.set_ylabel("Precision (share of alerts that were real delays)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Precision-recall on held-out Nov-Dec 2023", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "pr_curves.png"); plt.close(fig)

    # 2. calibration
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=160)
    for k in ["ops_lgbm", "hist_rule"]:
        b = pd.qcut(preds_te[k], 10, duplicates="drop")
        g = pd.DataFrame({"p": preds_te[k], "y": y}).groupby(b, observed=True).mean()
        ax.plot(g.p, g.y, "o-", color=C[k], lw=2, ms=6, label=NAMES[k])
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--", label="Perfect calibration")
    ax.set_xlabel("Predicted delay probability (decile mean)")
    ax.set_ylabel("Observed delay rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    _style(ax); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Calibration on test months", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "calibration.png"); plt.close(fig)

    # 3. feature importance
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=160)
    ax.barh(top.index, top.values, color=C["ops_lgbm"], height=0.6)
    ax.set_xlabel("Mean |SHAP| (log-odds contribution)"); _style(ax)
    ax.grid(axis="x", color="#eeeeee"); ax.grid(axis="y", visible=False)
    ax.set_title("What drives the T-2h model (top 12 features)", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png"); plt.close(fig)

    # 4. daily tracking
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    x = pd.to_datetime(daily.index)
    ax.plot(x, daily.actual, color="#191919", lw=2, label="Actual delay rate")
    ax.plot(x, daily.predicted, color=C["ops_lgbm"], lw=2, label="LightGBM T-2h (mean predicted)")
    ax.plot(x, daily.rule, color=C["hist_rule"], lw=2, ls="--", label="Historical-rate rule")
    ax.set_ylabel("Share of flights delayed >=15 min"); _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Daily delay rate, Nov-Dec 2023: the rule cannot see bad days", loc="left", fontsize=11)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "daily_tracking.png"); plt.close(fig)

    # 5. within-bank ranking quality by hour (threshold-free)
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=160)
    banks = list(ops["by_hour"].keys()); ks = ["hist_rule", "live_rule", "ops_lgbm"]; w = 0.26
    for j, k in enumerate(ks):
        vals = [ops["by_hour"][h][k]["pr_lift"] for h in banks]
        ax.bar(np.arange(len(banks)) + (j - 1) * w, vals, width=w - 0.03, color=C[k], label=NAMES[k])
    ax.axhline(1, color="#999999", lw=1, ls="--", label="No skill (lift = 1)")
    ax.set_xticks(np.arange(len(banks)), [f"{h}\n(base {ops['by_hour'][h]['base_rate']:.0%})" for h in banks])
    ax.set_ylabel("PR-AUC ÷ base rate (lift)"); _style(ax); ax.set_ylim(0, 2.6); ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.set_title("Ranking quality within each departure bank (no threshold involved)", loc="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(FIG / "bank_lift.png"); plt.close(fig)


if __name__ == "__main__":
    main()
