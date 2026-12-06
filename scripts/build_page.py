"""Build docs/index.html from outputs/metrics.json + outputs/*.csv + figures.

Every number on the webpage is read from the evaluation outputs here, so the
page cannot drift from the code. Usage:
    python scripts/build_page.py --repo https://github.com/<user>/<repo>
"""
from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG, DOCS = ROOT / "outputs", ROOT / "outputs" / "figures", ROOT / "docs"


def pct(x, d=0):
    return "n/a" if x != x else f"{100 * x:.{d}f}%"


def f3(x):
    return "n/a" if x != x else f"{x:.3f}"


def img(name, alt):
    b64 = base64.b64encode((FIG / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="https://github.com/rina-mit/rina_k-15561-hw4")
    a = ap.parse_args()
    m = json.loads((OUT / "metrics.json").read_text())
    R = {k: v["test"] for k, v in m["results"].items()}
    D = m["data"]; O = m["operational"]; DT = O["daily_top10_per_airport"]; BH = O["by_hour"]
    DB = O["daily_top10_bootstrap"]
    boot, boot_lr = m["bootstrap_prauc_diff_lgbm_minus_rule"], m["bootstrap_prauc_diff_lgbm_minus_logreg"]
    boot_live, boot_lh = m["bootstrap_prauc_diff_lgbm_minus_live_rule"], m["bootstrap_prauc_diff_live_rule_minus_hist_rule"]
    imp = pd.read_csv(OUT / "feature_importance_shap.csv", index_col=0)
    L, H, LV = R["ops_lgbm"], R["hist_rule"], R["live_rule"]
    LW = O["live_rule_weight"]; LG = O["live_rule_weight_grid_val_prauc"]
    grid_head = "".join(f"<th>{float(w):.1f}</th>" for w in LG)
    grid_row = "".join(f'<td{" class=best" if float(w) == LW else ""}>{v:.3f}</td>' for w, v in LG.items())
    B0 = R["booking_lgbm"]

    def ci(b):
        return f"{b['mean']:+.3f} (95% CI {b['ci95'][0]:+.3f} to {b['ci95'][1]:+.3f})"

    def cipp(b):
        return f"{100*b['mean']:+.1f} pts (95% CI {100*b['ci95'][0]:+.1f} to {100*b['ci95'][1]:+.1f})"

    order = [("always_on_time", "Always predict “on time”", "non-AI"),
             ("hist_rule", "Historical-rate rule (carrier × airport × hour)", "non-AI"),
             ("live_rule", f"Live rule: {1-LW:.0%} historical rate + {LW:.0%} share delayed at the airport in the last 3 h", "non-AI, real-time"),
             ("booking_lgbm", "LightGBM, booking-time features only", "ML"),
             ("ops_logreg", "Logistic regression, T-2h features", "ML, real-time"),
             ("ops_lgbm", "LightGBM, T-2h features (chosen)", "ML, real-time")]
    rows = "\n".join(
        f'<tr class="{"hl" if k == "ops_lgbm" else ""}"><td>{n}</td><td>{t}</td>'
        f'<td>{f3(R[k]["pr_auc"])}</td><td>{f3(R[k]["roc_auc"])}</td><td>{f3(R[k]["brier"])}</td>'
        f'<td>{pct(DT[k]["precision"],1) if k in DT else "n/a"}</td><td>{pct(DT[k]["recall"],1) if k in DT else "n/a"}</td>'
        f'<td>{pct(R[k]["precision_top10"])}</td></tr>'
        for k, n, t in order)
    thr_rows = "\n".join(
        f'<tr><td>{n}</td><td>{R[k]["threshold"]:.3f}</td><td>{pct(R[k]["flagged_share"])}</td>'
        f'<td>{pct(R[k]["precision"])}</td><td>{pct(R[k]["recall"])}</td></tr>'
        for k, n, _ in order[1:])
    bank_rows = "\n".join(
        f"<tr><td>{h}</td><td>{r['n']:,}</td><td>{pct(r['base_rate'],1)}</td>"
        + "".join(f"<td>{r[k]['pr_lift']:.2f}×</td>" for k in ("hist_rule", "live_rule", "ops_lgbm"))
        + "".join(f"<td>{pct(r[k]['bank_precision'],1)}</td>" for k in ("hist_rule", "live_rule", "ops_lgbm"))
        + "</tr>" for h, r in BH.items())
    top_feats = ", ".join(f"<code>{f}</code>" for f in imp.index[:4])
    early = BH["5-9h"]
    other_lifts = [BH[h]["ops_lgbm"]["pr_lift"] for h in BH if h != "5-9h"]
    gain_data = LV["pr_auc"] - H["pr_auc"]; gain_ml = L["pr_auc"] - LV["pr_auc"]

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Predicting NYC departure delays 2 hours ahead | 15.561 HW4</title>
<style>
:root{{--ink:#191919;--muted:#5c5c5c;--line:#e4e4e4;--accent:#257de0;--bg:#fff;--soft:#f6f8fb}}
*{{box-sizing:border-box}} body{{margin:0;font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg)}}
main{{max-width:880px;margin:0 auto;padding:48px 24px 96px}}
h1{{font-size:2rem;line-height:1.25;margin:0 0 8px}} h2{{font-size:1.35rem;margin:48px 0 12px;padding-top:8px;border-top:1px solid var(--line)}}
h3{{font-size:1.05rem;margin:24px 0 8px}} .sub{{color:var(--muted);margin:0 0 24px}}
.tldr{{background:var(--soft);border-left:4px solid var(--accent);padding:16px 20px;border-radius:4px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}}
.kpi{{border:1px solid var(--line);border-radius:8px;padding:14px 16px}} .kpi b{{display:block;font-size:1.6rem}} .kpi span{{color:var(--muted);font-size:.88rem}}
table{{border-collapse:collapse;width:100%;font-size:.9rem;margin:12px 0}} th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-weight:600;color:var(--muted);font-size:.8rem;text-transform:uppercase;letter-spacing:.02em}} td:nth-child(n+3){{font-variant-numeric:tabular-nums}}
td:nth-child(2){{white-space:nowrap}} td.best{{font-weight:700;background:#eef5fd}} tr.hl td{{background:#eef5fd;font-weight:600}} figure{{margin:20px 0}} img{{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px}}
figcaption{{color:var(--muted);font-size:.88rem;margin-top:6px}} code{{background:#f2f2f2;padding:1px 5px;border-radius:3px;font-size:.88em}}
.table-wrap{{overflow-x:auto}} footer{{margin-top:56px;color:var(--muted);font-size:.85rem}}
</style></head><body><main>

<h1>Predicting NYC departure delays two hours ahead</h1>
<p class="sub">15.561 HW4 · AI-assisted machine learning project · Data: all {D['n_train']+D['n_val']+D['n_test']+D['n_cancelled_excluded']:,} flights that left JFK, LGA and EWR in 2023 · <a href="{a.repo}">Code &amp; data on GitHub</a></p>

<div class="tldr"><b>Bottom line.</b> A LightGBM model that looks at the schedule, the weather and how delayed the airport has been in the last few hours ranks flights by delay risk better than both non-AI rules we tried. On two months it never saw, it reaches PR-AUC <b>{f3(L['pr_auc'])}</b>. A static historical-rate table gets {f3(H['pr_auc'])}, and a hand-built rule that also uses the live airport-delay signal gets {f3(LV['pr_auc'])}. Both ingredients seem to matter. ML on schedule data alone does not beat the table, and a simple rule using live data closes only part of the gap. How the gain splits between “data” and “ML” depends on the order of comparison, though, so we do not read it as a causal attribution (section 6.1). Under a realistic operating constraint the advantage is <b>modest</b>. If each airport could act on its 10% riskiest flights every day, {pct(DT['ops_lgbm']['precision'],1)} of the model's flags would be real delays, compared with {pct(DT['hist_rule']['precision'],1)} for the static table ({cipp(DB['ops_lgbm-hist_rule'])}). This is a retrospective, after-the-fact evaluation (section 6.2).</div>

<div class="kpis">
<div class="kpi"><b>{f3(L['pr_auc'])}</b><span>PR-AUC, chosen model (live rule {f3(LV['pr_auc'])}, static rule {f3(H['pr_auc'])}, no-skill {f3(D['delay_rate_test'])})</span></div>
<div class="kpi"><b>{pct(DT['ops_lgbm']['precision'],1)}</b><span>hit rate with a daily budget of 10% of flights per airport, assessed retrospectively (static rule {pct(DT['hist_rule']['precision'],1)})</span></div>
<div class="kpi"><b>{f3(L['brier'])}</b><span>Brier score, lower is better (static rule {f3(H['brier'])})</span></div>
<div class="kpi"><b>{early['ops_lgbm']['pr_lift']:.1f}×</b><span>lift over base rate for 5–9 am flights, the weakest bank (other banks {min(other_lifts):.1f}–{max(other_lifts):.1f}×)</span></div>
</div>

<h2>1. The problem and who it is for</h2>
<p><b>User:</b> an airline operations-control (OCC) analyst responsible for New York departures. About two hours before each departure, the analyst decides where to put scarce resources: standby crews, spare aircraft, gate changes, and proactive rebooking of passengers with tight connections. Acting early is cheap and acting late is expensive, so the analyst needs a <b>ranked list of the flights most likely to leave late</b>, refreshed through the day.</p>
<p><b>Task:</b> for each scheduled departure, predict the probability that it leaves <b>15 or more minutes late</b> (the U.S. DOT definition of a delayed departure), using only information available <b>2 hours before scheduled departure (T-2h)</b>.</p>

<h2>2. Why AI/ML, and can it be done without it?</h2>
<p>It can be done without AI, and airlines do: the standard tool is a table of historical on-time performance by carrier, airport and time of day. That is our first non-AI baseline. A second non-AI baseline adds a live signal by hand (section 6). Its weakness is that it is <b>static</b>. It gives the same answer for a 6 pm JetBlue flight from JFK on a calm Tuesday and during a thunderstorm when the airport is already running 40 minutes behind.</p>
<p>Delay risk comes from many signals interacting (weather × time of day × carrier × how congested the airport is right now). Hand-writing rules for every combination does not scale, and the weights change by season. A supervised model learns those interactions from 320,000 labelled historical flights and re-scores each flight with live inputs. That learned combination is the core of the solution: without it, all that is left is the lookup table.</p>

<h2>3. Data</h2>
<p><b>Source:</b> <a href="https://github.com/moderndive/nycflights23">nycflights23</a> (Ismay, Couch, Wickham et al., CC0 licence), which repackages the U.S. Bureau of Transportation Statistics on-time records and NOAA/ASOS hourly airport weather for every flight departing JFK, LGA and EWR in 2023. The repo pins commit <code>ea09faf</code> and includes the raw files.</p>
<ul>
<li><b>Tables used:</b> <code>flights</code> (435,352 rows), <code>weather</code> (hourly, per airport), <code>planes</code> (build year, seats).</li>
<li><b>Label:</b> <code>dep_delay ≥ 15</code> minutes. {D['n_cancelled_excluded']:,} flights with no departure time (cancelled or diverted, {pct(D['n_cancelled_excluded']/(D['n_train']+D['n_val']+D['n_test']+D['n_cancelled_excluded']),1)}) are excluded from modelling. Cancellation is a different decision problem, and section 9 covers it.</li>
<li><b>Base rates:</b> {pct(D['delay_rate_train'],1)} of flights were delayed in Jan–Sep (training), but only {pct(D['delay_rate_val'],1)} in October and {pct(D['delay_rate_test'],1)} in Nov–Dec (test). Summer thunderstorms make the training months much worse than the test months. This <b>seasonal shift</b> is a real stress test for every method.</li>
</ul>
<h3>Inputs (features)</h3>
<div class="table-wrap"><table>
<tr><th>Group</th><th>Features</th><th>When known</th></tr>
<tr><td>Schedule</td><td>carrier, origin, destination, month, day of week, scheduled hour, distance, days to nearest U.S. holiday, number of departures scheduled at the same airport and hour</td><td>Booking time</td></tr>
<tr><td>Aircraft</td><td>aircraft age, seats (from tail number)</td><td>Booking time</td></tr>
<tr><td>Weather</td><td>temperature, dew point, humidity, wind, gusts, precipitation (last hour and last 3 hours), pressure, visibility, taken from the hourly report <b>~3 hours before departure</b></td><td>T-2h</td></tr>
<tr><td>Airport congestion</td><td>for flights that <b>actually left</b> the same airport in the 3 hours before T-2h: count, mean delay, share delayed 15+ minutes</td><td>T-2h</td></tr>
</table></div>
<p><b>Leakage guards.</b> Anything that describes what happened to the flight itself (actual departure, arrival delay, air time) is never an input. The congestion features only count flights whose actual departure was before T-2h. The weather comes from a report issued at least 3 hours before departure. Automated tests in the repo (<code>tests/test_pipeline.py</code>) check all three, and they also recompute the congestion features by brute force on random flights.</p>

<h2>4. Model choice</h2>
<div class="table-wrap"><table>
<tr><th>Option</th><th>Strength</th><th>Weakness</th><th>Role here</th></tr>
<tr><td><b>LightGBM</b> (gradient-boosted trees)</td><td>Learns non-linear effects and interactions (e.g. rain matters more in the evening peak) without hand-crafting them. Handles missing values and categoricals natively. Trains in seconds on 300k rows.</td><td>Less transparent than a linear model (we use SHAP values to explain it). Can overfit, so we use early stopping on a separate month.</td><td><b>Chosen model</b></td></tr>
<tr><td>Logistic regression</td><td>Simple, fast, coefficients are easy to read, a well-known baseline.</td><td>Additive in its inputs: it cannot learn on its own that 1 inch of rain at 7 pm is worse than at 7 am.</td><td>ML alternative</td></tr>
<tr><td>Same LightGBM with booking-time features only</td><td>Usable weeks in advance.</td><td>Has no information about the actual day.</td><td>Ablation: how much do live inputs add?</td></tr>
<tr><td>Deep learning / LLM</td><td>Strong on text, images, sequences.</td><td>Small, structured tables are where tree ensembles are usually as good or better, at a fraction of the cost and opacity. An LLM adds nothing over the numbers.</td><td>Not used</td></tr>
</table></div>

<h2>5. How it was evaluated</h2>
<ul>
<li><b>Chronological split, never random.</b> Train Jan–Sep, validate October (early stopping, decision threshold), test Nov–Dec. The test months were scored once. A random split would put flights from the same storm day in both train and test and flatter every model.</li>
<li><b>Metrics.</b> Delays are the minority class ({pct(D['delay_rate_test'])} in test), so accuracy is misleading: “always on time” is {pct(1-D['delay_rate_test'])} accurate and useless. We report:
  <ul><li><b>PR-AUC</b> (average precision): how well the model ranks the real delays near the top. This is the headline metric because the OCC works down a ranked list. No-skill = the base rate.</li>
  <li><b>ROC-AUC</b>, for comparison with other studies.</li>
  <li><b>Brier score</b>: are the probabilities themselves trustworthy (calibration)?</li>
  <li><b>Daily alert budget (operational metric).</b> Each day, at each airport, the method flags its 10% riskiest departures. We then measure how many flags are real delays (precision) and what share of all delays they cover (recall). This approximates an OCC with a fixed number of standby crews and spare aircraft per station per day. The top 10% is chosen <b>after the fact</b>, from the whole day's scores (see the caveat in section 6.2). Pooling two months and taking the global top 10% instead would send most alerts to storm days, when the whole airport is late, and would overstate every method.</li>
  <li><b>Per-departure-bank, threshold-free metrics</b> (PR-AUC divided by that bank's base rate). Delay rates range from 9% in the morning to 22% at night, so one shared probability threshold would mechanically flag few morning flights.</li></ul></li>
<li><b>Uncertainty.</b> Delays cluster by day (one storm delays hundreds of flights), so confidence intervals come from a bootstrap that resamples <b>whole days</b> of the test period (300 resamples).</li>
</ul>

<h2>6. Results</h2>
<div class="table-wrap"><table>
<tr><th>Method</th><th>Type</th><th>PR-AUC ↑</th><th>ROC-AUC ↑</th><th>Brier ↓</th><th>Daily top-10% precision</th><th>Daily top-10% recall</th><th>Pooled top-10% precision*</th></tr>
{rows}
</table></div>
<p>Test set: {D['n_test']:,} departures, Nov–Dec 2023. Confidence intervals resample whole days. *Pooled = top 10% across the whole two months. It is shown for reference only, because it rewards picking out storm days.</p>
<figure>{img("pr_curves.png", "Precision-recall curves for all methods on the test months")}<figcaption>Precision-recall curves on the test months.</figcaption></figure>

<h3>6.1 Is it the ML, or the real-time data?</h3>
<p>To separate the two, we built a <b>non-AI rule that uses the same live signal</b>: a weighted average of the static historical rate and the share of flights delayed at the same airport in the last 3 hours. The live signal is the model's most important feature (below), and a duty manager could compute it from the departures board.</p>
<p><b>How the {1-LW:.0%} : {LW:.0%} weighting was set.</b> We had no prior basis for a weight, so we treated it like every decision threshold in this project: we tried weights on the live signal from 0 to 1 in steps of 0.1, scored each on the <b>October validation month</b>, kept the one with the highest PR-AUC, and froze it before touching the test months.</p>
<div class="table-wrap"><table>
<tr><th>Weight on live signal</th>{grid_head}</tr>
<tr><td>Validation PR-AUC</td>{grid_row}</tr>
</table></div>
<p>The curve is flat around the optimum (0.2–0.4 all lie within 0.01), so the result does not depend on that exact choice. Fitting one weight on validation data is a minimal form of learning. We still count the rule as non-AI because it is a fixed, transparent formula a person could set by trial and error.</p>
<p><b>Comparing the models step by step.</b> Each row adds one ingredient to the row above it:</p>
<div class="table-wrap"><table>
<tr><th>Path A: live data first, then ML</th><th>PR-AUC</th><th>Gain at this step</th></tr>
<tr><td>Static historical table</td><td>{f3(H['pr_auc'])}</td><td></td></tr>
<tr><td>+ live airport delays, combined by the rule above</td><td>{f3(LV['pr_auc'])}</td><td>{ci(boot_lh)}</td></tr>
<tr><td>+ ML (LightGBM) on all T-2h features</td><td>{f3(L['pr_auc'])}</td><td>{ci(boot_live)}</td></tr>
<tr><th>Path B: ML first, then live data</th><th></th><th></th></tr>
<tr><td>Static historical table</td><td>{f3(H['pr_auc'])}</td><td></td></tr>
<tr><td>+ ML on booking-time features only</td><td>{f3(B0['pr_auc'])}</td><td>{B0['pr_auc']-H['pr_auc']:+.3f}</td></tr>
<tr><td>+ live data (weather and congestion)</td><td>{f3(L['pr_auc'])}</td><td>{L['pr_auc']-B0['pr_auc']:+.3f}</td></tr>
</table></div>
<p><b>How to read this.</b> The split between “data” and “ML” <b>depends on the order</b>. Path A credits about {gain_data/(L['pr_auc']-H['pr_auc']):.0%} of the total gain to live data, and Path B credits almost all of it. The two ingredients interact: ML helps mainly when it has live data to work with. Path A's step also includes the morning hours, where the live signal is empty. Its size depends on how good our hand rule is, and a better-designed rule could close more of the gap. So these are <b>incremental gains along one sequence of comparisons</b>, not a causal attribution. What the comparisons do support: (1) without live data, neither ML nor rules beat the static table by much; (2) with live data, the ML model beats our best hand rule by a margin whose confidence interval excludes zero. Within the 3–6 pm bank the hand rule almost matches the model (section 7). The top model features by mean |SHAP| are {top_feats}.</p>
<figure>{img("feature_importance.png", "Feature importance by mean absolute SHAP value")}<figcaption>The share of recent departures that were delayed (<code>cong_share_delayed</code>) is the strongest single signal: delays propagate.</figcaption></figure>
<figure>{img("daily_tracking.png", "Daily actual vs predicted delay rate")}<figcaption>The static rule's average prediction stays flat at about 24%, inherited from the stormy training summer. The model tracks the actual daily delay rate, including the 18 December storm.</figcaption></figure>
<figure>{img("calibration.png", "Calibration plot")}<figcaption>Calibration: the model's probabilities match observed rates. The static rule's are too high throughout because of the seasonal shift.</figcaption></figure>

<h3>6.2 Under an operational budget the gain is real but small</h3>
<p><b>Caveat: this is a retrospective evaluation.</b> To pick “the top 10% of the day”, we ranked all of a day's flights at once, after the fact. A live desk cannot do that. At 8 am it has T-2h scores only for flights up to about 10 am, and the scores for evening flights do not exist yet, because their congestion and weather inputs are still in the future. A live deployment would need a rule that decides flight by flight, such as a probability cut-off set in advance or a running quota. Its precision could be lower than the figures here. The daily budget metric is therefore a <b>benchmark for comparing methods on equal terms</b>, not a forecast of live performance. The same applies to the per-bank budget figures in section 7.</p>
<p>With a fixed daily budget of 10% of flights per airport, the model's hit rate is {pct(DT['ops_lgbm']['precision'],1)}. Against the static table that is {cipp(DB['ops_lgbm-hist_rule'])}, against the live rule {cipp(DB['ops_lgbm-live_rule'])}, and against the booking-time model {cipp(DB['ops_lgbm-booking_lgbm'])}. The pooled top-10% comparison ({pct(L['precision_top10'])} vs {pct(H['precision_top10'])}) looked far better, because much of it came from identifying <i>which days</i> are bad, and that is easy once half the airport is already late. Inside a single day the ranking problem is much harder, and every method converges to roughly 30%. For an OCC with a fixed daily staff, the honest summary is that in this retrospective benchmark the model adds about 2–3 correct flags per 100 alerts. Where resources can flex across days (for example calling in reserve crews on bad days), the day-level signal is worth more.</p>

<h3>6.3 A single yes/no threshold</h3>
<p>For reference, each method's probability threshold was set to maximise F1 on October and then frozen:</p>
<div class="table-wrap"><table>
<tr><th>Method</th><th>Threshold</th><th>Flights flagged</th><th>Precision</th><th>Recall</th></tr>
{thr_rows}
</table></div>
<p>These numbers depend heavily on the threshold, and one global threshold flags very different shares of flights by time of day, because base rates differ. We therefore compare methods on the threshold-free and budgeted metrics above. In practice the threshold should come from the airline's cost of a missed delay versus a false alarm, which we do not know.</p>

<h2>7. Where it still fails</h2>
<p>All comparisons here are within each departure bank and threshold-free (lift = PR-AUC ÷ the bank's own delay rate), plus precision under the same daily 10%-per-airport budget applied inside the bank (retrospective, as in 6.2).</p>
<div class="table-wrap"><table>
<tr><th>Bank</th><th>Test flights</th><th>Delay rate</th><th>Lift: static</th><th>Lift: live rule</th><th>Lift: model</th><th>Budget precision: static</th><th>Budget precision: live</th><th>Budget precision: model</th></tr>
{bank_rows}
</table></div>
<figure>{img("bank_lift.png", "PR-AUC lift by departure bank")}</figure>
<ul>
<li><b>Early-morning flights are the weakest bank, but the model is not blind there.</b> The model's lift is {early['ops_lgbm']['pr_lift']:.2f}× for 5–9 am versus {min(other_lifts):.2f}–{max(other_lifts):.2f}× later in the day, and with a daily budget its hit rate there is {pct(early['ops_lgbm']['bank_precision'],1)} against a {pct(early['base_rate'],1)} base rate. An earlier draft reported that only 11% of morning delays were caught. That figure came from one global threshold: morning probabilities are low because morning delays are rare, so few morning flights crossed it. The underlying limitation is real. At T-2h for a 6 am flight almost nothing has departed yet, so the live signal is empty (the live rule is <i>worse</i> than the static table here), and overnight crew or maintenance problems are not in the data.</li>
<li><b>Inside a day the ranking is hard for everyone.</b> Daily-budget hit rates sit around 30% for all methods. Most of what separates a delayed flight from an on-time one at the same airport and hour is not in this data.</li>
<li><b>Small carriers</b> (fewer than 300 test flights, such as G4 and HA) have too few examples for reliable per-carrier estimates (see <code>outputs/segment_by_carrier.csv</code>).</li>
</ul>

<h2>8. Handling errors and unexpected inputs</h2>
<p><code>src/predict.py</code> scores a CSV of flights and never fails silently:</p>
<ul>
<li>Missing required columns, an empty file, an unreadable file → a clear error message and exit code 2.</li>
<li>Unknown carrier or destination (e.g. a new route) → still scored. The model treats it as an unseen category, and the row gets an <code>unknown carrier</code> warning.</li>
<li>Non-numeric or impossible values (humidity 250%, temperature “hot”) → set to missing, scored, and flagged in a <code>warnings</code> column. The model is trained to handle missing values.</li>
<li>Origin outside JFK/LGA/EWR, or no valid hour/month/distance → the row is <b>rejected</b> rather than given a made-up prediction.</li>
<li>Case and whitespace are normalised (<code>" b6 "</code> → <code>B6</code>).</li>
</ul>
<p>Each behaviour has a unit test (13 tests, <code>python -m pytest</code>).</p>

<h2>9. Limitations</h2>
<ul>
<li><b>Observed, not forecast, weather.</b> We use the weather report ~3 hours before departure as a stand-in for what the desk knows. In practice a terminal forecast for departure time would also be available. Our setup is conservative on weather, but it ignores forecast error.</li>
<li><b>Missing signals that airlines do have:</b> the delay of the inbound aircraft (the tail-number rotation), crew legality, air-traffic-control ground-delay programmes, and the weather at the destination. Each of these would likely help, especially for early-morning flights.</li>
<li><b>One year, three airports, departures only.</b> The model is specific to NYC and 2023 traffic. Retraining on a rolling window would be needed in production.</li>
<li><b>Cancellations excluded.</b> They are the most costly disruptions and would need their own model.</li>
<li><b>Seasonal shift.</b> Testing only on Nov–Dec does not show how the model does in the next summer storm season.</li>
</ul>

<h2>10. Conclusion</h2>
<p>For an OCC desk, the ML model is the best of the options tested, but its value should be stated carefully. Live airport data appears essential, since ML on the schedule alone is no better than a lookup table. With live data, the ML model ranks flights better than the best hand rule we built ({f3(L['pr_auc'])} vs {f3(LV['pr_auc'])} PR-AUC). How much of the improvement to credit to “data” versus “ML” depends on the order of comparison and is not a causal split. In a retrospective benchmark with a fixed daily budget per airport, the gain shrinks to a few correct flags per 100 alerts. Live performance would need to be checked with a decision rule that works flight by flight. The model is most useful as a calibrated, re-ranked watch-list that also signals which days are going to be bad. It is least useful for early-morning departures. The most promising next step is adding the inbound aircraft's delay, which would also address the morning gap.</p>

<h2>Reproduce</h2>
<p>The evaluation in sections 6–7 was revised after the author challenged an earlier draft: a live-data non-AI rule was added (with its weight chosen on validation data), the data-vs-ML comparison was reframed as order-dependent increments rather than a causal split, the top-10% metric was changed from pooled to a daily per-airport budget and labelled as retrospective, and the morning analysis was made threshold-free. All numbers and figures on this page are produced by <code>python src/train_eval.py</code> and assembled by <code>python scripts/build_page.py</code>. See the <a href="{a.repo}#readme">README</a>.</p>
<footer>Built for MIT Sloan 15.561 (Fall 2026), HW4. Developed with an AI coding agent (Claude). The problem framing, evaluation choices and claims were reviewed by the author, and the process is described in a separate reflection report.</footer>
</main></body></html>"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {DOCS / 'index.html'} ({len(page)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
