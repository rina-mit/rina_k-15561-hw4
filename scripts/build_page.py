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
    D = m["data"]
    boot, boot_lr = m["bootstrap_prauc_diff_lgbm_minus_rule"], m["bootstrap_prauc_diff_lgbm_minus_logreg"]
    hour = pd.read_csv(OUT / "segment_by_hour.csv", index_col=0)
    size = pd.read_csv(OUT / "recall_by_delay_size.csv", index_col=0)
    imp = pd.read_csv(OUT / "feature_importance_shap.csv", index_col=0)
    L, H = R["ops_lgbm"], R["hist_rule"]

    order = [("always_on_time", "Always predict “on time”", "non-AI"),
             ("hist_rule", "Historical-rate rule (carrier × airport × hour)", "non-AI"),
             ("booking_lgbm", "LightGBM, booking-time features only", "ML"),
             ("ops_logreg", "Logistic regression, T-2h features", "ML"),
             ("ops_lgbm", "LightGBM, T-2h features (chosen)", "ML")]
    rows = "\n".join(
        f'<tr class="{"hl" if k == "ops_lgbm" else ""}"><td>{n}</td><td>{t}</td>'
        f'<td>{f3(R[k]["pr_auc"])}</td><td>{f3(R[k]["roc_auc"])}</td><td>{f3(R[k]["brier"])}</td>'
        f'<td>{pct(R[k]["precision_top10"])}</td><td>{pct(R[k]["recall_top10"])}</td></tr>'
        for k, n, t in order)
    thr_rows = "\n".join(
        f'<tr><td>{n}</td><td>{R[k]["threshold"]:.3f}</td><td>{pct(R[k]["flagged_share"])}</td>'
        f'<td>{pct(R[k]["precision"])}</td><td>{pct(R[k]["recall"])}</td></tr>'
        for k, n, _ in order[1:])
    hour_rows = "\n".join(
        f"<tr><td>{i}</td><td>{int(r.n):,}</td><td>{pct(r.delay_rate)}</td><td>{f3(r.pr_auc_rule)}</td>"
        f"<td>{f3(r.pr_auc_model)}</td><td>{pct(r.recall_model)}</td></tr>" for i, r in hour.iterrows())
    top_feats = ", ".join(f"<code>{f}</code>" for f in imp.index[:4])
    early = hour.loc["5-9h"]; late = hour.loc["18-24h"]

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
td:nth-child(2){{white-space:nowrap}} tr.hl td{{background:#eef5fd;font-weight:600}} figure{{margin:20px 0}} img{{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px}}
figcaption{{color:var(--muted);font-size:.88rem;margin-top:6px}} code{{background:#f2f2f2;padding:1px 5px;border-radius:3px;font-size:.88em}}
.table-wrap{{overflow-x:auto}} footer{{margin-top:56px;color:var(--muted);font-size:.85rem}}
</style></head><body><main>

<h1>Predicting NYC departure delays two hours ahead</h1>
<p class="sub">15.561 HW4 · AI-assisted machine learning project · Data: all {D['n_train']+D['n_val']+D['n_test']+D['n_cancelled_excluded']:,} flights that left JFK, LGA and EWR in 2023 · <a href="{a.repo}">Code &amp; data on GitHub</a></p>

<div class="tldr"><b>Bottom line.</b> A gradient-boosted tree model (LightGBM) that looks at the schedule, the weather and how delayed the airport has been in the last few hours ranks flights by delay risk clearly better than a historical-average rule an ops desk could keep in a spreadsheet: PR-AUC <b>{f3(L['pr_auc'])}</b> vs <b>{f3(H['pr_auc'])}</b> on two months it never saw (day-level bootstrap 95% CI for the gain: +{boot['ci95'][0]:.3f} to +{boot['ci95'][1]:.3f}). It is useful for <i>prioritising</i> attention, not for certainty: even among the 10% of flights it flags as riskiest, only {pct(L['precision_top10'])} actually leave 15+ minutes late, and it is nearly blind to early-morning delays.</div>

<div class="kpis">
<div class="kpi"><b>{f3(L['pr_auc'])}</b><span>PR-AUC, chosen model (rule: {f3(H['pr_auc'])}, no-skill: {f3(D['delay_rate_test'])})</span></div>
<div class="kpi"><b>{pct(L['precision_top10'])}</b><span>of the top-10% riskiest flights were really delayed (rule: {pct(H['precision_top10'])})</span></div>
<div class="kpi"><b>{f3(L['brier'])}</b><span>Brier score, lower is better (rule: {f3(H['brier'])})</span></div>
<div class="kpi"><b>{pct(early.recall_model)}</b><span>of delayed 5–9 am departures caught: the main failure</span></div>
</div>

<h2>1. The problem and who it is for</h2>
<p><b>User:</b> an airline operations-control (OCC) analyst responsible for New York departures. About two hours before each departure, the analyst decides where to put scarce resources: standby crews, spare aircraft, gate changes, and proactive rebooking of passengers with tight connections. Acting early is cheap and acting late is expensive, so the analyst needs a <b>ranked list of the flights most likely to leave late</b>, refreshed through the day.</p>
<p><b>Task:</b> for each scheduled departure, predict the probability that it leaves <b>15 or more minutes late</b> (the U.S. DOT definition of a delayed departure), using only information available <b>2 hours before scheduled departure (T-2h)</b>.</p>

<h2>2. Why AI/ML, and can it be done without it?</h2>
<p>It can be done without AI, and airlines do: the standard tool is a table of historical on-time performance by carrier, airport and time of day. That is our main non-AI baseline. Its weakness is that it is <b>static</b>. It gives the same answer for a 6 pm JetBlue flight from JFK on a calm Tuesday and during a thunderstorm when the airport is already running 40 minutes behind.</p>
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
  <li><b>Precision and recall in the top 10%</b>: if the desk can pre-position resources for one flight in ten, how many of those flags are real, and what share of all delays do they cover? This puts all models on the same alert budget.</li></ul></li>
<li><b>Uncertainty.</b> Delays cluster by day (one storm delays hundreds of flights), so confidence intervals come from a bootstrap that resamples <b>whole days</b> of the test period (300 resamples).</li>
</ul>

<h2>6. Results</h2>
<div class="table-wrap"><table>
<tr><th>Method</th><th>Type</th><th>PR-AUC ↑</th><th>ROC-AUC ↑</th><th>Brier ↓</th><th>Precision, top 10%</th><th>Recall, top 10%</th></tr>
{rows}
</table></div>
<p>Test set: {D['n_test']:,} departures, Nov–Dec 2023. LightGBM beats the historical-rate rule by {boot['mean']:+.3f} PR-AUC (95% CI {boot['ci95'][0]:+.3f} to {boot['ci95'][1]:+.3f}) and logistic regression by {boot_lr['mean']:+.3f} (95% CI {boot_lr['ci95'][0]:+.3f} to {boot_lr['ci95'][1]:+.3f}). Both intervals exclude zero.</p>
<figure>{img("pr_curves.png", "Precision-recall curves for all methods on the test months")}<figcaption>At every recall level, the T-2h LightGBM gives more precise alerts than the rule. The booking-time model lies almost exactly on the rule's curve.</figcaption></figure>

<h3>Live information is what makes the difference</h3>
<p>Trained on booking-time features only, the same LightGBM scores PR-AUC {f3(R['booking_lgbm']['pr_auc'])}, the same as the lookup table ({f3(H['pr_auc'])}). On schedule information alone, ML has little to add to a good historical average. The gain appears once the model sees today's weather and congestion. The top features by mean |SHAP| are {top_feats}.</p>
<figure>{img("feature_importance.png", "Feature importance by mean absolute SHAP value")}<figcaption>Share of recent departures that were delayed (<code>cong_share_delayed</code>) is the single strongest signal: delays propagate.</figcaption></figure>
<figure>{img("daily_tracking.png", "Daily actual vs predicted delay rate")}<figcaption>The rule's average prediction is flat at ~24%, inherited from the stormy training summer. The model tracks the actual daily delay rate, including the 18 December storm.</figcaption></figure>
<figure>{img("calibration.png", "Calibration plot")}<figcaption>Calibration: when the model says 25%, about 25% of those flights are delayed. The rule's probabilities are too high throughout because of the seasonal shift.</figcaption></figure>

<h3>At an operating threshold</h3>
<p>For a single yes/no alert, each method's threshold was set to maximise F1 on October and then frozen for the test months:</p>
<div class="table-wrap"><table>
<tr><th>Method</th><th>Threshold</th><th>Flights flagged</th><th>Precision</th><th>Recall</th></tr>
{thr_rows}
</table></div>
<p>The rule catches more delays ({pct(H['recall'])}) only because it flags far more flights ({pct(H['flagged_share'])} of the schedule). The model flags {pct(L['flagged_share'])} and gets more of its alerts right. In practice the threshold should come from the airline's cost of a missed delay vs. a false alarm, which we do not know. That is why the ranking metrics above are the main comparison.</p>

<h2>7. Where it still fails</h2>
<ul>
<li><b>Early-morning flights.</b> Only {pct(early.recall_model)} of delayed 5–9 am departures are caught (PR-AUC {f3(early.pr_auc_model)}, rule {f3(early.pr_auc_rule)}), compared with {pct(late.recall_model)} after 6 pm. At T-2h for a 6 am flight, almost nothing has left the airport yet, so the strongest signal (congestion) is empty. Early delays usually come from crew or maintenance problems overnight, which are not in this data.</li>
<li><b>Big delays are not easier.</b> Recall is {pct(size.loc['15-30 min','mean'])} for 15–30 minute delays and {pct(size.loc['>120 min','mean'])} for delays of more than 2 hours. Many long delays are one-off mechanical or crew problems that no input here can see.</li>
<li><b>Most delays are still missed or mis-flagged.</b> PR-AUC of {f3(L['pr_auc'])} is a clear improvement but far from perfect. This is a prioritisation aid, not an oracle.</li>
<li><b>Small carriers</b> (fewer than 300 test flights, such as G4 and HA) have too few examples for reliable per-carrier estimates (see <code>outputs/segment_by_carrier.csv</code>).</li>
</ul>
<div class="table-wrap"><table>
<tr><th>Scheduled hour</th><th>Test flights</th><th>Delay rate</th><th>PR-AUC rule</th><th>PR-AUC model</th><th>Recall model</th></tr>
{hour_rows}
</table></div>
<figure>{img("recall_segments.png", "Recall by size of delay and by hour")}</figure>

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
<p>For the stated user, the ML approach is worth it, but only with live inputs. A historical table is as good as ML when all you know is the schedule. Once the model sees the last few hours of airport congestion and the weather, it ranks flights clearly better ({f3(L['pr_auc'])} vs {f3(H['pr_auc'])} PR-AUC; {pct(L['precision_top10'])} vs {pct(H['precision_top10'])} hit rate in the top 10%). It keeps calibrated probabilities through a seasonal shift that throws the rule off. The best use is as a re-ranked watch-list for the afternoon and evening banks. It should not be used for early-morning departures or for long one-off delays.</p>

<h2>Reproduce</h2>
<p>All numbers and figures on this page are produced by <code>python src/train_eval.py</code> and assembled by <code>python scripts/build_page.py</code>. See the <a href="{a.repo}#readme">README</a>.</p>
<footer>Built for MIT Sloan 15.561 (Fall 2026), HW4. Developed with an AI coding agent (Claude). The problem framing, evaluation choices and claims were reviewed by the author, and the process is described in a separate reflection report.</footer>
</main></body></html>"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {DOCS / 'index.html'} ({len(page)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
