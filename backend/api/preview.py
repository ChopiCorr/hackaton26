"""Static chart preview built from the same data the API serves.

A quick way to eyeball the charts before the frontend exists, and a fallback for the
demo. Run from the repository root::

    python -m backend.api.preview

and open ``artifacts/preview/charts.html`` in a browser (internet needed for Chart.js).
"""

import json

from backend.analytics import config
from backend.api import series

OUT = config.ARTIFACTS_DIR / "preview" / "charts.html"

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Battery Evidence Charts</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root { --bg:#f7f7f5; --card:#fff; --ink:#1f2328; --muted:#6b7280; --line:#e5e7eb; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#16181c; --card:#1f2228; --ink:#e8e8e8; --muted:#9aa0a6; --line:#30343b; }
  }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width:1100px; margin:0 auto; padding:24px 16px 48px; }
  h1 { font-size:22px; margin:0 0 4px; }
  .sub { color:var(--muted); margin:0 0 20px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px;
          padding:16px; margin:0 0 16px; }
  .card h2 { font-size:16px; margin:0 0 2px; }
  .card p { color:var(--muted); margin:0 0 10px; font-size:13px; }
  .chart { position:relative; height:300px; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; }
  .kpi b { display:block; font-size:20px; }
  .kpi span { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<main>
  <h1>Battery evidence charts</h1>
  <p class="sub">Synthetic scenario on real BMW i3 drive cycles. Same data as /api/series/*.</p>

  <div class="card">
    <h2>ML healthy-baseline model</h2>
    <p id="model"></p>
    <div class="kpis" id="kpis"></div>
  </div>

  <div class="card">
    <h2>1. Heating above the healthy-baseline prediction, per module</h2>
    <p>Residual = measured minus predicted temperature rise per event (K). 0 = behaves as a
       healthy module. Dots = flagged by the anomaly detector. <span id="onset"></span></p>
    <div class="chart"><canvas id="ml"></canvas></div>
  </div>

  <div class="card">
    <h2>2. DC fast charging: heating relative to the median module</h2>
    <p>1.0 = normal. A module whose coolant stops flowing heats much more per kA&sup2;&middot;s.</p>
    <div class="chart"><canvas id="cooling"></canvas></div>
  </div>

  <div class="card">
    <h2>3. Cell CELLID voltage deviation per trip</h2>
    <p>Mean deviation from the module median (mV), with the 10th-90th percentile band of
       the other cells in the same module.</p>
    <div class="chart"><canvas id="cell"></canvas></div>
  </div>

  <div class="card">
    <h2>4. One overheated DC session (EVENT)</h2>
    <p>Module temperatures (left axis) and charging current (right axis).</p>
    <div class="chart"><canvas id="event"></canvas></div>
  </div>

  <div class="card">
    <h2>5. Displayed range extrapolated to 100 % SOC</h2>
    <p>The customer's symptom, weekly median.</p>
    <div class="chart"><canvas id="range"></canvas></div>
  </div>
</main>
<script>
const D = __DATA__;
const css = getComputedStyle(document.documentElement);
const ink = css.getPropertyValue('--muted').trim(), grid = css.getPropertyValue('--line').trim();
Chart.defaults.color = ink; Chart.defaults.borderColor = grid;
Chart.defaults.font.family = 'system-ui, sans-serif';
const RED = '#d6453d', GREY = '#9aa0a6', BLUE = '#2f6fdb';
const day = s => s.slice(0, 10);
const FOCUS = String(D.focus_module), MODS = D.modules.map(String);
const modColor = m => m === FOCUS ? RED : GREY;
const opts = (y, extra = {}) => ({ responsive: true, maintainAspectRatio: false,
  interaction: { mode: 'index', intersect: false },
  plugins: { legend: { position: 'bottom' } },
  scales: { x: { ticks: { maxTicksLimit: 12 } }, y: { title: { display: true, text: y } } },
  ...extra });

// Model card
const m = D.ml.model;
document.getElementById('model').textContent =
  m.heat_model + '. Trained on ' + m.training_window + '.';
const kpi = [['Hold-out R²', m.holdout_r2], ['Hold-out MAE', m.holdout_mae_k + ' K'],
  ['Naive MAE', m.holdout_mae_naive_mean_k + ' K'],
  ['ML onset, module ' + FOCUS, (D.ml.onset_by_module[FOCUS] || 'none').replace('T', ' ')]];
document.getElementById('kpis').innerHTML = kpi.map(
  ([k, v]) => `<div class="kpi"><b>${v}</b><span>${k}</span></div>`).join('');
document.getElementById('onset').textContent =
  'ML-detected onset for module ' + FOCUS + ': ' + (D.ml.onset_by_module[FOCUS] || 'none').replace('T', ' ') + '.';

// 1. ML residual
const ev = D.ml.events;
new Chart(document.getElementById('ml'), { type: 'line',
  data: { labels: ev.map(e => day(e.start) + ' ' + e.event_id),
    datasets: MODS.map(k => ({ label: 'module ' + k,
      data: ev.map(e => e.residual_k[k]), borderColor: modColor(k),
      borderWidth: k === FOCUS ? 2.5 : 1, tension: 0.2,
      pointRadius: ev.map(e => e.anomalous[k] ? 4 : 0),
      pointBackgroundColor: modColor(k) })) },
  options: opts('residual, K') });

// 2. Cooling
const cs = D.cooling.sessions;
new Chart(document.getElementById('cooling'), { type: 'line',
  data: { labels: cs.map(s => day(s.start) + ' ' + s.event_id),
    datasets: MODS.map(k => ({ label: 'module ' + k,
      data: cs.map(s => s.heating_vs_median[k]), borderColor: modColor(k),
      borderWidth: k === FOCUS ? 2.5 : 1, pointRadius: 3, pointBackgroundColor: modColor(k) })) },
  options: opts('heating / median module') });

// 3. Cell trend
const tr = D.cell.trips;
new Chart(document.getElementById('cell'), { type: 'line',
  data: { labels: tr.map(t => day(t.start)),
    datasets: [
      { label: 'peers p90', data: tr.map(t => t.peers_p90_mv), borderColor: grid,
        pointRadius: 0, fill: false },
      { label: 'peers p10', data: tr.map(t => t.peers_p10_mv), borderColor: grid,
        backgroundColor: 'rgba(154,160,166,0.2)', pointRadius: 0, fill: '-1' },
      { label: D.cell.cell, data: tr.map(t => t.cell_mean_dev_mv), borderColor: RED,
        borderWidth: 2.5, pointRadius: 2 } ] },
  options: opts('mV vs module median') });

// 4. Event
const E = D.event;
new Chart(document.getElementById('event'), { type: 'line',
  data: { labels: E.t.map(t => t.slice(11, 16)),
    datasets: [...E.modules.map(mm => ({ label: 'module ' + mm.module, data: mm.temp_c,
      borderColor: modColor(String(mm.module)), borderWidth: String(mm.module) === FOCUS ? 2.5 : 1,
      pointRadius: 0, yAxisID: 'y' })),
      { label: 'current, A', data: E.pack_current_a, borderColor: BLUE, borderDash: [4, 4],
        pointRadius: 0, yAxisID: 'y1' }] },
  options: opts('degC', { scales: { x: { ticks: { maxTicksLimit: 12 } },
    y: { title: { display: true, text: 'degC' } },
    y1: { position: 'right', grid: { drawOnChartArea: false },
          title: { display: true, text: 'A' } } } }) });

// 5. Range
const w = D.range.weeks;
new Chart(document.getElementById('range'), { type: 'line',
  data: { labels: w.map(x => x.week), datasets: [{ label: 'km at 100% SOC',
    data: w.map(x => x.km), borderColor: BLUE, pointRadius: 3 }] },
  options: opts('km') });
</script>
</body>
</html>
"""


def build() -> str:
    events = series.events()["events"]
    event = next(e["event_id"] for e in reversed(events) if e["type"] == "dcfc")
    from backend.analytics import config

    data = {
        "modules": list(range(1, config.N_MODULES + 1)),
        "focus_module": series.flagged_cell()[0],
        "ml": series.ml_trend(),
        "cooling": series.cooling_trend(),
        "cell": series.cell_trend(),
        "event": series.event_series(event, max_points=300),
        "range": series.range_trend(),
    }
    html = (
        PAGE.replace("__DATA__", json.dumps(data))
        .replace("(EVENT)", f"({event})")
        .replace("CELLID", "m{}c{}".format(*series.flagged_cell()))
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    return str(OUT)


if __name__ == "__main__":
    print(f"saved: {build()}")
