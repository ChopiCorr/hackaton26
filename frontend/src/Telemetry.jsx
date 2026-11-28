import React, { useState } from "react";
import { Activity, Clock3 } from "lucide-react";
import { useData, eventNames, fmtDate, shortTime } from "./data";

const colors = ["#e16f39", "#247c93", "#9481b3"];
function SeriesChart({ times, lines, unit }) {
  const [point, setPoint] = useState(null);
  const values = lines.flatMap((line) => line.values.filter(Number.isFinite));
  if (!values.length) return <p>No samples available.</p>;
  const low = Math.floor(Math.min(...values)),
    high = Math.max(low + 1, Math.ceil(Math.max(...values)));
  // Space samples by elapsed time so gaps in the recording keep their true duration.
  const start = Date.parse(times[0]),
    elapsed = times.map((t) => (Date.parse(t) - start) / 60000);
  const duration = Math.max(0.001, elapsed.at(-1));
  const x = (i) => 52 + (elapsed[i] / duration) * 636;
  const y = (v) => 166 - ((v - low) / (high - low)) * 140;
  const i = point == null ? null : Math.min(times.length - 1, point);
  return (
    <div className="plot">
      <div className="legend">
        {lines.map((l, k) => (
          <span key={l.name}>
            <i style={{ background: colors[k] }} />
            {l.name}
          </span>
        ))}
      </div>
      <svg
        viewBox="0 0 710 198"
        role="img"
        aria-label={
          lines.map((l) => l.name).join(" and ") +
          " over elapsed minutes, " +
          unit
        }
        onPointerMove={(e) => {
          const svg = e.currentTarget;
          const p = svg.createSVGPoint();
          p.x = e.clientX;
          p.y = e.clientY;
          const coord = p.matrixTransform(svg.getScreenCTM().inverse()).x;
          setPoint(
            elapsed.reduce(
              (best, _, j) =>
                Math.abs(x(j) - coord) < Math.abs(x(best) - coord) ? j : best,
              0,
            ),
          );
        }}
        onPointerLeave={() => setPoint(null)}
      >
        {[0, 1, 2, 3, 4].map((j) => {
          const v = low + ((high - low) * j) / 4;
          return (
            <g key={j}>
              <line
                x1="52"
                x2="688"
                y1={y(v)}
                y2={y(v)}
                stroke="#e2e6e3"
                strokeDasharray="4 4"
              />
              <text x="43" y={y(v) + 4} textAnchor="end">
                {Number(v.toFixed(1))}
              </text>
            </g>
          );
        })}
        {[0, 1, 2, 3, 4].map((j) => (
          <text key={j} x={52 + j * 159} y="189" textAnchor="middle">
            {Math.round((duration * j) / 4)} min
          </text>
        ))}
        {lines.map((l, k) => (
          <path
            key={l.name}
            fill="none"
            stroke={colors[k]}
            strokeWidth="2.4"
            strokeLinejoin="round"
            d={l.values
              .map((v, j) =>
                Number.isFinite(v)
                  ? (j && Number.isFinite(l.values[j - 1]) ? "L" : "M") +
                    x(j).toFixed(1) +
                    " " +
                    y(v).toFixed(1)
                  : "",
              )
              .join(" ")}
          />
        ))}
        {i !== null && (
          <line x1={x(i)} x2={x(i)} y1="20" y2="166" stroke="#415555" />
        )}
      </svg>
      <div className="readout">
        {i !== null
          ? shortTime(times[i]) +
            " · " +
            lines
              .map((l) => l.name + " " + (l.values[i] ?? "—") + " " + unit)
              .join(" · ")
          : "Elapsed time (min) · " + unit}
      </div>
    </div>
  );
}

export function Telemetry({ events, id, select, flag }) {
  const [mode, setMode] = useState("Thermal");
  const { data, error } = useData(
    id &&
      "series/event/" +
        encodeURIComponent(id) +
        "?module=" +
        flag.module +
        "&cell=" +
        flag.cell,
  );
  const baseline = useData("series/ml?module=" + flag.module);
  const eventScore = baseline.data?.events.find((e) => e.event_id === id);
  let lines = [],
    unit = "";
  if (data) {
    const focus = data.modules.find((m) => m.module === flag.module);
    if (mode === "Thermal") {
      unit = "°C";
      lines = [
        { name: "Module " + flag.module, values: focus.temp_c },
        { name: "Coolant inlet", values: data.coolant_in_c },
      ];
    } else if (mode === "Cell voltage") {
      unit = "mV";
      lines = [
        {
          name: data.cell.id + " vs module median",
          values: data.cell.deviation_mv,
        },
      ];
    } else {
      unit = "A";
      lines = [{ name: "Pack current", values: data.pack_current_a }];
    }
  }
  return (
    <section className="card chart-card">
      <div className="card-head">
        <div>
          <div className="eyebrow">
            <Activity size={15} /> SIGNAL ANALYSIS
          </div>
          <h2>Event telemetry</h2>
        </div>
        <select
          aria-label="Telemetry event"
          value={id || ""}
          onChange={(e) => select(e.target.value)}
        >
          {events
            .slice()
            .reverse()
            .map((e) => (
              <option key={e.event_id} value={e.event_id}>
                {e.event_id} · {eventNames[e.type]}
              </option>
            ))}
        </select>
      </div>
      <div className="segments">
        {["Thermal", "Cell voltage", "Pack current"].map((s) => (
          <button aria-pressed={s === mode} key={s} onClick={() => setMode(s)}>
            {s}
          </button>
        ))}
      </div>
      {data ? (
        <SeriesChart key={id + mode} times={data.t} lines={lines} unit={unit} />
      ) : (
        <p role="status">{error || "Loading signal samples…"}</p>
      )}
      {eventScore && (
        <div className="baseline">
          <strong>Healthy baseline · Module {flag.module}</strong>
          <span>
            Temperature rise: {eventScore.measured_rise_k[flag.module]} K
            observed / {eventScore.predicted_rise_k[flag.module]} K expected
          </span>
          <b>
            {eventScore.residual_k[flag.module]} K residual ·{" "}
            {eventScore.anomalous[flag.module]
              ? "Flagged anomaly"
              : "Within detector threshold"}
          </b>
          <small>
            Holdout MAE {baseline.data.model.holdout_mae_k} K · R²{" "}
            {baseline.data.model.holdout_r2}
          </small>
        </div>
      )}
      {baseline.error && (
        <p role="status">Baseline unavailable: {baseline.error}</p>
      )}
      {data && (
        <footer>
          <Clock3 size={14} />
          {fmtDate(data.start)} · {shortTime(data.start)}–{shortTime(data.end)}{" "}
          <span>Synthetic telemetry</span>
        </footer>
      )}
    </section>
  );
}
