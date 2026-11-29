import React, { useState } from "react";
import { Activity } from "lucide-react";
import { eventNames, useData } from "./data";
import { labelFor, millis, timeLabel } from "./log";

const colors = ["#e16f39", "#247c93", "#9481b3"];
function SeriesChart({ times, lines, unit }) {
  const [point, setPoint] = useState(null);
  const values = lines.flatMap((line) => line.values.filter(Number.isFinite));
  if (!values.length) return <p>No samples available.</p>;
  const min = Math.min(...values),
    max = Math.max(...values);
  const padding =
    min === max ? Math.max(Math.abs(min) * 0.01, 0.01) : (max - min) * 0.06;
  const low = min - padding,
    high = max + padding;
  const precision = Math.min(
    6,
    Math.max(0, 1 - Math.floor(Math.log10((high - low) / 4))),
  );
  // Space samples by elapsed time so gaps in the recording keep their true duration.
  const start = millis(times[0]),
    elapsed = times.map((t) => (millis(t) - start) / 1000);
  const duration = Math.max(0.001, elapsed.at(-1));
  const axisUnit = duration < 120 ? "s" : "min";
  const scale = axisUnit === "s" ? 1 : 60;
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
          lines.map((l) => l.name).join(" and ") + " over elapsed time, " + unit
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
                {Number(v.toFixed(precision))}
              </text>
            </g>
          );
        })}
        {[0, 1, 2, 3, 4].map((j) => (
          <text key={j} x={52 + j * 159} y="189" textAnchor="middle">
            {Number(((duration * j) / (4 * scale)).toFixed(1))} {axisUnit}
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
        {times.length === 1 &&
          lines.map(
            (l, k) =>
              Number.isFinite(l.values[0]) && (
                <circle
                  key={l.name}
                  cx={x(0)}
                  cy={y(l.values[0])}
                  r="4"
                  fill={colors[k]}
                />
              ),
          )}
        {i !== null && (
          <line x1={x(i)} x2={x(i)} y1="20" y2="166" stroke="#415555" />
        )}
      </svg>
      <div className="readout">
        {i !== null
          ? timeLabel(times[i]) +
            " · " +
            lines
              .map((l) => l.name + " " + (l.values[i] ?? "—") + " " + unit)
              .join(" · ")
          : "Elapsed time (" + axisUnit + ") · " + unit}
      </div>
    </div>
  );
}

export function Telemetry({ log, events, id, select, day, focus }) {
  const channels = log.signals.channels;
  const [channelIndex, setChannel] = useState(0);
  const channel = channels[channelIndex];
  const chart = useData(
    id
      ? "logs/" +
          log.logId +
          "/chart?event_id=" +
          encodeURIComponent(id) +
          "&channel=" +
          channelIndex +
          "&day=" +
          encodeURIComponent(day)
      : null,
  );
  const times = chart.data?.t || [],
    values = chart.data?.values || [];
  const baseline = useData(
    log.caseId && !log.agentNote
      ? "series/ml?module=" +
          focus +
          "&case_id=" +
          encodeURIComponent(log.caseId)
      : null,
  );
  const score = baseline.data?.events.find((e) => e.event_id === id);
  const name = labelFor(channel),
    unit = channel.unit === "degC" ? "°C" : channel.unit;
  return (
    <section className="card chart-card">
      <div className="eyebrow">
        <Activity size={16} /> SIGNAL ANALYSIS
      </div>
      <h2>Event telemetry</h2>
      <div className="chart-selects">
        <label>
          Drive or charge
          <select value={id || ""} onChange={(e) => select(e.target.value)}>
            {events.map((e) => (
              <option value={e.event_id} key={e.event_id}>
                {e.event_id} · {eventNames[e.type]}
              </option>
            ))}
          </select>
        </label>
        <label>
          Measurement
          <select
            value={channelIndex}
            onChange={(e) => setChannel(Number(e.target.value))}
          >
            {channels.map((c, i) => (
              <option value={i} key={i}>
                {labelFor(c)} ({c.unit === "degC" ? "°C" : c.unit})
              </option>
            ))}
          </select>
        </label>
      </div>
      {!chart.data && (
        <p role="status">{chart.error || "Loading measurements…"}</p>
      )}
      <SeriesChart
        key={[id, day, channelIndex].join("/")}
        times={times}
        lines={[{ name, values }]}
        unit={unit}
      />
      {times.length > 0 && (
        <footer>
          {timeLabel(times[0])} — {timeLabel(times.at(-1))}
          <span>{log.source.kind}</span>
        </footer>
      )}
      {score && (
        <div className="baseline">
          <strong>Temperature rise · Module {focus} · full event</strong>
          <span>
            {score.measured_rise_k[focus]} K measured /{" "}
            {score.predicted_rise_k[focus]} K expected
          </span>
          <b>
            {score.residual_k[focus]} K difference from prediction ·{" "}
            {score.anomalous[focus]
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
        <p role="status">
          The healthy-baseline comparison is unavailable for this log.
        </p>
      )}
    </section>
  );
}
