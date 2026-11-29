import React from "react";

export function confidenceEstimate(hypothesis) {
  const estimate = hypothesis.confidence_estimate;
  return typeof estimate === "number" &&
    Number.isFinite(estimate) &&
    estimate >= 0 &&
    estimate <= 1
    ? estimate
    : null;
}

export function HypothesisConfidence({ hypothesis }) {
  const estimate = hypothesis.confidence_estimate;
  const valid = confidenceEstimate(hypothesis) !== null;
  const percent = valid ? Math.round(estimate * 100) : null;
  const label = valid
    ? `${percent}%`
    : estimate === null
      ? "Insufficient evidence"
      : "Not assessed";

  return (
    <span
      className="hypothesis-confidence"
      title="Subjective agent confidence in the hypothesis; not a calibrated fault probability."
    >
      <span>Agent confidence</span>
      <strong>{label}</strong>
      {valid && (
        <meter
          min="0"
          max="100"
          value={percent}
          aria-label={`Agent confidence in this hypothesis: ${percent}%`}
        >
          {percent}%
        </meter>
      )}
    </span>
  );
}
