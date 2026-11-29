import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { buildSync } from "esbuild";

// Use the existing Vite JSX compiler to exercise the actual rendered component.
const source = buildSync({
  entryPoints: ["src/HypothesisConfidence.jsx"],
  bundle: true,
  write: false,
  platform: "node",
  format: "cjs",
  external: ["react"],
}).outputFiles[0].text;
const compiled = { exports: {} };
new Function("require", "module", "exports", source)(
  createRequire(import.meta.url),
  compiled,
  compiled.exports,
);
const { HypothesisConfidence } = compiled.exports;
const render = (hypothesis) =>
  renderToStaticMarkup(React.createElement(HypothesisConfidence, { hypothesis }));

test("confidence is rendered as an integer percentage, not a decimal", () => {
  const html = render({ confidence_estimate: 0.8 });
  assert.match(html, /<strong>80%<\/strong>/);
  assert.match(html, /value="80"/);
  assert.doesNotMatch(html, /0\.8/);
});

test("zero and one are valid confidence bounds", () => {
  assert.match(render({ confidence_estimate: 0 }), /<strong>0%<\/strong>/);
  assert.match(render({ confidence_estimate: 1 }), /<strong>100%<\/strong>/);
  assert.match(render({ confidence_estimate: 0.856 }), /<strong>86%<\/strong>/);
});

test("unassessable estimates are not fabricated as zero percent", () => {
  const html = render({ confidence_estimate: null });
  assert.match(html, /Insufficient evidence/);
  assert.doesNotMatch(html, /<meter|\d+%/);
});

test("legacy hypotheses do not infer a number from their status or label", () => {
  const html = render({ status: "supported", confidence: "high" });
  assert.match(html, /Not assessed/);
  assert.doesNotMatch(html, /<meter|\d+%/);
});

test("malformed saved estimates do not render invalid percentages", () => {
  for (const confidence_estimate of [-1, 2, "0.8", false, NaN, Infinity]) {
    const html = render({ confidence_estimate });
    assert.match(html, /Not assessed/);
    assert.doesNotMatch(html, /<meter|\d+%/);
  }
});
