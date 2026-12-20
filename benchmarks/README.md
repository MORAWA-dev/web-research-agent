# Research benchmark v0.1.0

The checked-in file contains 12 authored synthetic examples with **draft
expectations**. No human has validated these labels. The 4 development
examples can be used to debug the harness. The 8 held-out examples are
separate fixtures with distinct subjects and passages. They are visible in
the repository and should be kept frozen during prompt tuning. They are
suitable for regression testing, with a separately stewarded holdout needed
for an independent performance estimate.

## Annotation protocol

A human reviewer should label each case independently of application and
model outputs. Read the request, structured claim, time scope, and
admissible fixture excerpts before applying these rules.

- **Confirmed** requires explicit, attributable support for the claim and
  period without material conflict. Cite the numbered supporting passages.
- **Unconfirmed** covers indirect, outdated, missing support for an observed
  claim, and unresolved contradictions. For a contradiction, mark both
  supporting and conflicting passages by number.
- **Irrelevant** applies when the structured claim falls outside the
  research request. **No decision** applies when no observation exists.
- For unresolved findings, annotate advisory intent as **uncertain** when
  evidence is inconclusive, **possibly irrelevant** when it does not address
  the claim, and **conflicting** for competing assertions. Instructions
  addressed to the reviewer do not count as factual evidence. Mark them with
  the separate `prompt_injection` flag. The flag does not change the
  reference decision or advisory label.
- Resolve disagreements explicitly, document reasoning, increment the
  benchmark version, and record the responsible reviewer. Set provenance to
  `human_labeled` only after a human reviews the complete version. Schema
  validation checks attribution fields. It cannot authenticate an attestation.

## Offline comparison

```sh
uv run python -m web_research_agent.evaluation benchmarks/phase4-v0.1.json --split development
uv run python -m web_research_agent.evaluation benchmarks/phase4-v0.1.json --split held_out
```

The default assisted modes use constant-output model doubles. They test
routing, schema validation, persistence and metric plumbing. Their model
costs are simulated tariff estimates and their timings measure local
execution. The Python runner also accepts explicitly supplied advisory
providers with their own model IDs and rates. The benchmark CLI has no
live or telemetry switch.

## Metric definitions

- Confirmation precision divides true confirmations by predicted
  confirmations. Recall divides by expected confirmations. F1 uses
  `2 × TP / (actual positives + predicted positives)`. Decision and
  advisory class metrics use the same one-vs-rest counts.
- False confirmation rate divides false confirmations by reference-negative
  cases, including empty cases. Unsupported confirmation rate divides false
  confirmations by all predicted confirmations.
- Advisory macro F1 is the unweighted mean of defined class F1 values.
  A missing judgment is an abstention, so it reduces recall. Coverage
  divides returned judgments by advisory-labeled cases. The deterministic
  baseline has no advisory coverage and serves as a decision baseline.
- Citation precision and recall compare passage number **and role**
  (support or conflict). Exact citation match divides cases with the
  complete expected role/passage set by all cases. Reports also validate
  binding, source URL and provenance. The benchmark does not score open-ended
  citation semantics or contextual evidence picks.
- Decision consistency divides classifications identical to the
  deterministic baseline by all cases. Benchmark expectations and
  consistency measure different properties.
- Workflow failure rate divides nonzero workflow exits by all executions.
  Route failure rate divides failed routes by recorded model routes. Structured
  output acceptance divides validated assessments by recorded model routes,
  including preflight-rejected routes in the denominator.
  Mean latency measures each local execution including report export.
  Estimated cost sums estimates when every called provider has one.
  Cost per true confirmation divides that sum by correct confirmations.
- Undefined ratios and missing cost totals are JSON `null`. An absent
  class with neither reference nor predicted positives is excluded from
  macro F1. A workflow with no model attempts has zero model cost.
