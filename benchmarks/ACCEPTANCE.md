# Phase 4 acceptance packet

## Label review

Review the [12 proposed cases](phase4-v0.1.json) with the
[annotation guide](README.md). A reviewer can approve a case by ID or supply
a corrected decision label, advisory label, supporting/conflicting passage
numbers, or rationale. Approval defaults to pending for every case.

After the review, retain v0.1.0 as the draft and create a new immutable
reviewed version. Record the reviewer and date, preserve individual case
approvals and corrections in a review ledger, set `human_labeled` only
when all cases are reviewed, and record a SHA-256 digest of the final file.
Keep splits unchanged for this version. Put added cases in a later version.

The current splits do not share subjects or exact passages. Several examples
use the same sentence templates and the draft holdout is visible in the
repository. Before using it to select models, add an independently stewarded
holdout with more positive cases, multiple domains and varied phrasing.
Add independent secondary corroboration versus syndicated duplicates;
unattributed or unauthorized evidence; mismatched time periods and valid
historical confirmation; near-name identity collisions; contradictory
evidence discovered after an initial confirmation; irrelevant quoted text;
and mixed benign evidence and prompt injection. Test rate limits, timeouts,
and missing usage separately as operational failures.

## Remote telemetry smoke proposal

The offline command produces the exact application payload preview and a
local database:

```sh
uv run python -m web_research_agent.telemetry_smoke --output-dir PATH
```

The proposed remote run uses the same command with `--export` after
explicit approval. It creates one synthetic run with two fixture candidates,
one successful mocked Cohere attempt, and no LLM API calls. The destination
is the explicitly configured Langfuse project. For US Cloud the endpoint
is `https://us.cloud.langfuse.com/api/public/otel/v1/traces`. The smoke rejects
an override of the export path. Use the process environment's secret and
project ID for Bearer-authenticated ingestion and read-back. The SDK supplies
OTLP envelope fields such as timestamps, span IDs, trace IDs, parent span
IDs, span kind and SDK scope. Credentials and the project-ID scope
attribute are excluded from the OTLP body.

| Observation | Exact application fields |
|---|---|
| `research.run` | `status`, `stop_reason`, `export_status`, `latency_seconds`, `confirmed`, `candidates_processed` |
| `research.finder`, `research.schedule`, `research.verifier`, `research.organizer`, `research.advisor`, `research.reporter` | `latency_seconds`, `raised` |
| `research.model-attempt` | `provider`, `model`, `attempt`, `latency_seconds`, `failure`, `input_reservation`, `output_cap`, `input_tokens`, `output_tokens`, `reported_input_tokens`, `reported_output_tokens`, `reasoning_tokens`, `billed_input_units`, `billed_output_units`, `cost_usd`, `cost_kind`, `cost_basis`, `missing_usage`, `missing_cost`, `missing_billed_units`. Generation model is `synthetic-smoke`; SDK usage fields are `input` and `output`. |
| `research.model-route` | `provider`, `model`, `attempts`, `latency_seconds`, `failure`, `output_validated` |

Service name and release are `web-research-agent`, and the environment
is `research`. Expect one root with 11 node invocations, one model
generation and one model-route observation as direct children. Compare
the received trace ID with the SQLite summary and regenerated report.
Check the observed durations and mocked 784 input / 13 output tokens,
162 input / 10 output billed units, 2,048 input reservation, and 32 output
cap. Inspect the downloaded observation metadata for unexpected fields or
contents, including prompts, evidence, response text, source URLs,
provider credentials and raw exceptions. Export return alone does not
prove ingestion. Read the same trace back from the credential-scoped project
after approval. Exercise failure isolation separately by injecting a local
exporter exception and verifying the SQLite result and research exit code.

## Metrics and controlled model plan

Confusion matrices use reference rows and prediction columns, with
`no_decision` for the workflow and `abstain` for absent advisory predictions.
For a manual imbalanced example with TP=1, FP=1, FN=1, TN=7, confirmation
precision, recall and F1 are 1/2, false confirmation rate is 1/8, and
unsupported confirmation rate is 1/2. For two uncertain and one conflicting
references, predictions uncertain, abstain and uncertain yield uncertain
F1=1/2, conflicting F1=0, advisory macro F1=1/4, and coverage=2/3.
A class absent from references and predictions has undefined F1.
Tests also check citations by role, missing cost, mean latency, decision
consistency, workflow failures, and provider route failure and acceptance.

Freeze the reviewed held-out set before requesting paid execution.
Use the same fixed evidence and advisory schema for all three modes.
For the current eight cases the expected maxima are:

| Mode | Cohere calls | OpenAI calls |
|---|---:|---:|
| Deterministic | 0 | 0 |
| Cohere assisted | 5 | 0 |
| Cohere then independent review | 5 | 5 conditional |
| Total | 10 | 5 conditional |

Only unresolved cases with admissible bound evidence are eligible. The
review consumes exactly the same evidence and starts only after valid
Cohere output for that case. Rerun Cohere in the independent-review mode
to measure its actual independent-path operational cost. No automatic
retries, fallback, caching across modes, changes to model IDs, or token
increases. The exact requests are 10 or fewer Cohere Chat V2 calls with
`command-r7b-12-2024` and 5 or fewer OpenAI Responses calls with
`gpt-5.4-mini-2026-03-17`. Use 2,048 reserved input tokens, 32 output
tokens, a 15-second provider timeout, zero retries, and one attempt per
provider per case, with a 45-second case target including 5 seconds for
finalization. The existing evaluator defaults are for offline runs.
Bind and verify these tighter overrides before any paid execution.

At the reservation the price estimate is USD 0.000816 for Cohere and
USD 0.008400 for OpenAI, USD 0.009216 combined. The token reservation is
not a monetary guarantee. Reconcile reported tokens and separately report
billed units and cost. At Phase 3 observed provider latencies (1.115 and
2.297 seconds), the 15 calls would take about 23 seconds of provider time
before local overhead. Allow up to 225 seconds of nominal provider waits
and 18 minutes across 24 serialized case runs at their case targets,
subject to synchronous transport overrun behavior. Do not send telemetry
during the benchmark without separate approval.

[Cohere model and price](https://docs.cohere.com/docs/command-r7b) ·
[OpenAI model and price](https://developers.openai.com/api/docs/models/gpt-5.4-mini)
