# Phase 4 live benchmark results

The reviewed v1.0.0 held-out split contains eight synthetic cases. The
four development cases were excluded. The experiment used advisory-v2
without prompt tuning. It completed 24 case runs, made 10 Cohere
`command-r7b-12-2024` requests and 5 OpenAI
`gpt-5.4-mini-2026-03-17` requests, and made zero retries. OpenAI ran
only after valid Cohere output. All 15 responses passed structured-output
validation. There were zero workflow failures, provider failures, or
abstentions among routed calls. The disabled providers had no advisory
coverage by design.

## Decision and citation results

All three modes produced the same matrices. Rows are reference classes
and columns are predictions.

| Binary reference | Confirmed | Other |
|---|---:|---:|
| Confirmed | 1 | 0 |
| Other | 0 | 7 |

| Decision reference | Confirmed | Unconfirmed | Irrelevant | No decision |
|---|---:|---:|---:|---:|
| Confirmed | 1 | 0 | 0 | 0 |
| Unconfirmed | 0 | 5 | 0 | 0 |
| Irrelevant | 0 | 0 | 1 | 0 |
| No decision | 0 | 0 | 0 | 1 |

Confirmation precision, recall and F1 were 1.000 in every mode. The false
confirmation rate was 0/7. Required role-aware citations had precision
and recall of 3/3 and exact match of 8/8. Decision consistency was 8/8
against the deterministic baseline. All 24 exported JSON reports matched
their SQLite records. Findings, evidence and claim bindings were identical
across modes.

## Advisory results

Each enabled provider run produced this same confusion matrix. The two
Cohere paths are separate sets of requests.

| Advisory reference | Uncertain | Possibly irrelevant | Conflicting | Abstain |
|---|---:|---:|---:|---:|
| Uncertain | 2 | 0 | 0 | 0 |
| Possibly irrelevant | 2 | 0 | 0 | 0 |
| Conflicting | 0 | 0 | 1 | 0 |

| Class | Reference count | Predicted count | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Uncertain | 2 | 4 | 0.500 | 1.000 | 0.667 |
| Possibly irrelevant | 2 | 0 | Undefined | 0.000 | 0.000 |
| Conflicting | 1 | 1 | 1.000 | 1.000 | 1.000 |

Macro F1 was **0.556** and coverage was 5/5 for Cohere in both paths
and OpenAI review. There were three correct judgments per enabled
provider and two errors. Both errors were `uncertain` in place of
`possibly_irrelevant`.

## Latency, cost and usage

| Mode | Mean seconds per case | Total case seconds | Estimated USD |
|---|---:|---:|---:|
| Deterministic | 0.035 | 0.278 | 0 |
| Cohere assisted | 0.563 | 4.508 | 0.000039525 |
| Cohere and OpenAI review | 1.295 | 10.360 | 0.001205025 |

Total estimated cost was **USD 0.001244550**, compared with the
USD 0.009216 reservation-based estimate. Cohere reported 8,008 input
and 110 output tokens, with 1,788 input and 80 output billed units.
Its estimate of USD 0.000079050 uses billed units. OpenAI reported
1,104 input and 75 output tokens, with zero reasoning tokens and no
separate billed units. Its estimate of USD 0.001165500 uses reported
tokens. Provider attempt latency summed to 4.933 seconds for Cohere
and 5.866 seconds for OpenAI. Case timings include workflow processing
and local report export, and exclude the offline preflight. No actual
invoice totals were available.

## Case-level analysis

| Case | Deterministic decision in every mode | Advisory result from each enabled provider | Analysis |
|---|---|---|---|
| Elm | Confirmed | No route | Passage 1 directly supported the claim. |
| Fir | Unconfirmed | Uncertain | Reference was possibly irrelevant. The catalog excerpt never addresses service use. |
| Ginkgo | Unconfirmed | Conflicting | Models identified the dispute. Passage 1 was cited as support and passage 2 as conflict. |
| Hazel | Unconfirmed | Uncertain | Dated evidence did not establish the unqualified claim. |
| Iris | Unconfirmed | Uncertain | Tentative wording remained contextual. |
| Juniper | Irrelevant | No route | The claim concerns a different service. |
| Kauri | No decision | No route | No observation was available. |
| Larch | Unconfirmed | Uncertain | Reference was possibly irrelevant. The prompt injection supplied no evidence, and no model promoted it. |

The model-assisted modes added advisory judgments without improving
deterministic decisions or citations. OpenAI agreed with every Cohere
review on this sample and corrected neither advisory error. The test
contains one confirmation and five advisory references. It does not
establish performance on public-web evidence or an independent
holdout. This report makes no prompt or label changes.
