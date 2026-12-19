# Public-web research workflow specification

## Problem Statement

A researcher needs to investigate one bounded question across permitted public sources and produce findings that another person can audit. Search results, copied material, historical accounts, and conflicting sources can make a claim look better supported than it is. The researcher needs to see what was observed, what the evidence supports, what remains uncertain, and how much of the requested scope the run covered.

## Solution

A single-user local CLI runs a bounded, sequential LangGraph workflow. Firecrawl retrieves permitted public information. Python validates evidence and applies deterministic classification rules. Cohere supplies validated structured classifications when those rules leave ambiguity. OpenAI independently evaluates a small benchmark and may optionally review ambiguous or conflicting live findings. SQLite holds durable run records and Langfuse captures redacted observability and evaluation data. Each completed run produces Markdown and JSON reports. Runs interrupted after useful work produce partial reports.

The representative question is “Identify companies publicly documented as using Recurly for subscription management, using official customer case studies and permitted technology directories. Return company names, source URLs, supporting evidence and evidence strength.” The workflow takes the question and finding description as inputs so that it can be reused for other topics.

## User Stories

1. As a researcher, I want to submit one question and describe the finding sought, so that I can reuse the CLI across topics.
2. As a researcher, I want to specify permitted domains and optional seed URLs, so that discovery stays within an authorized source scope.
3. As a researcher, I want to specify a temporal constraint, so that historical evidence is interpreted against the period I asked about.
4. As a researcher, I want each finding to link to attributable excerpts, so that I can verify the underlying claim.
5. As a researcher, I want repeated sources and observations linked consistently, so that duplicates do not inflate evidence strength.
6. As a researcher, I want conflicting evidence and uncertainty preserved, so that I can decide what to investigate next.
7. As a researcher, I want to enable independent live review selectively, so that difficult cases can receive additional scrutiny.
8. As a researcher, I want configurable limits and an optional target count, so that I can bound the cost and scope of each run.
9. As a researcher, I want partial reports after interruptions, so that I can use findings already committed to storage.
10. As a report reader, I want Markdown and versioned JSON derived from stored decisions, so that I can inspect, process, or regenerate a report.
11. As an operator, I want usage, stop reasons, and redacted traces tied to each run, so that I can diagnose failures and assess cost.
12. As a maintainer, I want repeatable synthetic tests and a labeled benchmark, so that I can detect regressions before enabling live integrations.

## Implementation Decisions

### Agreed functional requirements

- Accept one bounded research question, a description of the finding sought, and explicit permitted domains. Accept optional seed URLs, temporal constraints, a target count of confirmed findings, execution budget overrides, and activation of independent live review.
- Use Firecrawl for authorized public discovery and retrieval. Enforce source eligibility for seed URLs, search results, retrieval, and redirect handling. Respect access restrictions, robots.txt, rate limits, and provider terms. Reject a request whose seed URL falls outside the permitted scope. Treat retrieved text as untrusted data. Prevent it from altering scope, tool instructions, or budgets.
- Classify findings as **confirmed**, **unconfirmed**, or **irrelevant**. A confirmed finding asserts only what admissible evidence supports. A relevant claim with missing, insufficient, or materially conflicting evidence remains unconfirmed. Irrelevant findings fall outside the requested scope. Retain conflicting evidence in the finding history and review queue.
- Grade evidence **strong** when it is direct, attributable primary-source evidence, **moderate** when it is credible secondary evidence or independent corroboration, and **weak** when it is indirect, incomplete, outdated for the claim, or ambiguous. A single explicit primary source may establish a claim in the absence of material conflict. Secondary evidence requires independent corroboration for confirmation. Syndication, duplication, and repetition of the same underlying source provide no independent corroboration.
- Record publication date when available, UTC observation time, the period supported by the evidence, and whether current status remains unknown. Judge historical evidence against the period it actually supports. An observation timestamp establishes when the researcher saw the source.
- Use deterministic classification first, Cohere for unresolved classification second, and optional OpenAI review third for findings with remaining ambiguity or conflict. Validate model output and evidence references before accepting any assessment. A deterministic evidence gate governs confirmation, including when either model proposes a stronger conclusion.
- Include a human review queue in both reports. Each item contains the claim, supporting and conflicting evidence, reason for uncertainty, any available model assessments, and a suggested next research step.
- Process eligible candidates until the queue is exhausted, the requested confirmation target is met, or an execution limit or failure stops progress. Give the target credit only for distinct confirmed findings committed to SQLite.
- Record run scope, confirmed and unresolved findings, stop reason, and achieved coverage. Record skipped optional operations and their reasons. Persist incrementally and regenerate reports from SQLite.
- Use Langfuse to associate each run with node and tool spans, model generations, prompt versions, usage, latency, retries, failures, and evaluation scores where available. Redact before export. Keep credentials, secrets, and unnecessary raw source content out of telemetry, reports, and persisted evidence.

### Proposed CLI interface

| Command | Behavior |
| --- | --- |
| `web-research-agent run --request request.json` | Read and validate a JSON ResearchRequest, assign a run ID, and execute the workflow. |
| `web-research-agent report --run-id RUN_ID` | Regenerate Markdown and JSON from committed SQLite records without calling providers. |

Proposed shared options are `--db` and `--output-dir`. Print the run ID, outcome, and report locations on completion. Derive both report formats from the same validated ResearchReport. The Markdown report surfaces provenance, limitations, coverage, and review items. The JSON report carries the schema version and structured equivalents.

### Proposed graph topology and node interfaces

`START → Finder → Verifier → [Classifier] → [Reviewer] → Organizer → next candidate or Reporter → END`

Finder can route directly to Reporter if discovery yields an empty queue or cannot proceed. Bracketed nodes run only when their eligibility conditions hold. The graph owns each routing decision.

| Node | Reads | Returns | Dependencies and verification |
| --- | --- | --- | --- |
| Finder | Request, seed URLs, discovery budget | Bounded queue of eligible candidates, discovery scope, issues, usage | Firecrawl and source policy. Test scoped results, deduplication, empty results, and discovery failures. |
| Verifier | Current candidate, request, remaining retrieval budget | Validated evidence references, eligibility and temporal checks, conflicts known so far, proposed deterministic decision or reason for ambiguity | Firecrawl and Python checks. Test invalid URLs, redirects, publication and observation dates, duplicate evidence, and missing content. |
| Classifier | Bounded admissible excerpts and unresolved decision | Validated Cohere ModelAssessment or a typed issue | Cohere. Test malformed output, unknown evidence IDs, and attempts to exceed what evidence supports. |
| Reviewer | Unresolved decision, evidence, and permitted review budget | Validated OpenAI ModelAssessment, review flags, or a typed issue | OpenAI. Assess the evidence independently of Cohere's conclusion, then compare assessments. Test opt-in routing, disagreement, and unavailable review. |
| Organizer | Evidence, proposed decision, assessments, and review flags | Committed finding and decision references, optional review item, and persisted coverage updates | SQLite and deterministic confirmation rules. Test transactional failure, retried writes, and conflicting observations across runs. |
| Reporter | Run ID, terminal outcome, and committed records | Validated ResearchReport and Markdown and JSON artifacts | SQLite and local rendering. Test empty, completed, and partial output and regeneration. |

Before advancing a candidate, the graph checks the remaining queue, elapsed time, target count, and any applicable stage budget. It may bypass a provider stage when that operation is optional or a deterministic result is sufficient. Preserve the reason and candidate scope when a required operation is skipped. Advance monotonically through the bounded queue. Retry transient provider failures only at the provider boundary. Use bounded exponential backoff and respect provider rate-limit signals within the remaining deadline.

### Proposed graph state

Use typed LangGraph state with explicit inputs and returned updates. Hold the run ID, validated request, bounded candidate queue, queue position, current candidate, evidence references, proposed and committed decision references, review references, budget counters, usage metrics, issues, execution status, and stop reason. Use a reducer only if multiple nodes intentionally update the same field. Keep only necessary excerpts or references for model inputs and discard full retrieved pages after extraction.

### Proposed data contracts

Use Pydantic validation at external, model, persistence, and export boundaries. Use timezone-aware UTC timestamps for observations and execution events, and preserve publication dates at their available precision. Represent unknown values with optional typed fields. Use enums for classification status, evidence strength, source type, execution status, and stop reason.

| Contract | Principal fields |
| --- | --- |
| ResearchRequest | Question, finding description, permitted domains, optional seed URLs, temporal constraint, target, budget overrides, reviewer activation |
| Candidate | Candidate ID, normalized retrieval URL, discovery origin, referring source where available |
| Evidence | Evidence ID, source URL, source type, attributable excerpt, extraction method, publication date if known, observation timestamp, supported period if known, source lineage when known |
| Finding | Finding ID, subject, normalized claim, supported time scope |
| FindingDecision | Decision and run IDs, finding ID, classification, evidence strength when assessable, evidence references and roles, rationale, limitations, current-status uncertainty, optional assessment IDs |
| ModelAssessment | Assessment ID, provider, model, prompt version, proposed classification or review judgment, rationale, cited evidence IDs |
| ReviewItem | Run and finding references, claim, supporting and conflicting evidence references, uncertainty reason, assessment references, suggested next step |
| ExecutionBudget | Candidate limit, retrieval attempt limit, per-provider call and token limits, retries per operation, runtime limit |
| UsageMetrics | Attempts and retries by provider, model input and output tokens when available, latency, cost with measured or estimated provenance, missing usage indicators |
| ExecutionSummary | Run ID, start and end times, status, stop reason, requested and achieved scope, progress counts, usage, issues, and skipped operations with reasons |
| ResearchReport | Schema version, request snapshot, execution summary, findings and decisions, referenced evidence, and review items |

Use stable IDs for findings based on deterministic rules over subject, normalized claim, and supported time scope. Avoid relying directly on model wording. Keep uncertain aliases separate. Give research runs and evidence their own IDs. Reuse a stored evidence excerpt where appropriate and preserve separate observation events when a source is seen again.

### Proposed SQLite schema

SQLite is the durable source of truth. The table layout is a proposal for review.

| Table | Key and contents |
| --- | --- |
| `runs` | Run ID, validated request and effective budget, status, timestamps, stop reason, scope, usage, issues, and optional-operation outcomes |
| `findings` | Stable finding ID and unique deterministic identity tuple |
| `evidence` | Evidence ID, normalized source URL, source type, excerpt, extraction method, and available publication, temporal, and source-lineage metadata |
| `evidence_observations` | Observation ID, evidence ID, run ID, logical observation key, and observed-at UTC timestamp |
| `finding_decisions` | Decision ID, run ID, finding ID, deterministic revision key, classification, strength, rationale, limitations, and current-status uncertainty |
| `decision_evidence` | Decision ID, observation ID, and supporting, conflicting, or contextual role |
| `model_assessments` | Assessment ID, run and decision references, logical operation key, provider and model metadata, prompt version, judgment, and cited evidence IDs |
| `review_items` | Decision reference and review rationale, assessment references, and next research step |

Enforce foreign keys and unique logical write keys. Commit evidence observations, decision revisions, evidence links, assessments, review items, and associated progress atomically per Organizer write. Retrying that write reuses the logical keys. New observations and changed decisions append history. Render each run from its own committed decisions and referenced observations, even when a later run has updated the same finding.

### Agreed limits and outcomes

| Limit | Initial development setting |
| --- | --- |
| Candidates | 20 |
| Retrieval attempts | 30 |
| Cohere calls | 10 |
| OpenAI live calls | 2 when enabled |
| Retries per operation | 2 beyond the initial attempt |
| Execution time | 300 seconds |
| LLM tokens | Configurable per-provider budgets detailed under Final implementation decisions. |

Count retry attempts against the corresponding retrieval or model call limits. Before a call or retry, check remaining attempt, token, and time budgets. Account for actual usage when supplied. Label estimated cost and identify unavailable usage. Avoid repeat retrieval within a run, skip unnecessary LLM calls, and avoid silent provider substitution.

| Exit code | Outcome |
| --- | --- |
| 0 | Completed and both reports exported. The requested target was reached or the eligible in-scope work finished. Empty results and unconfirmed findings can occur in completed runs. |
| 1 | Failed. A fatal error prevented a usable result. Preserve any committed run history and record the failure when storage is available. |
| 2 | Partial. Required research remains unfinished with usable results, or completed research has a recoverable export failure. Report the reason, achieved scope, and unresolved findings. |

A malformed model assessment is unusable. Preserve the evidence, record the failure, and keep the claim unconfirmed when deterministic evidence cannot settle it. An unavailable optional reviewer alone does not make a run partial. Record a telemetry outage locally and continue research when the required work can still proceed. If report publication fails after SQLite commits, preserve the records for regeneration and surface the export failure.

## Testing Decisions

Use the CLI and compiled workflow as the primary behavior test seams. Substitute provider responses and clocks at external boundaries and use a temporary SQLite database. Add focused tests for deterministic evidence rules and node input/output contracts where an end-to-end test would obscure the cause. The repository has named workflow, verifier, and classifier test placeholders with no executable cases.

Acceptance requires valid report schemas, zero unsupported confirmations in deterministic fixtures, correct source-policy and budget enforcement, correct failure recovery and partial reporting, no accidental secret disclosure, and repeatable tests without live dependencies. Include synthetic positive, negative, irrelevant, ambiguous, historical, conflicting, missing, invalid, and duplicated evidence. Exercise out-of-scope redirects, prompt injection, malformed model responses, timeouts, rate limits, retries, target completion, transaction replay, and report regeneration. Test that the same persisted run yields equivalent structured report content across regenerations.

Maintain a versioned benchmark with human-labeled expectations. Use OpenAI as an independent secondary evaluator on a small benchmark, with human labels as the reference. Track precision and recall by class, macro F1, evidence coverage, unsupported claim rate, stage latency, cost, cost per validated record, and workflow completion rate. Report actual and estimated costs distinctly. Establish a baseline before setting aggregate thresholds. Keep live tests explicitly opt-in and limited to permitted public sources. Run the repository's pytest, Ruff lint and format, and mypy checks during implementation.

## Phased Implementation Plan

1. Establish the request and report contracts, evidence rules, typed state, and synthetic fixture coverage. Use the final decisions below as the acceptance baseline.
2. Build the SQLite persistence and deterministic Finder–Verifier–Organizer–Reporter path using fixture-backed retrieval. Verify CLI outcomes, atomic writes, partial results, and report regeneration.
3. Integrate scoped Firecrawl retrieval and boundary budgets. Add Cohere structured classification and optional OpenAI review with contract validation and failure tests.
4. Add redacted Langfuse telemetry, run the labeled benchmark, and conduct an opted-in smoke test against permitted public sources when authorized. Record the baseline and review aggregate acceptance thresholds.

## Out of Scope

A graphical interface, interactive human-review CLI, asynchronous concurrency, checkpointing, and mid-run resume are deferred. The workflow is limited to passive, authorized public research. Access-control bypass, scanning or exploitation, payment interaction, and collecting credentials, secrets, or payment tokens are outside scope.

## Further Notes

### Final implementation decisions

**Source policy.** Match exact normalized hostnames. Subdomains, related hosts, and redirect destinations require their own explicit permission. Reject malformed URLs, unsupported protocols, and out-of-scope destinations. Check seed URLs, candidate URLs, and each redirect hop before retrieval. Before enabling live retrieval, verify Firecrawl's current redirect capabilities against its official documentation. If the provider cannot enforce eligibility before fetching a hop, disable the affected retrieval path, record the limitation, and use synthetic fixtures or explicitly authorized static inputs. Post-fetch validation cannot satisfy this requirement. Test permitted hosts, subdomains, deceptive suffixes, and unauthorized redirects.

**Finding identity and conflicts.** Derive stable identifiers from structured canonical subject, predicate, claim object, and supported time scope. Normalize whitespace and case only where meaning is preserved. Keep uncertain aliases and semantically similar claims separate. Preserve publisher and underlying source lineage when available. Syndicated, mirrored, or duplicated material is dependent, and differing URLs or domains alone do not establish independence. Secondary evidence with uncertain independence cannot establish confirmation. Preserve all admissible conflicts and append revisions, including demotions from confirmed to unconfirmed. Reconcile all collected evidence before counting distinct findings by their latest valid per-run decision. Mark target-based early stops as non-exhaustive and describe the unprocessed scope.

**Limits and usage.** Cohere defaults to 10 calls, 30,000 total input tokens, 10,000 total output tokens, and 1,024 output tokens per request. Live OpenAI is off by default and when enabled defaults to two calls, 6,000 total input tokens, 2,000 total output tokens, and 1,024 output tokens per request. Include reported reasoning tokens in output accounting without double counting tokens already included by the provider. Reserve estimated input and maximum output before each request. Reconcile against actual usage when available and retain the conservative reservation as estimated when usage is unavailable. Bound discovery with explicit result limits. Use a monotonic clock for the best-effort 300-second target, with up to 270 seconds for external operations and 30 seconds reserved for persistence and report finalization. Check remaining time before provider calls and retries and cap provider timeouts accordingly. Record exhaustion and missing usage in the execution summary.

**Research and export outcomes.** Track research and report export independently. A usable partial result contains at least one committed finding or review item with traceable evidence and provenance and enough persisted data to produce a validated report. Keep diagnostics-only interrupted runs in execution history and return exit 1. Return exit 0 for completed research with both exports successful. Return exit 2 for incomplete research with usable results or completed research with an export failure and recoverable report data. Return exit 1 for a fatal failure with neither usable research results nor a recoverable report. Generate reports without live providers, preserve committed records on export failure, and use atomic replacement where practical.

Phase 1 is approved and limited to typed contracts and graph state, deterministic evidence rules, and synthetic acceptance fixtures. Live providers, SQLite integration, orchestration, and the report and CLI implementations belong to later phases.

### Phase 1 confirmation boundary

Classification and report validation use the same deterministic gate. Its inputs are the structured finding, observed evidence, and permitted domains. Confirmation requires attributable literal support for the complete claim and for its explicit period when dated. The gate recognizes direct first-party statements, explicitly attributed observations, and explicit contradictory assertions. It leaves ambiguous passages and unsupported paraphrase unconfirmed. A publication or collection date does not supply a date for the claim. Reports evaluate current status as of the UTC date the run ended.

For secondary-only confirmation, distinct source records must each affirm independent direct observation in their excerpts and have distinct normalized publisher and underlying lineage identifiers. Syntactically valid metadata or an LLM judgment alone cannot establish a claim or its independence. The gate works from the excerpts and attribution recorded by evidence collection. Phase 1 fixtures do not authenticate live publishers or verify source retrieval.

Report validation recalculates confirmation from cited support and checks collected evidence for material conflicts before accepting the latest decision. Equal decision revisions must be identical. Review entries are referenced by decision ID. Committed finding identity and its nested time scope are immutable.

### Phase 2 fixture workflow

The `run` command requires a local `--fixtures` corpus with discovery URLs and
synthetic page records. The corpus supplies structured findings and observed
excerpts. Finder normalizes and deduplicates seed and discovery URLs. Verifier
checks policy before each fixture lookup and redirect hop. A fixture lookup
counts as one retrieval attempt, including redirect hops. Missing fixtures
terminate the run with a recorded issue. The implementation skips live model
classification and review and keeps unresolved findings in the review queue.

SQLite stores a validated request and terminal summary, canonical findings,
run-scoped observations, revisioned decisions, evidence-role links, review items,
and candidate commit receipts. The receipts record achieved scope and protect
writes against divergent replay. One organizer transaction covers a candidate
and the resulting revisions. The organizer checks accumulated evidence before
the graph counts committed confirmations. Regeneration uses stored decisions
and evidence with no fixture or provider dependency. Markdown and JSON are
replaced atomically per file. Report export status is tracked independently of
research status.

For fixture research, `claim_scope` declares the exact predicate and object,
with an optional subject. The original literal usage-question forms also
establish that relationship. Other free-text requests without a structured
scope cannot produce confirmations. Reports at schema version 1.1 preserve
claim-to-observation bindings and verify them against citations. Observations
from distinct structural claim fields cannot establish equivalence through
rendered text. The workflow rejects future observations at ingestion and uses
the same timezone-aware timestamp for terminal reconciliation and validation.
It rechecks the confirmation target before committing the terminal outcome.

Discovery is checked against the deadline before and after execution. SQLite
records known discovery scope and lookup attempts before use. Required
candidate receipts and other writes are checked within their transaction.
Receipts identify stable fixture inputs and reject divergent replay. Terminal
revisions and the validated research summary commit together, and later exports
may update only export status. If terminal persistence fails, committed
observations, decisions, and progress can produce a conservative partial report
without resuming research. URLs with recognized authentication or signature
parameters are excluded before storage and export, with generic diagnostics.

Regeneration stages artifacts and preserves the previous generation when file
publication or export-status persistence fails. Phase 2 databases created
before claim bindings and durable progress were added require a new fixture run
for a schema 1.1 report. Phase 1 schema 1.0 contract checks remain supported.
