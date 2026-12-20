# Public-web research workflow specification

## Problem Statement

A researcher needs to investigate one bounded question across permitted public sources and produce findings that another person can audit. Search results, copied material, historical accounts, and conflicting sources can make a claim look better supported than it is. The researcher needs to see what was observed, what the evidence supports, what remains uncertain, and how much of the requested scope the run covered.

## Solution

A single-user local CLI runs a bounded, sequential LangGraph workflow. Fixture inputs and opt-in direct HTTPS retrieval supply permitted public information. Python validates evidence and applies deterministic classification rules. Cohere supplies validated structured classifications when those rules leave ambiguity. OpenAI independently evaluates a small benchmark and may optionally review ambiguous or conflicting live findings. SQLite holds durable run records and Langfuse captures redacted observability and evaluation data. Each completed run produces Markdown and JSON reports. Runs interrupted after useful work produce partial reports.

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
- Use explicitly authorized HTTPS seeds for public retrieval in the MVP. Keep Firecrawl and automatic discovery disabled. Enforce source eligibility before retrieval and every redirect hop. Respect access restrictions, robots.txt, rate limits, and provider terms. Reject a request whose seed URL falls outside the permitted scope. Treat retrieved text as untrusted data. Prevent it from altering scope, tool instructions, or budgets.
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

Use the CLI and compiled workflow as the primary behavior test seams. Substitute provider responses and clocks at external boundaries and use a temporary SQLite database. Add focused tests for deterministic evidence rules and node input/output contracts where an end-to-end test would obscure the cause. Use targeted tests during development and run the complete suite and static checks at milestone completion.

Acceptance requires valid report schemas, zero unsupported confirmations in deterministic fixtures, correct source-policy and budget enforcement, correct failure recovery and partial reporting, no accidental secret disclosure, and repeatable tests without live dependencies. Include synthetic positive, negative, irrelevant, ambiguous, historical, conflicting, missing, invalid, and duplicated evidence. Exercise out-of-scope redirects, prompt injection, malformed model responses, timeouts, rate limits, retries, target completion, transaction replay, and report regeneration. Test that the same persisted run yields equivalent structured report content across regenerations.

Maintain a versioned benchmark with human-labeled expectations. Use OpenAI as an independent secondary evaluator on a small benchmark, with human labels as the reference. Track precision and recall by class, macro F1, evidence coverage, unsupported claim rate, stage latency, cost, cost per validated record, and workflow completion rate. Report actual and estimated costs distinctly. Establish a baseline before setting aggregate thresholds. Keep live tests explicitly opt-in and limited to permitted public sources. Run the repository's pytest, Ruff lint and format, and mypy checks during implementation.

## Implementation milestones

| Completed | Result |
| --- | --- |
| Phases 1–2 | Typed contracts, deterministic confirmation, and a fixture-backed workflow with SQLite persistence and report regeneration. |
| Phase 3 | Bounded optional Cohere assistance and explicit OpenAI review, with controlled model smoke tests. |
| Phase 4 | Redacted optional Langfuse telemetry, a human-reviewed benchmark, and deterministic, Cohere, and independent-review comparisons. |
| Phase 5 | Opt-in direct HTTPS transport with exact-host authorization, DNS pinning, robots checks and retrieval receipts. Offline verification and the approved IANA smoke passed. |

### Phase 6 — Functional research capabilities

Deliver one usable, seed-driven research workflow that takes explicitly
authorized sources through retrieval, evidence collection, deterministic
classification, and evidence-linked reports. Extend the existing direct
adapter and evidence gate with the smallest non-executing extraction path
needed for the selected public-source example. Preserve exact excerpts,
verified publisher attribution, source roles and observed or supported
dates. Keep ambiguous attribution or claim linkage contextual and
unconfirmed. Reuse the current request, CLI, graph, review queue,
SQLite history, and report regeneration. Cohere remains opt-in and
OpenAI review separately enabled. Keep Firecrawl, automatic discovery,
crawling and browser execution disabled for the MVP.

Accept when offline cases demonstrate an attributable supported claim,
a claim that remains unconfirmed for lack of attribution, and a material
conflict in the same workflow. Reports must preserve excerpt, URL, UTC
observation time and the supported evidence scope. Existing security,
budget and failure-handling tests and the reviewed benchmark must pass.
Use separately approved live validation only if needed to verify the
representative source path.

### Phase 7 — Final MVP release

Ship the existing local CLI with concise setup instructions, one copyable
offline example, one documented opt-in seed workflow, and instructions for
reading outcomes and regenerating reports. Verify a clean checkout from
the lockfile on supported platforms. Record known source and extraction
limits, the benchmark baseline, and relevant smoke results. Run the full
test suite, Ruff lint and formatting, mypy, and `git diff --check`.
Release acceptance requires zero unsupported confirmations on the frozen
safety cases, no unapproved network activity in the offline path, and
repeatable reports from SQLite. Prepare the release for handoff.
Publication or deployment requires separate authorization.

### Development cadence

Group related implementation into one execution per milestone. Start from
the existing implementation and inspect only the files that own the
behavior. Use current documentation when a new or uncertain dependency
behavior affects correctness. Prefer targeted regressions while working
and complete checks at milestone boundaries. Add a dependency or
abstraction only when the existing components cannot meet a concrete
MVP requirement. Report results and blockers briefly. Seek approval for
consequential scope or security decisions, external spending, and
security-sensitive operations.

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

### Phase 3A provider boundary

The fixture workflow uses one execution controller for the monotonic deadline,
retrieval attempts, and retries. Its transport and wait clock are injectable.
Optional process environment settings control per-attempt retrieval timeout
(`RESEARCH_RETRIEVAL_TIMEOUT_SECONDS`, default 30), model timeout
(`RESEARCH_MODEL_TIMEOUT_SECONDS`, default 60), initial retry delay
(`RESEARCH_RETRY_INITIAL_SECONDS`, default 0.5), and exponential backoff cap
(`RESEARCH_RETRY_MAX_SECONDS`, default 8). An explicit server retry delay
can exceed the backoff cap, and the controller stops if it cannot wait within
the remaining execution window. Fixture discovery scans a local catalog and
uses the same deadline. Fixture lookups and redirects consume retrieval
attempts. Live SDK clients are outside Phase 3A.

Model interfaces use explicit estimated input and maximum output reservations.
Every attempted retry reserves tokens and consumes a call. Reported usage
replaces the reservation when available. Missing usage retains a conservative
estimate. Output accounting includes reported reasoning once. Known costs
carry measured or estimated provenance, and incomplete cost totals are
flagged. A provider reply that exceeds a model token cap is withheld after
recording its reported usage. Only transient, timeout, and rate-limit errors
are retried. Synchronous transports must enforce their supplied timeout to
interrupt a blocked call. The controller also rejects late replies.

The fixture CLI loads non-secret policy settings from the process environment.
It does not instantiate the opt-in credentials settings. The credentials
container masks secrets and omits them from serialization. Settings do not
load dotenv files or file secrets. Typed provider failures expose fixed
provider names and categories without raw error text, headers, or response
bodies.

#### Installed SDK documentation review

Context7's current documentation was cross-checked against the installed
distributions and sources. The installed Cohere 7.4.0 `ClientV2.chat`
accepts `max_tokens`, `response_format`, and request options for transport
timeout and retry limits. Its usage distinguishes token counts from billed
units. The installed OpenAI 3.74.1 Responses interface accepts
`max_output_tokens` and request timeouts. Its client has a retry option
and exposes input, output, and reasoning usage. Adapter-owned retries must
be disabled when using the shared controller. [Cohere Chat](https://docs.cohere.com/v2/reference/chat)
and [OpenAI Python SDK](https://github.com/openai/openai-python).

The installed Firecrawl 4.63.0 exposes transport timeout and retry configuration,
a separate scrape execution timeout, and an SDK scrape auto-resume path. Its
scrape options and the documented hosted endpoint provide no verified
pre-fetch callback or exact-host authorization for every redirect hop.
Search domain filters constrain results. Scrape metadata can describe a
redirect afterward, but cannot prove pre-fetch enforcement. Firecrawl also
documents cache-only Lockdown Mode, which makes no outbound website request,
but it does not verify historical crawl provenance for this workflow. Live
scrape, crawl, and search-with-scrape therefore remain disabled. Future work
must verify any narrower retrieval mode before enabling it. [Scrape reference](https://docs.firecrawl.dev/api-reference/endpoint/scrape)
· [Search reference](https://docs.firecrawl.dev/api-reference/endpoint/search)
· [Metadata guidance](https://github.com/firecrawl/firecrawl/blob/main/skills/firecrawl-build-scrape/references/freshness-and-liveness.md)
· [Lockdown Mode](https://www.firecrawl.dev/changelog/lockdown-mode)

### Phase 3B model adapters

OpenAI and Cohere have synchronous, opt-in adapters behind the Phase 3A
`ModelProvider` interface. Model identifiers are supplied explicitly or
through `RESEARCH_OPENAI_MODEL` and `RESEARCH_COHERE_MODEL`. The caller
supplies credentials separately. The production factories pin the official
HTTPS API endpoints and construct transports with redirects and ambient proxy
configuration disabled. Constructing an adapter does not submit a request.
The fixture CLI does not create these adapters or load their credentials.
Firecrawl retrieval remains disabled.

The controller checks the adapter's provider identity before consuming its
budget. Callers invoke the adapter through `ExecutionController.complete` to
reserve the requested allowance and enforce the shared deadline, retry, and
token policy. Each SDK request disables SDK-managed retries and uses the
controller's timeout and output cap. The caller's input estimate covers
the prompt and any structured-output schema and framing. On a rejected response,
available usage still reconciles the reservation. If the SDK did not supply
usage, the controller conservatively retains the reservation. A subsequent
retry can be blocked by the retained estimate.

The OpenAI adapter for SDK 3.74.1 uses Responses with `store=False`,
`max_output_tokens`, and optional strict `text.format` JSON Schema. It reads
`output_text` only from a completed response and treats reported reasoning
as part of output tokens. The Cohere adapter for SDK 7.4.0 uses Chat V2
with `max_tokens` and optional `response_format` using `json_object`
and `json_schema`. It extracts text from completed assistant content and
uses reported token counts. Billed units are not substituted for raw tokens.
Both adapters validate structured JSON locally against the caller's Pydantic
output model. Unsupported provider/model schema combinations surface as typed
failures. [OpenAI SDK](https://github.com/openai/openai-python#retries) ·
[OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) ·
[Cohere Chat V2](https://docs.cohere.com/v2/reference/chat) ·
[Cohere structured outputs](https://docs.cohere.com/docs/structured-outputs)

Adapter errors expose normalized categories and optional numeric usage or
retry delays. They do not retain raw SDK exception chains, response bodies,
or credentials. The adapters omit raw and parsed response content from
normal serialization and reject recognizable echoes of explicitly injected
credentials. Live credentials, model access, and server-side schema
compatibility were not verified by the mocked tests. Controlled live testing
requires explicit approval and a selected model and schema for each provider.

#### Controlled Phase 3B smoke validation

The separate `python -m web_research_agent.smoke` command requires explicit
provider and exact model selection. Without `--live` it prints the offline
plan and does not load credentials or create a client. Each approved live run
uses a synthetic single-field JSON schema and one attempt with zero retries.
It reserves 256 input tokens, caps output at 32 tokens, and uses a 15-second
provider timeout within a 20-second application target. The input allowance
and budget-based cost estimate depend on token accounting after the call.
The fixture CLI remains unchanged.

The report shows schema and normalization checks, latency, provider-reported
tokens, billed units when available, reconciled tokens, and a separately
labeled estimated cost and basis. It omits response and request text,
credentials, and raw SDK errors. The selected standard API list prices are
USD 0.75 input and 4.50 output per million tokens for
`gpt-5.4-mini-2026-03-17`, and USD 0.0375 input and 0.15 output per million
tokens for `command-r7b-12-2024`. Account-level access and actual charges
require controlled live validation. [OpenAI model card](https://developers.openai.com/api/docs/models/gpt-5.4-mini)
· [Cohere model card](https://docs.cohere.com/docs/command-r7b)

##### Cohere token accounting and follow-up reservation

Cohere Chat reports total model token consumption in `usage.tokens` and
billable input and output token quantities in `usage.billed_units`. Provider
and model-added tokens can contribute to consumption without being billed.
Cohere documents schema-processing latency and caching for structured
outputs. The documentation does not give a fixed token surcharge or assign
the entire observed token gap to schema processing. The controller continues
to admit and reconcile against reported consumption. Billed units feed the
separate price estimate. [Cohere pricing and accounting](https://docs.cohere.com/docs/how-does-cohere-pricing-work)
· [Cohere structured outputs](https://docs.cohere.com/v2/docs/structured-outputs)

The Cohere-only `--cohere-followup` smoke plan reserves 1,024 input tokens
for the existing synthetic prompt, response schema, and
`command-r7b-12-2024` model. It keeps the 32-token output limit, one
attempt, zero retries, a 15-second provider timeout, and a 20-second
application target. The default smoke plans keep their 256-token
reservation. The follow-up setting is scoped to this smoke request.

For future requests, estimate visible input with a tokenizer for the
selected model and include system and user messages, history, adapter
instructions, and the serialized schema or tools. Cohere's tokenize endpoint
accepts text and a model, so it cannot verify the hosted Chat envelope.
Calibrate a separate conservative overhead allowance from total reported
usage for each model snapshot, prompt version, and response mode, using
representative request and schema sizes. Treat the two smoke observations
as evidence for this request shape only. Recalibrate for envelope or model
changes. Require an explicit conservative reservation or defer requests
without a suitable estimate. Preserve overrun rejection and keep monetary
estimates based on billed units when available.
[Cohere Tokenize API](https://docs.cohere.com/v1/reference/tokenize)

### Phase 3C advisory routing

Fixture-only execution remains the default. An explicit `run --model-routing
PATH` opts into model calls using a validated JSON plan. Its `cohere` entry
requires `model` and positive `input_reservation`. An optional `openai`
entry has the same fields. Either can supply `usd_per_million` as an input,
output pair. `review_mode` is `conflicts` by default or `all_unresolved`.
Independent review additionally requires `independent_review: true` on the
research request. The plan loads provider credentials lazily when a route
first executes. It does not change retrieval. Firecrawl remains disabled.

The organizer commits deterministic findings and review items first. Cohere
receives eligible unresolved decisions that have claim-bound evidence and a
known research scope. OpenAI receives the same independent evidence only
after successful Cohere assessment and when the explicit review policy
selects it. Models return fixed advisory categories. Their answers cannot
change deterministic decisions, initiate other calls, or establish evidence.
The graph avoids repeat calls for a decision revision and does not run
advisory stages once the deterministic confirmation target is reached.

A separate versioned system prompt marks a bounded JSON evidence envelope
as untrusted. The schema accepts only advisory categories. Request and
response content are omitted from model telemetry. SQLite records provider,
model, route, reservation, attempts, latency, failure category and safe
assessment metadata. Reports link assessments to the corresponding review
revision and include advisory judgments in the Markdown review queue. A
required Cohere failure can stop the run with partial results. Optional OpenAI
failures are recorded and research continues while the shared deadline allows.
Malformed or late responses cannot become assessments. OpenAI is never used
as an automatic fallback. Remote tracing and
evaluation remain for a later phase.

The shared controller enforces the run's model limits and separately tracks
reported model tokens, reconciled reservations, and billed units. Each
provider has an explicit calibrated reservation floor. The workflow also
accounts for a conservative visible-envelope byte floor, including the
schema and system prompt. These are admission estimates and leave hosted
framing uncertain. Do not generalize the 629-token Cohere smoke observation
to new schemas or model versions. Configured tariff estimates use billed
units when complete and otherwise label the reconciled-token basis. Missing
rates or actual costs remain visible. The approved OpenAI smoke and Cohere
1,024-token follow-up passed. This Phase 3C schema and routing were verified
with mocks, without new paid requests.


### Phase 3 acceptance review

The deterministic evidence gate remains the authority in classification and
report validation. The advisory schema cannot confirm a finding, and the
versioned advisory prompt includes bounded claim and evidence periods and
deterministic evidence roles. Report validation checks route outcomes,
provider and model identity, unique route and assessment links, and the
correspondence between assessments and review revisions. Credential
preflight is lazy and does not count as a model attempt. If a failed attempt
reports usage and a subsequent retry is blocked, the typed failure retains
that attempt's reported usage.

Run an offline acceptance comparison with
`uv run python -m web_research_agent.acceptance --output-dir PATH`.
It runs deterministic-only and mock-assisted workflows against the same two
synthetic fixtures. Both must confirm Alpha, leave Beta unconfirmed, and
preserve identical evidence and claim bindings. The assisted run must record
two advisory assessments. The command writes isolated SQLite, Markdown,
and JSON artifacts and prints a comparison with separate reported and
reconciled tokens, billed units, and tariff estimates.

The separate acceptance command enables paid calls only with `--live`.
The proposed live comparison uses one Cohere Chat V2 request to
`command-r7b-12-2024`, then one OpenAI Responses request to
`gpt-5.4-mini-2026-03-17` only after valid Cohere output. Both receive the
same ambiguous synthetic claim and the fixed advisory output schema.
Each has a 2,048-input-token reservation, 32-token output cap, one attempt,
zero retries, and a 15-second provider timeout. The assisted run targets 45
seconds, reserving 5 seconds for finalization. The baseline has no model
calls. Standard list tariffs at the reserved quantities imply USD
0.00008160 for Cohere and USD 0.00168000 for OpenAI, or USD 0.00176160
combined. This is an estimate, since provider-reported input can exceed
the reservation and the application can detect that only after the call.
[Cohere model card](https://docs.cohere.com/docs/command-r7b) ·
[OpenAI model card](https://developers.openai.com/api/docs/models/gpt-5.4-mini)

The mocked and approved live end-to-end comparisons passed. The live
run made one request per provider with zero retries. Cohere flagged possible
irrelevance and OpenAI flagged uncertainty. Both outputs validated, and
Alpha remained confirmed and Beta unconfirmed in both workflows. The
assisted run took 5.428 seconds and the combined tariff estimate was USD
0.000229575. SQLite reproduced both original report pairs byte for byte. Firecrawl remains disabled pending a pre-hop exact-host enforcement
guarantee. Phase 4 should add redacted Langfuse telemetry and run the
human-labeled benchmark before setting aggregate acceptance thresholds.


### Phase 4 offline observability and evaluation

External telemetry is disabled by default. The research CLI accepts the
explicit `run --langfuse` flag and uses process-only Langfuse credentials
for an explicit HTTPS Langfuse origin. A research run with this
flag persists its trace reference in SQLite and in generated reports.
The reference correlates export attempts and is independent of remote
delivery. The report command never sends telemetry.

Instrumentation buffers allowlisted metadata during execution and exports
after the research result has been committed. It records run outcome,
node timings, per-attempt latency and token accounting, provider and
allowlisted model selection, routing outcomes, billed units, and estimated
costs. Stored monotonic durations are authoritative for node and attempt
latency; replayed SDK spans are issued during export. The SDK receives no
prompts, excerpts, model responses, source URLs, report objects or exception
messages. The isolated provider filters spans to the current trace ID and
research observation names. Export failures are best effort and do not
change research outcomes, retry counts, or persisted reports.

The versioned synthetic benchmark and annotation protocol live in
`benchmarks/`. Draft labels are explicitly marked and require human review
before they can be used as a quality acceptance benchmark. The evaluation
CLI runs deterministic-only, mock Cohere-assisted, and mock Cohere with
independent OpenAI review on either split. It invokes the actual workflow,
writes reports to an isolated temporary directory, and scores the
regenerated SQLite records. Runs use a fixed evaluation date and separate
case databases. Timing can vary. Simulated model outputs, costs and metrics
do not establish live provider quality or actual spend.

Proposed acceptance gates are zero unsupported confirmations and full
deterministic decision consistency across all modes on a human-reviewed
held-out set; exact match for required supporting and conflicting citations
on the synthetic safety cases; and coverage, quality, latency, cost and
failure rates reported with denominators before choosing model thresholds.
Offline tests must prove default-off behavior, trace isolation and
redaction, unchanged outcomes during telemetry failures, reproducible
benchmark results, and rejection of invalid annotations. A separately
approved smoke test must verify external trace receipt and redaction.
Firecrawl remains disabled.

### Phase 4 acceptance preparation

The benchmark remains draft v0.1.0 pending case-by-case human review.
The reviewed version will preserve the development and held-out split and
record reviewer attribution, per-case decisions and a freeze digest.
See the [acceptance packet](benchmarks/ACCEPTANCE.md) for annotation review,
known coverage gaps, the exact Langfuse payload, and the proposed bounded
live benchmark. Offline evaluations now report raw binary, multiclass and
advisory confusion matrices, including explicit abstention counts. The
synthetic telemetry smoke previews the payload by default and exercises
the SQLite trace link, with export available only through an explicit
approval step. Remote receipt and redaction, human label validation, and
paid benchmark results remain acceptance blockers.


#### Langfuse regional transport and receipt

Set `LANGFUSE_BASE_URL` to the intended HTTPS project region.
`LANGFUSE_HOST` is a compatibility alias; conflicting values fail
preflight. Supply `LANGFUSE_PROJECT_ID` and `LANGFUSE_SECRET_KEY` in
the process environment. A project ID in the legacy
`LANGFUSE_PUBLIC_KEY` setting is accepted for existing installations.
The application does not load a dotenv file. Ingestion and read-back use
the same validated configuration and disable proxies, redirects, and
automatic transport retries.

The installed Langfuse 5.3.0 SDK defaults to Basic authentication for
OTLP. The application uses the SDK to construct and filter observations,
then sends the buffered OTLP protobuf in one POST using the documented
Bearer secret, project ID header, and ingestion-version 4 header. The
SDK's internal project identifier is removed from exported scope
attributes. Preflight failures, transport errors, non-200 responses,
and OTLP span rejection have sanitized failure categories. HTTP
acceptance only records ingestion acceptance. A separate single
Observations v2 read-back after a short wait verifies remote receipt,
hierarchy, metadata, redaction and SQLite correlation. Telemetry remains
off by default. Failures do not change research outcomes.

[Langfuse OTLP authentication](https://langfuse.com/integrations/native/opentelemetry) ·
[Langfuse Public API](https://langfuse.com/docs/api-and-data-platform/features/public-api)


The approved US Cloud smoke exported one synthetic trace and read back
14 observations. SQLite, trace IDs, run/child hierarchy, usage and
application metadata matched. The POST returned HTTP 200 with an
unrecognized acknowledgement, so receipt was independently established
by read-back. Observation metadata also contained the service name
and SDK scope name and version. The audit permits those three fields
only with the expected values and excludes the server's top-level
project routing ID from the observation payload check.

#### Frozen Phase 4 benchmark and controlled live comparison

The project user approved all twelve reference labels and revised
annotations on December 20, 2026 UTC. The frozen benchmark is
`benchmarks/phase4-v1.0.json`. The draft remains unchanged. The review
ledger and SHA-256 file record provenance and freeze the split membership,
evidence, annotations and labels.

`python -m web_research_agent.benchmark_live benchmarks/phase4-v1.0.json`
verifies the exact benchmark digest and runs an offline preflight with the
same workflow and guarded budgets as the live experiment. The paid path
requires explicit `--live` and a new output directory. The offline
preflight must exercise exactly 10 Cohere and 5 conditional OpenAI calls
before the live path may proceed. Global provider guards enforce those
ceilings and the controller enforces one attempt per provider per case,
2,048 reserved input tokens, a 32-token output cap, 15-second provider
timeouts and zero retries. Each case has a 45-second application target
with 5 seconds reserved for finalization. The runner uses the frozen
held-out split, the unchanged advisory-v2 prompt, and fixture evidence.
It persists each case's database and validated reports before proceeding.
It performs no Firecrawl requests or telemetry export.

The approved live comparison completed with the exact limits above.
All 15 provider responses validated and there were zero retries or
provider failures. The three modes each produced 1 true confirmation,
7 true negatives, zero false confirmations and exact expected citations.
Cohere and OpenAI advisory macro F1 were 0.556. Both returned uncertainty
for the same two possibly irrelevant references. OpenAI did not change
the deterministic decisions or improve advisory scores on this sample.
Combined estimated cost was USD 0.001244550. See the
[full benchmark report](benchmarks/phase4-v1.0-results.md) for confusion
matrices, per-class metrics, case-level errors and latency.

### Phase 5 opt-in direct HTTPS retrieval

Fixture mode remains the default. `run --direct-https` explicitly selects
seed-only public HTTPS retrieval. Firecrawl, automatic discovery, crawling,
browser execution, subresource requests, nonstandard ports, query strings
and non-ASCII or percent-encoded paths are excluded from this mode. The
existing fixture interfaces and model confirmation gate still apply.
`--max-redirects` accepts zero through two and defaults to two.

The direct adapter validates the original authority and exact permitted
hostname before resolving. A time-bounded, isolated DNS subprocess obtains
the OS resolver's IPv4 and IPv6 answers. The adapter rejects the whole set
if any answer is prohibited or ambiguous, normalizes IPv4-mapped IPv6,
and selects one validated numeric address. It opens a fresh numeric socket,
checks its peer, and upgrades that connection to TLS with the original
hostname and certificate validation. An HTTP/1.1 parser runs over that
connection. No application proxy, cookie jar, auth header, ambient TLS
key logging, automatic redirect, or hidden connection retries are used.
DNS and the TLS exchange share one per-attempt deadline. The controller
also enforces the run deadline and global attempt budget.

The verifier enforces robots policy per origin before fetching evidence.
Robots fetches use the same host, DNS, redirect, byte and time limits.
An unavailable or malformed robots file fails closed. Each admitted hop
uses a controller attempt, including robots, redirect hops and DNS or
transport failures. Per-origin requests are spaced by at least one
second after the previous exchange. Direct requests have no retries.
HTTP framing and body streaming are limited to 32 KiB of response headers
and 512 KiB of body transfer bytes per hop. Only identity-encoded HTML
and plain text in UTF-8 or ASCII are accepted. Ambiguous framing,
attachments, compressed responses and partial oversized bodies are
rejected. HTTP failures, TLS failures, DNS failures, limits and source
policy have sanitized failure categories.

SQLite records direct attempt usage and validated retrieval receipts,
including authorized redirect destinations, UTC observation time and
admitted response byte counts and SHA-256 hashes. A committed document
receipt can support a partial transport result but cannot support a
confirmed research claim. If an authorized later redirect reaches a
document already admitted within this run, its provenance can be reused
without fetching it again. Report regeneration reads SQLite only.
Default remote telemetry remains disabled. Opted-in direct telemetry
exports aggregate attempt count, latency and failure-receipt count,
without URLs or content.

HTML is transport-provenance only. Plain text can contribute a bounded
verbatim contextual excerpt when it contains the exact literal of an
explicitly scoped subject, predicate and object. This is not publisher
attribution; publisher, lineage and publication date remain unknown.
The excerpt can be reviewed under existing advisory policy only when
the user separately enables a model route. The deterministic gate
cannot confirm these unattributed excerpts. No raw page is retained.
Publisher identification, richer HTML extraction and discovery are
deferred.

The offline tests instrument DNS, the numeric socket connection and TLS
arguments, and exercise bounded HTTP streams and persisted partial
reports. The approved IANA smoke below verified public connectivity,
robots handling and transport interoperability for that source.
[Phase 5 proposal](docs/PHASE_5_PROPOSAL.md) ·
[Exact smoke request](docs/phase5-iana-smoke.json)

#### Approved Phase 5 IANA smoke

The single approved smoke completed with exit 0 and `queue_exhausted`
under trace-free SQLite run `e7559f1ddb0c40d19f4eedc897438621`. It
sent exactly two HTTPS GETs to `www.iana.org:443`, first
`/robots.txt`, then the permitted `/domains/reserved` path.
Each DNS resolution returned two validated public addresses. The connector
pinned one address per request, verified the peer matched the pin, and
verified the TLS certificate for `www.iana.org`. Both responses were
HTTP 200. The robots response was 24 bytes of UTF-8 plain text, and the
page was 8,673 bytes of UTF-8 HTML. The full local run took 2.121 seconds.
There were no redirects, retries, blocked policies, model calls, Firecrawl
calls, or telemetry exports.

The robots SHA-256 was
`e5c4b84484ee4216e9373be99380320c25dd94805f99f0a805846f087636553f`.
The page SHA-256 was
`02bff385f8b7b9cce836a384761247007b3687a451caaaf3fac822c518306e29`.
SQLite committed the source receipts, and offline regeneration reproduced
both original reports byte for byte. The smoke established transport
provenance for this run. It produced no claim confirmations.

**Phase 5 acceptance:** complete. The full offline suite passed with 229 tests,
Ruff lint and formatting and mypy passed, and the approved IANA smoke verified
transport provenance and byte-identical offline regeneration. Attributable
evidence extraction belongs to Phase 6.

### Phase 6 seed-driven HTML evidence

The direct adapter passes bounded HTML to a standard-library, non-executing
paragraph extractor. An explicit `claim_scope` with a subject limits
collection to paragraphs containing the scoped statement. The extractor
compares complete paragraphs after decoding entities and normalizing
whitespace for comparison. It preserves the original decoded paragraph in
the citation. It excludes structurally quoted, hidden, script and template
content and does not fetch embedded resources or evaluate stylesheets.
Text with additional assertions or qualifications stays contextual.

The request's optional `html_publishers` list maps exact seed URLs to
operator-reviewed primary publishers. Treat this as an attestation that
the source publishes first-hand information for the scoped claim. HTTPS
and the normalized final URL bind the response to that reviewed source.
A redirect destination cannot inherit the seed's publisher. Markup,
canonical tags, publisher self-labels and model outputs cannot assign
publisher authority. Only a matching, attributable positive or explicit
contrary paragraph reaches the existing deterministic evidence rules.
When a literal explicitly states a date or interval, store that period
separately. Leave publication date unknown. Unattributed or ambiguous
material cannot confirm a claim. The existing optional model routing
can advise on unresolved evidence.

HTML citations carry their document hash and UTC observation timestamp.
Report validation matches each citation to a committed HTML receipt and,
where attributed, to the reviewed publisher URL. SQLite regeneration
retains citation roles and provenance. No raw page is persisted. Offline
acceptance covers attributable support, contextual evidence, historical
scope, publisher-binding enforcement, and a correction that reconciles
a prior confirmation. The frozen benchmark remains unchanged.

#### Proposed live demonstration

[Review the exact IANA request](docs/phase6-iana-demo.json) before approval.
Authorize one GET to `https://www.iana.org/robots.txt` and then at most one
GET to `https://www.iana.org/domains/reserved` if permitted. Use
`www.iana.org:443`, zero redirects, zero retries, five seconds per
operation, a 20-second run target with five seconds for finalization,
32 KiB of headers and a 512 KiB body limit. Model attempt budgets are zero;
omit telemetry and model-routing flags. Firecrawl remains disabled.

```sh
uv run web-research-agent run --direct-https --max-redirects 0 \
  --request docs/phase6-iana-demo.json \
  --db PATH/runs.sqlite --output-dir PATH/reports
```

The request proposes IANA as the first-party publisher for this exact
page and states the expected full paragraph. Its current text was not
fetched in this phase. The demonstration is successful if the retrieved
paragraph matches and the resulting confirmation cites the publisher,
exact decoded text, URL, UTC observation timestamp, and receipt hash in
a regenerable report. If current text differs, the report may contain
context or no finding. Do not tune the extraction or repeat the run
without review. No live requests are authorized by this document.

#### Phase 6 acceptance

The approved IANA run completed with one strong deterministic confirmation
from the complete attributable paragraph at the exact reviewed URL.
Receipt hash, observation time, publisher, and citation matched the
committed SQLite records. Offline report regeneration reproduced both
artifacts byte for byte. The two authorized requests completed with zero
redirects or retries and no model or telemetry calls. Phase 6 passed.

### Phase 7 MVP release preparation

[README.md](README.md) documents locked installation, the offline fixture
workflow, live authorization and setup, reporting, architecture and
limitations. [MVP release notes](docs/MVP_RELEASE.md) retain the verified
live demonstration results. The GitHub publication remains a separate
authorized step.
