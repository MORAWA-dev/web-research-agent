# MVP release candidate

The local CLI supports offline fixtures and opt-in, seed-only HTTPS
research. A reviewed publisher and a complete matching HTML paragraph can
produce a citation-backed deterministic confirmation. Findings, provenance,
and execution results are persisted in SQLite. The README provides
installation and reproducible CLI examples.

## Verified IANA demonstration

Run `6422df58f4aa44f7996f5c1c9d3027db` completed on December 20, 2026
UTC. The two authorized GETs retrieved `robots.txt` (24 bytes, HTTP 200,
SHA-256 `e5c4b84484ee4216e9373be99380320c25dd94805f99f0a805846f087636553f`)
and the permitted IANA documentation page (1.58s total retrieval latency).
There were no redirects, retries, model calls, Firecrawl calls, or
telemetry exports.

| Field | Verified result |
|---|---|
| Outcome | Completed, exit 0, `queue_exhausted` |
| Deterministic decision | One confirmed finding with strong evidence |
| Finding | `As described in RFC 2606 and RFC 6761, a number of domains such as example.com and example.org` — `are maintained` — `for documentation purposes. These domains may be used as illustrative examples in documents without prior coordination with us. They are not available for registration or transfer` |
| Publisher | Internet Assigned Numbers Authority |
| Source | [IANA Reserved Domains](https://www.iana.org/domains/reserved) |
| Observation | `2026-12-20T15:50:08.598066Z` |
| Publication date and supported period | Unknown |
| Current status | Unknown |
| Document | 8,673-byte HTML response, HTTP 200 |
| Document SHA-256 | `02bff385f8b7b9cce836a384761247007b3687a451caaaf3fac822c518306e29` |
| SQLite regeneration | Markdown and JSON reproduced byte for byte |

The evidence gate matched the complete retrieved paragraph and validated
its committed document receipt, source role and publisher binding. The
benchmark and source request are included in the repository. Environment
credentials, raw network responses, and generated SQLite files are
excluded from the candidate. Review repository visibility and licensing
before publishing.
