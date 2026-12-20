# Phase 5 proposal — authorized public retrieval

**Status:** proposed for review. This design does not authorize
implementation, public retrieval, paid model calls, or telemetry exports.

## Phase 4 baseline and scope

The frozen v1.0.0 held-out benchmark completed 24 case runs across three
modes. Every mode produced one true confirmation, seven true negatives,
zero false confirmations, and exact expected citations. Cohere and OpenAI
each scored 0.556 advisory macro F1. Both called the same two irrelevant
passages uncertain. The independent review added latency and cost without
correcting either error in this small synthetic set. The US Langfuse smoke
verified redacted telemetry and the SQLite trace link. The benchmark did
not validate public retrieval or establish public-web accuracy.

Keep fixture retrieval and deterministic confirmation as defaults. Cohere
remains optional. OpenAI requires explicit independent-review activation and
a successful eligible Cohere route. Neither can expand source scope, supply
provenance, create evidence, or confirm a claim. Keep remote telemetry
opt-in and exclude retrieval inputs and contents from telemetry.

## Firecrawl decision

The installed Firecrawl Python SDK is 4.63.0. Context7 provided current
hosted documentation because its docs index does not pin the Python SDK
version. The local SDK's scrape options and request builder were checked
separately. Hosted Scrape documents an original request URL and a final URL
after redirects. Its public request schema does not document a switch to
return each redirect unfollowed or a caller-enforced allowlist checked
before each network hop. Crawl options such as `allowExternalLinks` and
`allowSubdomains` control discovered links. They do not establish an
exact-host guarantee across redirects, canonicalization, browser
subresources, or upstream provider routing. Client HTTP redirect settings
apply to the connection to Firecrawl. They do not control the hosted
service's outbound connections. Timeouts and disabling SDK auto-resume
are separate from source authorization.

Keep hosted scrape, crawl, mapping, and search-with-scrape disabled.
Final URL validation cannot undo an earlier unauthorized fetch. Search
without page scraping could be considered later as a separately approved
discovery-only feature after verifying it does not trigger outbound page
fetches on behalf of this workflow. Its results would be candidate URLs,
each independently checked before retrieval. Cache-only results do not
establish historical fetch provenance. Self-hosting Firecrawl would still
require a verified policy at every network boundary it uses.

- [Firecrawl Scrape API](https://docs.firecrawl.dev/api-reference/endpoint/scrape)
- [Firecrawl Crawl API](https://docs.firecrawl.dev/api-reference/endpoint/crawl-post)
- [Firecrawl Search API](https://docs.firecrawl.dev/api-reference/endpoint/search)
- [Firecrawl Lockdown Mode](https://www.firecrawl.dev/changelog/lockdown-mode)

## Proposed direct adapter

Start with explicitly approved static seed URLs, no search, link expansion
or browser execution. Expose a separate explicit live retrieval mode;
keep the existing fixture commands and defaults. Isolate retrieval in a
direct HTTP adapter behind the existing typed `RetrievalProvider` and
`ExecutionController`. Keep URL/redirect decisions in the verifier and
enforce pre-connection destination rules independently at the adapter
boundary. Use a narrow one-hop result for a terminal document or an
unfollowed redirect. Fixture pages retain their current contracts. A live
document result may carry temporary bounded bytes and structured origin
metadata. It cannot carry fixture-style assertions as if a publisher had
established them.

The initial extraction path should retain attributable verbatim excerpts
and bounded metadata. Verify publisher attribution, evidence-to-claim
binding and dates independently. A page, page title, canonical link, or
hash alone supplies no claim or publisher proof. Unsupported or ambiguous
extraction remains unconfirmed or yields no finding. Retrieval acceptance
can use a transport/provenance-only smoke test without asking a model or
requiring a confirmed finding.

### Authorization and network policy

| Boundary | Proposed rule |
|---|---|
| Input | Reuse the existing original-authority validator and exact normalized DNS hostname allowlist. Live v1 further restricts requests to explicit HTTPS seeds on port 443, with no IP literals, userinfo, credentials, query strings, or custom headers. Normalize approved paths, cap lengths and strip fragments. Run policy on the original authority before normalization and before DNS or any site connection. |
| Redirects | Turn off transport redirects. Treat only 301, 302, 303, 307 and 308 as eligible redirect statuses. Require a single valid Location, resolve it against the current URL, and reapply scheme, port, raw authority, exact-host, robots and DNS policy before the next hop. Reject a downgrade, unauthorized host, malformed or ambiguous location, loop, or exhausted allowance. An alternate hostname needs its own explicit authorization. Skip redirect bodies. |
| DNS / SSRF | Use a controlled resolver with a deadline and bounded answer count. Inspect both IPv4 and IPv6 answers and reject malformed, ambiguous, mixed public/nonpublic answers, and private, loopback, link-local, unspecified, multicast, reserved, documentation, or otherwise non-globally routable addresses. Normalize mapped IPv6 to its underlying IPv4 policy and reject transition or scoped forms that cannot be evaluated safely. CNAMEs do not authorize another HTTP hostname. An A/AAAA family with no records can be acceptable if the other family resolves cleanly. Resolver timeouts or inconsistent answers fail closed. |
| Connection | Connect to one validated IP without a second hostname resolution while preserving the original hostname for TLS SNI, validated certificate identity and HTTP Host. Disallow ambient proxies, implicit connection fallback, cross-host reuse, cookies, stored credentials and alternate endpoints. Check the connected peer against the selected IP before accepting content. Prefer an established transport with explicit pinned resolution, such as libcurl's `CURLOPT_RESOLVE`, subject to a hermetic proof on supported platforms. Add denied private/metadata ranges at egress where available. |
| Site access | Evaluate `robots.txt` with a declared user agent and an RFC 9309-compatible parser. Its requests and redirects obey the same host, network, budget and size rules. Cache a decision only for its authorized origin and the current run. Start conservatively when robots is unavailable, unreadable, or ambiguous. Stop on authentication challenges, denials, throttling or access barriers. Review applicable source terms before giving live permission. |
| Payload | Use GET only and accept HTML or plain text after checking status and declared media type. Use identity encoding initially. Reject compressed, multipart, binary, attachment, unsupported charset and malformed responses. Bound headers, wire bytes, parser input and extracted text. Do not trust Content-Length as the streaming cap. Reject a truncated or oversized body as a whole. Use a non-executing parser with no subresource, XML entity, browser, or script requests. |
| Time and work | Count every site request, including robots, redirect hops and retries, against the shared controller. Bound DNS, connect/TLS, headers, streaming and parsing within the same monotonic deadline and keep time for finalization. An idle timeout alone is insufficient. Use per-origin throttling and zero retries for first use. If later enabled, retry only transient failures and reauthorize/re-resolve before reconnecting. Policy failures, invalid responses and unsafe destinations are terminal for that candidate. |
| Provenance | Record the requested URL, admitted final URL, safe hop results, HTTP status, type, UTC observation time, claimed publication date separately, digest of admitted bytes and extraction method/version. A canonical URL is informational and never a fetch instruction. Keep structured attempt, redirect, robots, and failure receipts in SQLite. Persist validated evidence and decisions incrementally with existing transaction and resume semantics. Omit raw documents, unauthorized Location text, sensitive URLs, DNS details and exception bodies from exports and traces. |
| Outcomes | Include separate direct-provider attempt and failure metrics in existing usage and report contracts with backward-compatible defaults. Preserve completed/partial/failed semantics. Rejected evidence cannot make a report look complete when required work was blocked. Regeneration reads SQLite locally and performs no fetches. Network telemetry uses category/count/latency fields only and is opt-in. |

Defensive references cover DNS pinning, disabling automatic redirects,
TLS hostname verification, and `robots.txt` interpretation. Application
source policy remains stricter where it rejects a robots redirect to an
unauthorized host or declines to proceed without a usable policy.
[OWASP SSRF prevention](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html)
· [libcurl pinning](https://curl.se/libcurl/c/CURLOPT_RESOLVE.html)
· [libcurl TLS hostname verification](https://curl.se/libcurl/c/CURLOPT_SSL_VERIFYHOST.html)
· [RFC 9309](https://www.rfc-editor.org/rfc/rfc9309.html)

The direct adapter gives the application control over outbound connections
and auditable provenance. It takes on bounded DNS, transport, attribution,
and policy maintenance. It intentionally excludes JavaScript-rendered
pages, PDFs, alternate ports, unrestricted discovery and sites requiring
authentication. If the transport cannot guarantee pinning and an absolute
deadline on a platform, live retrieval on that platform stays disabled.

## Offline acceptance tests

Use an injected resolver, clock, one-hop transport, and socket/connector
instrumentation so tests assert that rejected destinations receive zero
connections. No real DNS or public requests are needed.

- Reject malformed and out-of-scope seeds before DNS. Cover an authorized
  relative redirect, separately authorized cross-host redirects, deceptive
  hostname suffixes, subdomains, HTTP downgrade, malformed or duplicate
  Locations, loops, and hop exhaustion. Verify no extra requests.
- Reject private IPv4/IPv6, mapped IPv6, loopback, link-local, metadata,
  multicast, special ranges, and mixed public/nonpublic answers. Simulate
  a DNS answer changing between policy evaluation and connection. Prove
  that actual connects use the approved pinned IP, with the original TLS
  hostname and certificate verification, and that proxies or alternate
  lookups cannot bypass the guard.
- Exercise robots allow, disallow, redirect, unavailable and timeout
  cases. Verify rate-limit behavior and credential-free requests.
- Exercise missing, wrong and misleading Content-Length, oversized
  chunked responses, prohibited compression and media types, unsupported
  charsets, byte/header caps, truncated responses and slow-stream deadlines.
  Check that rejected bytes do not reach extraction or evidence.
- Exercise DNS failure, TLS failure, connection reset, timeout, 429 and
  transient 5xx outcomes with exact attempt counts and no hidden retries.
  Verify partial persistence, regeneration without the network, failure
  isolation, and stable trace redaction.
- Exercise unattributed and historical excerpts, misleading canonical
  links and instruction-like content. Phase 1–4 safety regressions and the
  frozen deterministic benchmark must retain their expected outcomes.

## Proposed first live smoke

Request separate permission after offline acceptance and a terms review.
Proposed control is the public IANA documentation page
`https://www.iana.org/domains/reserved`. Authorize exactly
`www.iana.org:443` and exactly two potential GETs, first
`https://www.iana.org/robots.txt` and then the page only if permitted.
No redirects, retries, fallback, query strings, model calls, Firecrawl
calls or telemetry export. Use maximum two site requests, five seconds
per operation, a 20-second run target including five seconds for
finalization, a 32 KiB header cap and a 512 KiB streaming body cap per
response. Stop on any policy or transport failure. Confirm request counts,
destination and TLS pinning, matching stored provenance, redacted reports,
correct outcome and SQLite regeneration. No finding needs to be confirmed.
The URL and current site behavior were not tested in preparation.

## Release gates

1. Review this design and approve the direct adapter as the initial
   alternative to the Firecrawl integration in SPEC.md. Set a bounded
   initial redirect allowance of two hops per seed with sequential
   requests. The smoke overrides this allowance to zero.
2. Complete the offline integration tests, including connection-level
   pinning on each supported deployment platform. Run pytest, Ruff, mypy,
   and `git diff --check`. Require zero network attempts to rejected
   destinations and zero unsupported confirmations. There must be no
   implicit retry, fallback, or background requests.
3. Demonstrate incremental SQLite receipts, conservative partial
   outcomes, byte-stable regeneration for the same stored run, and
   redacted observability. Confirm fixture and advisory behavior still
   matches the existing contract.
4. Obtain separate authorization for the two-request smoke and record its
   result. Keep live retrieval disabled until this acceptance succeeds.
   This narrow smoke does not validate broader crawling, discovery, or
   publisher attribution.

## Implemented transport and exact smoke invocation

The implementation uses the existing locked h11 HTTP/1.1 parser with a
standard-library numeric socket and verified TLS upgrade. This avoids
introducing a separate libcurl executable/binding. Only the transport
receives the numeric destination. The verifier receives bounded results
and independently decides whether to advance a redirect. The fixture path remains the default unless direct mode is explicitly selected.
HTML currently yields provenance only. Plain-text extraction records
only an unattributed literal for an explicitly scoped claim and cannot
confirm it.

After approval of the source terms and the exact two-request plan, use
the checked-in [smoke request](phase5-iana-smoke.json) with isolated
artifact paths:

```sh
uv run web-research-agent run --direct-https --max-redirects 0 \
  --request docs/phase5-iana-smoke.json \
  --db PATH/runs.sqlite --output-dir PATH/reports
```

Verify from local SQLite and reports that the only admitted connections
are to validated addresses for `www.iana.org`, the robots check precedes
any page fetch, the response receipt and digest are present on success,
and no model, Firecrawl or telemetry operation is recorded. Regenerate
into a second directory and compare both reports. A robots denial, redirect,
unsupported response, timeout or other guard failure is an acceptable
stop condition for the smoke and must produce the corresponding failure
report. Source availability and current robots rules were not checked
during offline implementation.
