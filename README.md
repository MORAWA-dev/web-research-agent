# Public-web research workflow

Phase 2 runs an offline, sequential LangGraph workflow over synthetic evidence.
See [SPEC.md](SPEC.md) for the evidence rules and execution outcomes.

## Run the synthetic example

```sh
uv run web-research-agent run \
  --request tests/fixtures/phase2/request.json \
  --fixtures tests/fixtures/phase2/corpus.json \
  --db data/phase2-demo.sqlite \
  --output-dir outputs/phase2-demo
```

The CLI prints a run ID, research and export outcomes, and both report paths.
Use the printed run ID to regenerate reports from SQLite.

```sh
uv run web-research-agent report \
  --run-id RUN_ID \
  --db data/phase2-demo.sqlite \
  --output-dir outputs/phase2-regenerated
```

Exit codes are 0 for completed research with both exports, 2 for a usable
partial run or recoverable export failure, and 1 for a failed run without
usable results. The example uses invented companies and the reserved
`research.example` hostname. Fixture references are resolved locally.

Set `claim_scope` to the exact `predicate` and `claim_object` expected from
the corpus. It can also restrict `canonical_subject`. The fixture workflow
keeps unclear matches unconfirmed.
