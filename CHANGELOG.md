# Changelog

All notable changes to NMAFC are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Note: versions below `0.2.0` were not published to PyPI. They are recorded here
from the git history so the release trail is continuous.

## [Unreleased]

### Changed

- **Extraction gate (`NMAFC_EXTRACTION_GATE=1`) no longer loses or hides queued
  turns.** They are written to Cold ROM (a new `pending_turns` table, SQLite and
  PostgreSQL) and picked up after a restart, also when the gate is turned off.
  `recall()` and `process_turn()` quote them after the stored facts, with no
  model call, until they are extracted.
- A queued turn keeps the assistant message it replies to, and an answer such as
  "yes" is judged with its question instead of being skipped as chatter.
- A turn over 2,000 characters is extracted at once, and a queue over 6,000
  characters flushes, so one flush is never too much for one call.
- When the flush that a `remember()` triggers fails, that turn is not left queued,
  so a caller that retries does not store it twice.
- `erase_entity()` and `forget_entity()` extract queued turns first, so that a
  queued turn cannot bring the entity back.
- MCP `memory_remember` replies carry `queued`.

The gate is still off by default.

## [0.4.1] — 2026-12-16

### Fixed

- **S3/object-store stale LanceDB handle recovery (`HotStorage._retry_read`):**
  Made missing-fragment detection case-insensitive and S3-aware (`"not found"`,
  `"nosuchkey"`, `"no such file"`, `"404"`) and routed all remaining mutating
  and count methods (`update_weight`, `apply_weight_updates`, `delete`,
  `delete_many`, `update_reinforcement`, `apply_reinforcements`,
  `apply_relation_updates`, `erase_conversation`, `count`, `clear`) through
  `_retry_read`. Previously, when one tenant ran `purge_versions()` on a shared
  S3-backed LanceDB table (e.g. AWS S3 or SeaweedFS), other cached tenant
  handles hit `RuntimeError: ... 404 Not Found / NoSuchKey` without reopening
  onto the compacted table head.

## [0.4.0] — 2026-12-16

### Added

- **Physical hard erasure (`erase_entity`, `erase_record`, `erase_conversation`,
  and `EraseResult`):** permanently deletes memories across Hot RAM (LanceDB
  with immediate fragment compaction and version purge), Cold ROM (SQLite with
  `PRAGMA secure_delete=ON`, FTS5 delete trigger + optimize, verbatim
  `turn_text`/`turn_vectors` scrubbing, `VACUUM`, and
  `PRAGMA wal_checkpoint(TRUNCATE)`; plus PostgreSQL support), and `EventLog`,
  while scrubbing dangling `related_entities` / `overrides_entity` pointers,
  dropping buffered deferred reinforcements, and preserving the conversation
  turn clock monotonically via a persistent `turn_clock` table. Soft
  `forget_entity()` and `forget_record()` remain temporal invalidation with
  history preserved.
- Opt-in `DecayConfig.evict_invalidated_from_hot` (default `False`): when
  enabled, overrides and `forget_*` physically remove superseded rows from Hot
  RAM instead of freezing their weight there while Cold ROM retains the
  invalidated history.
- REST hard-delete endpoints: `DELETE /v1/memories/{id}?hard=true` and
  `DELETE /v1/memories?hard=true`.
- MCP hard-delete support: `memory_forget(..., hard_delete=True)` and
  `memory_erase_conversation(..., confirm=True)` (requires explicit
  confirmation to guard against accidental wipes).

### Fixed

- MCP conversational tools (`memory_recall`, `memory_remember`, `memory_forget`,
  `memory_erase_conversation`) inside `create_server()` are now registered as
  `async def` and await the underlying async `NeuromorphicMemory` methods
  directly, fixing a `RuntimeError: asyncio.run() cannot be called from a
  running event loop` crash when FastMCP invokes them on its active event loop.

## [0.3.0] — 2026-12-11

### Added

- **Anchored notes** (`nmafc.code.notes`, MCP tools `note_add` / `note_recall`).
  Findings about code are stored exactly as written, with no model call and no
  embedding, each anchored to a file or to one symbol (enforcing repository-root
  path containment). A note is `fresh` while its anchor still hashes to what it
  did, `stale` once it does not, and `missing` if the anchor is gone. Stale
  notes are returned flagged, after fresh ones. Notes live in the NMAFC data
  directory, never in the repository. Recall has a relevance bar
  (`min_coverage`, default 0.3): a note must cover that share of the question's
  words, rare words counting for more, so a question the notes know nothing
  about returns nothing. Plurals fold onto singulars. The default comes from a
  12-question probe, not a benchmark.
- MCP tool `symbol_context`: the source of the symbols a question names plus
  their callers and callees, under a hard token budget. This exposes the
  existing budgeted renderer, which no tool reached before.
- `memory_recall` (MCP): `max_tokens` caps the returned context; `min_score` is
  a relevance floor that returns an empty context and `relevant: false` when
  nothing scores above it; the reply now carries `token_estimate`.
- `memory_remember` (MCP): `occurred_at`, defaulting to today's UTC date.
- **Best-of-k write gate** (`nmafc.integration.write_gate.GatedExtractor`,
  opt-in via `NMAFC_WRITE_GATE_K > 1`): runs `k` concurrent extractions per turn
  (with cost-saving cascade mode) and merges deterministically; carries
  cross-sample `agreement` provenance into `MemoryRecord` and persists it in
  `HotStorage` (with automatic LanceDB schema migration for existing stores).
- **Heuristic extraction gate for `remember()`**
  (`nmafc.integration.extraction_gate`, opt-in via `NMAFC_EXTRACTION_GATE=1`):
  skips anchored chatter without an LLM call, fast-paths critical turns
  (remember-me requests, health, overrides, decisions, file paths), and queues
  other turns for batched session-end extraction via
  `flush_pending_extraction()`, cap auto-flush (`NMAFC_EXTRACTION_GATE_BATCH`,
  default 8), and best-effort `close()` flush. Adds `queued` to
  `RememberResult`.
- Provider real token accounting (`ingest_tokens` / `answer_tokens`) on OpenAI
  and Azure providers, plus `kaggle/` model-proxy factory route
  (`KAGGLE_MODEL_PROXY_KEY` / `KAGGLE_MODEL_PROXY_URL`).

### Changed

- **Breaking (MCP `memory_recall`):** `top_hits` no longer repeats each fact's
  text by default, which roughly doubled the reply. Pass `include_facts=true`
  for the previous shape.

### Not measured

- Whether anchored notes or `symbol_context` make an agent cheaper or more
  accurate on real coding tasks. The mechanisms are exact and unit-tested; the
  benefit is a hypothesis until there is a benchmark behind it.

## [0.2.1] — 2026-12-06

### Changed

- Licence switched from PolyForm Noncommercial 1.0.0 to Apache License 2.0
  (`Apache-2.0`). Packaging metadata, `LICENSE`, `LICENSES/`, `REUSE.toml`,
  `NOTICE`, `CITATION.cff`, `README.md`, `llms.txt`, `CONTRIBUTING.md`, and
  `CONTRIBUTOR_LICENSE_AGREEMENT.md` updated to match. The LoCoMo benchmark
  dataset remains CC BY-NC 4.0 (see `NOTICE`).

### Fixed

- `GET /api/memory/search` returned HTTP 500 because `search_memory` was a sync
  route calling `asyncio.get_event_loop()` inside an AnyIO worker thread; the
  route is now `async def` and awaits `embed_single` directly, and remaining
  `asyncio.get_event_loop()` calls in `wrapper.py`, `rest_memories.py`, and
  `bedrock_provider.py` were replaced with `get_running_loop()` or removed.
- `forget_entity` and `forget_record` now propagate `invalid_at` to Cold ROM
  (mirroring overrides, including pruned-to-cold facts for `forget_entity`) and
  log suppression events, preventing rollback from resurrecting forgotten facts.
  `ColdStorage.max_turn()` and `PostgresColdStorage.max_turn()` now include
  `MAX(invalid_at)` alongside `MAX(turn)` (without short-circuiting on
  `turn_text`), so the turn clock no longer rewinds after forget + reopen.

## [0.2.0] — unreleased

Licence, packaging and library-usability release. First version intended for
PyPI.

### Added

- `LICENSE` (PolyForm Noncommercial 1.0.0), `NOTICE`, `CONTRIBUTING.md`,
  `CONTRIBUTOR_LICENSE_AGREEMENT.md`, `SECURITY.md`.
- Project metadata: licence, classifiers, keywords, `[project.urls]`.
- `NOTICE` records LoCoMo benchmark attribution under CC BY-NC 4.0.
- Public exception hierarchy `nmafc.exceptions` (`NmafcError`,
  `MissingAPIKeyError`, `MissingExtraError`, `ProviderNotConfiguredError`,
  `StorageError`), exported from the top-level package together with the full
  public surface (`__all__`).
- Provider-aware errors at the public boundary: a missing key names the env var
  for the selected provider (e.g. `GROQ_API_KEY`); an unconfigured Azure route
  names `AZURE_OPENAI_ENDPOINT`; a missing optional SDK names the exact
  `nmafc[extra]` install command.
- `SyncNeuromorphicMemory.from_env` / `from_openai` constructors, for parity
  with the async class.
- `StorageConfig.storage_options`, forwarded to `lancedb.connect` — region,
  endpoint and session credentials for S3-compatible hot stores.
- `fastembed` dependency group: `pip install nmafc[fastembed]` for key-free
  local embeddings.
- PostgreSQL cold-store integration suite, run in CI against an ephemeral
  Postgres service container (previously the backend had no tests at all).
- `CONTRIBUTING.md` release runbook; tag-driven release workflow publishing via
  PyPI Trusted Publishing (no API token in CI).

### Changed

- Licence switched from Apache-2.0 to PolyForm Noncommercial 1.0.0: free for
  any non-commercial use (personal, research, education, non-profit,
  government); commercial use now requires a separate licence. Packaging
  metadata, `REUSE.toml`, `NOTICE`, `CITATION.cff`, `CONTRIBUTING.md` and the
  CLA updated to match. The LoCoMo dataset remains CC BY-NC 4.0.
- Packaging declares both authors.
- Default data location is the per-user platform directory (macOS Application
  Support / XDG data home / `%APPDATA%`), overridable with `NMAFC_DATA_DIR`.
  The old cwd-relative `./data` default stranded data wherever a script ran.
  Nothing moves automatically: a one-time notice names the
  `NMAFC_DATA_DIR=./data` escape hatch when a legacy tree is found.
- Hot-store connect failures raise `StorageError` — S3 paths name the AWS
  credential chain, local paths name the file/permission check.
- `nmafc init` prompts with the resolved data directory, shows it in the final
  panel, and generates snippets that import from the top-level package.
- Container image pins `NMAFC_DATA_DIR=/app/data` so the compose volume keeps
  binding the stores.
- CI: Python 3.11/3.12/3.13 matrix; a wheel job that builds the distributions,
  audits their contents, and smoke-tests a clean-venv install; the Postgres
  cold-store job.

### Fixed

- Record IDs were interpolated into LanceDB SQL filters inside bare single
  quotes; every id, entity name and scope value now goes through SQL string
  escaping first (208 new tests covering quote-bearing and malicious IDs).

### Known gaps

See `SECURITY.md` for the current security posture and the plan phase that
addresses each item. The most significant remaining: the web server defaults
open.

---

## [0.1.0] — unreleased

Initial internal version. Never published to PyPI.

### Added

- Two-tier memory substrate: LanceDB hot tier (ANN cosine), SQLite cold tier
  (FTS5 + archive vectors).
- Exponential decay with long-term potentiation across three memory types
  (`CoreAnchor`, `ActiveContext`, `EphemeralState`).
- Five-channel reciprocal rank fusion with an additive grounding bonus.
- Graded hydration: top-20 atomic facts plus hydrated source turns.
- `NeuromorphicMemory` (async) and `SyncNeuromorphicMemory` in-process API:
  `process_turn`, `recall`, `remember`, `forget_entity`, `forget_record`,
  `ingest_updates`, `consolidate`, `rollback`.
- Providers: OpenAI, Anthropic, Azure OpenAI, AWS Bedrock, plus
  OpenAI-compatible endpoints (Groq, OpenRouter, Together, Ollama, LM Studio,
  vLLM) and local `fastembed` embeddings.
- Postgres cold-tier backend (`psycopg2`).
- FastAPI web server, REST API, and in-app memory explorer.
- MCP server exposing `memory_recall`, `memory_remember`, `memory_forget`, and
  the offline code-memory tools `index_repo`, `find_callers`, `repo_status`.
- CLI: `nmafc start`, `init`, `chat`, `eval locomo`.
- Paired LoCoMo benchmark harness with McNemar exact testing.
- Code-memory subsystem: AST symbol index with forward and reverse references.
- 625 tests.

### Known issues

- No licence file (fixed post-0.1.0, above).
- `uv.lock` stale; `mcp` absent from the resolved set.
- Web server defaults open; no key-to-tenant binding; no rate limiting.
- `record_id` interpolated unescaped into LanceDB predicates.
- Postgres backend has no tests and discards embeddings.
- Container image installs `.[web]` only, so it cannot call an LLM, serve MCP,
  or use Postgres.
- `fastembed` is advertised in the README but is in no dependency group.
- `examples/custom_provider.py` calls `from_providers`, which exists only on the
  sync class.

[Unreleased]: https://github.com/blok-hamster/nmafc/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/blok-hamster/nmafc/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/blok-hamster/nmafc/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/blok-hamster/nmafc/compare/v0.2.0...v0.2.1