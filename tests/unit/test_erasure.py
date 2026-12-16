"""Behavioral and forensic byte-level tests for physical memory erasure.

Verifies:
- `erase_entity`, `erase_record`, and `erase_conversation` (async and sync)
  physically delete records across Hot RAM (LanceDB), Cold ROM (SQLite + FTS5 +
  `turn_text` + `turn_vectors`), and `EventLog`.
- Dangling `related_entities` / `overrides_entity` references are scrubbed from
  surviving records.
- Raw on-disk bytes across every file under the data directory contain zero
  occurrences of erased canary strings after `purge_storage=True`.
- The conversation turn clock remains monotonic across reopen after entity or
  record erasure, and resets cleanly to 0 after `erase_conversation`.
- Multi-tenant isolation holds when sharing storage files across tenants.
- Deferred LTP reinforcement buffers and extraction-gate queues are cleaned up.
- Opt-in `DecayConfig.evict_invalidated_from_hot=True` removes superseded rows
  from Hot RAM while keeping Cold ROM history intact.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from nmafc import EraseResult, NeuromorphicMemory, NMafcConfig, SyncNeuromorphicMemory
from nmafc.integration.base import EmbeddingProvider, LLMProvider
from nmafc.schemas.memory import DecayConfig, MemoryStateUpdate, MemoryType
from nmafc.storage.config import StorageConfig

EMBED_DIM = 16


class DeterministicEmbedder(EmbeddingProvider):
    """Offline character-ngram embedder with non-zero unit vectors."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.05] * EMBED_DIM
            for i, b in enumerate(text.lower().encode("utf-8")):
                vec[i % EMBED_DIM] += ((b % 37) + 1) / 37.0
            norm = sum(v * v for v in vec) ** 0.5
            out.append([v / norm for v in vec])
        return out


class QueuedLLMProvider(LLMProvider):
    def __init__(self) -> None:
        self._queue: list[tuple[str, list[MemoryStateUpdate]]] = []

    def push(self, text: str, updates: list[MemoryStateUpdate]) -> None:
        self._queue.append((text, updates))

    async def chat_with_extraction(
        self, messages: list[dict[str, Any]], system_prompt: str
    ) -> tuple[str, list[MemoryStateUpdate]]:
        if not self._queue:
            return "ok", []
        return self._queue.pop(0)


def _make_config(
    root: Path,
    *,
    agent_id: str = "default",
    conversation_id: str = "default",
    decay: DecayConfig | None = None,
) -> NMafcConfig:
    return NMafcConfig(
        storage=StorageConfig(
            hot_uri=str(root / "hot.lancedb"),
            cold_uri=str(root / "cold.db"),
            event_log_uri=str(root / "events.db"),
            embedding_dim=EMBED_DIM,
            agent_id=agent_id,
            conversation_id=conversation_id,
        ),
        decay=decay or DecayConfig(),
    )


def _make_memory(
    root: Path,
    *,
    agent_id: str = "default",
    conversation_id: str = "default",
    decay: DecayConfig | None = None,
    llm: QueuedLLMProvider | None = None,
) -> tuple[NeuromorphicMemory, QueuedLLMProvider]:
    provider = llm or QueuedLLMProvider()
    mem = NeuromorphicMemory(
        llm_provider=provider,
        embedding_provider=DeterministicEmbedder(),
        config=_make_config(
            root, agent_id=agent_id, conversation_id=conversation_id, decay=decay
        ),
    )
    return mem, provider


def _scan_dir_for_bytes(root: Path, needle: bytes) -> list[str]:
    """Return relative paths of every regular file under `root` containing `needle`."""
    hits: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if needle in path.read_bytes():
            hits.append(str(path.relative_to(root)))
    return hits


@pytest.fixture(autouse=True)
def _pin_embed_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NMAFC_EMBEDDING_DIM", str(EMBED_DIM))


@pytest.mark.asyncio
async def test_erase_entity_removes_from_all_stores_links_and_rollback(
    tmp_path: Path,
) -> None:
    mem, llm = _make_memory(tmp_path)
    try:
        # Turn 1: sensitive entity
        llm.push(
            "Noted.",
            [
                MemoryStateUpdate(
                    entity_name="vault_secret",
                    fact_content="Vault passcode is ALPHA_9911.",
                    memory_type=MemoryType.CORE_ANCHOR,
                )
            ],
        )
        await mem.remember([{"role": "user", "content": "My vault passcode is ALPHA_9911"}])

        # Turn 2: surviving entity linked to the sensitive entity
        llm.push(
            "Noted.",
            [
                MemoryStateUpdate(
                    entity_name="home_office",
                    fact_content="Home office holds the safe.",
                    memory_type=MemoryType.CORE_ANCHOR,
                    related_entities=["vault_secret"],
                )
            ],
        )
        await mem.remember([{"role": "user", "content": "The safe is in my home office"}])

        # Exercise retrieval so EventLog records RETRIEVAL events too.
        await mem._router.retrieve("vault passcode", mem.current_turn, event_logger=mem._event_log)
        assert mem._event_log.get_entity_history("vault_secret")

        res = await mem.erase_entity("vault_secret")
        assert isinstance(res, EraseResult)
        assert res.hot_deleted == 1
        assert res.cold_deleted == 1
        assert res.turn_texts_deleted == 1
        assert res.events_deleted >= 1
        assert res.purged_on_disk is True

        # Recall sees home_office, never vault_secret.
        recalled = await mem.recall("ALPHA_9911 vault passcode")
        assert "ALPHA_9911" not in recalled.context
        assert all(h.entity_name != "vault_secret" for h in recalled.hits)

        # Hot RAM has no vault_secret and scrubbed dangling link from home_office.
        hot_records = mem._hot.get_all()
        assert [r.entity_name for r in hot_records] == ["home_office"]
        assert "vault_secret" not in hot_records[0].related_entities

        # Cold ROM + FTS5 + turn_text + surviving related_entities are clean.
        assert mem._cold.count_total() == 1
        assert mem._cold.keyword_search("ALPHA_9911") == []
        assert mem._cold.all_turn_text() == {2: "The safe is in my home office"}
        surviving_cold = mem._cold.get_active_events()
        assert len(surviving_cold) == 1
        assert "vault_secret" not in (surviving_cold[0].get("related_entities") or "")

        # EventLog has zero entries for vault_secret.
        assert mem._event_log.get_entity_history("vault_secret") == []

        # Rollback to turn 2 cannot resurrect vault_secret.
        restored = await mem.rollback(to_turn=2)
        assert restored == 1
        assert [r.entity_name for r in mem._hot.get_all()] == ["home_office"]
    finally:
        mem.close()


@pytest.mark.asyncio
async def test_erase_entity_forensic_byte_level_disk_scrub(tmp_path: Path) -> None:
    """After erase_entity(..., purge_storage=True) + close(), zero raw bytes of
    either the entity name or its secret fact remain anywhere on disk."""
    canary_secret = "CANARY_SECRET_9948172"
    canary_entity = "canary_entity_7712"
    survivor_fact = "KEEP_SURVIVING_4410"

    mem, llm = _make_memory(tmp_path)
    try:
        llm.push(
            "Got it.",
            [
                MemoryStateUpdate(
                    entity_name=canary_entity,
                    fact_content=f"Private credential {canary_secret}.",
                    memory_type=MemoryType.ACTIVE_CONTEXT,
                )
            ],
        )
        await mem.remember([
            {"role": "user", "content": f"Remember {canary_secret} under {canary_entity}"}
        ])

        llm.push(
            "Got it.",
            [
                MemoryStateUpdate(
                    entity_name="surviving_note",
                    fact_content=f"Public note {survivor_fact}.",
                    memory_type=MemoryType.CORE_ANCHOR,
                    related_entities=[canary_entity],
                )
            ],
        )
        await mem.remember([
            {"role": "user", "content": f"Also keep {survivor_fact} in mind"}
        ])

        # Trigger retrieval + EventLog writes + multiple LanceDB versions.
        await mem._router.retrieve(canary_secret, mem.current_turn, event_logger=mem._event_log)
        mem._router.flush_reinforcements()

        res = await mem.erase_entity(canary_entity, purge_storage=True)
        assert res.hot_deleted == 1
        assert res.cold_deleted == 1
        assert res.turn_texts_deleted == 1
        assert res.purged_on_disk is True
        turn_before_close = mem.current_turn
    finally:
        mem.close()

    # Forensic raw-byte scan over every file in the storage directory.
    assert _scan_dir_for_bytes(tmp_path, canary_secret.encode()) == []
    assert _scan_dir_for_bytes(tmp_path, canary_entity.encode()) == []
    # Sanity check: the surviving fact is still physically stored on disk.
    assert _scan_dir_for_bytes(tmp_path, survivor_fact.encode()) != []

    # Reopening preserves the surviving fact and the monotonic turn clock.
    reopened, _ = _make_memory(tmp_path)
    try:
        assert reopened.current_turn == turn_before_close
        recalled = await reopened.recall(survivor_fact)
        assert survivor_fact in recalled.context
        assert canary_secret not in recalled.context
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_erase_record_forensic_scrub_and_soft_forgotten_record(
    tmp_path: Path,
) -> None:
    canary_secret = "RECORD_CANARY_88312"
    canary_entity = "record_canary_entity_661"

    mem, llm = _make_memory(tmp_path)
    try:
        llm.push(
            "",
            [
                MemoryStateUpdate(
                    entity_name=canary_entity,
                    fact_content=f"Token is {canary_secret}.",
                    memory_type=MemoryType.CORE_ANCHOR,
                )
            ],
        )
        await mem.remember([{"role": "user", "content": f"My token is {canary_secret}"}])
        llm.push(
            "",
            [
                MemoryStateUpdate(
                    entity_name="city",
                    fact_content="Lives in Vienna.",
                    memory_type=MemoryType.CORE_ANCHOR,
                    related_entities=[canary_entity],
                )
            ],
        )
        await mem.remember([{"role": "user", "content": "I live in Vienna"}])

        rec = mem._hot.get_by_entity(canary_entity)[0]
        # Soft-forget first to confirm erase_record also deletes invalidated records.
        assert await mem.forget_record(rec.id) is True

        res = await mem.erase_record(rec.id, purge_storage=True)
        assert res.hot_deleted == 1
        assert res.cold_deleted == 1
        assert res.turn_texts_deleted == 1
        assert res.events_deleted >= 1
        assert res.purged_on_disk is True

        # Second erase_record on the same ID is a clean no-op.
        noop = await mem.erase_record(rec.id, purge_storage=True)
        assert noop.hot_deleted == 0
        assert noop.cold_deleted == 0
        assert noop.events_deleted == 0
        assert noop.purged_on_disk is False
    finally:
        mem.close()

    assert _scan_dir_for_bytes(tmp_path, canary_secret.encode()) == []
    assert _scan_dir_for_bytes(tmp_path, canary_entity.encode()) == []
    assert _scan_dir_for_bytes(tmp_path, b"Vienna") != []


@pytest.mark.asyncio
async def test_erase_conversation_wipes_scope_resets_clock_and_drains_queues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NMAFC_EXTRACTION_GATE", "1")
    canary = "CONV_WIPE_CANARY_55123"
    queued_secret = "QUEUED_TURN_CANARY_9991"

    mem, llm = _make_memory(tmp_path)
    try:
        # Critical turn ("remember ...") extracts immediately even with gate on.
        llm.push(
            "",
            [
                MemoryStateUpdate(
                    entity_name="wipe_target",
                    fact_content=f"Data {canary}.",
                    memory_type=MemoryType.CORE_ANCHOR,
                )
            ],
        )
        await mem.remember([{"role": "user", "content": f"Remember that my data is {canary}"}])

        # Non-critical PASS turn queues in _pending_extractions.
        r_queued = await mem.remember([
            {"role": "user", "content": f"By the way I noticed {queued_secret} earlier today"}
        ])
        assert r_queued.queued is True
        assert len(mem._pending_extractions) == 1

        # Populate deferred reinforcement buffer too.
        await mem._router.retrieve(canary, mem.current_turn, event_logger=mem._event_log)
        assert mem._router._pending_reinforcements

        res = await mem.erase_conversation(purge_storage=True)
        assert res.hot_deleted == 1
        assert res.cold_deleted == 1
        assert res.turn_texts_deleted == 1
        assert res.events_deleted >= 1
        assert res.purged_on_disk is True
        assert mem.current_turn == 0
        assert len(mem._pending_extractions) == 0
        assert mem._router._pending_reinforcements == {}
    finally:
        mem.close()

    assert _scan_dir_for_bytes(tmp_path, canary.encode()) == []
    assert _scan_dir_for_bytes(tmp_path, queued_secret.encode()) == []

    reopened, _ = _make_memory(tmp_path)
    try:
        assert reopened.current_turn == 0
        assert reopened._hot.get_all() == []
        assert reopened._cold.count_total() == 0
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_erase_multi_tenant_isolation(tmp_path: Path) -> None:
    """Erasing in (agent_a, conv_1) must leave (agent_b, conv_1) and
    (agent_a, conv_2) completely intact in the same shared database files."""
    mem_a1, llm_a1 = _make_memory(tmp_path, agent_id="agent_a", conversation_id="conv_1")
    mem_b1, llm_b1 = _make_memory(tmp_path, agent_id="agent_b", conversation_id="conv_1")
    mem_a2, llm_a2 = _make_memory(tmp_path, agent_id="agent_a", conversation_id="conv_2")
    try:
        for mem, llm, tag in (
            (mem_a1, llm_a1, "SECRET_A1"),
            (mem_b1, llm_b1, "SECRET_B1"),
            (mem_a2, llm_a2, "SECRET_A2"),
        ):
            llm.push(
                "",
                [
                    MemoryStateUpdate(
                        entity_name="shared_key",
                        fact_content=f"Value is {tag}.",
                        memory_type=MemoryType.CORE_ANCHOR,
                    )
                ],
            )
            await mem.remember([{"role": "user", "content": f"Value is {tag}"}])

        res = await mem_a1.erase_entity("shared_key", purge_storage=True)
        assert res.hot_deleted == 1
        assert res.cold_deleted == 1
        assert res.agent_id == "agent_a"
        assert res.conversation_id == "conv_1"

        assert mem_a1._hot.get_all() == []
        assert mem_a1._cold.count_total() == 0

        # Other tenants keep Hot RAM, Cold ROM, and turn_text intact.
        assert len(mem_b1._hot.get_all()) == 1
        assert "SECRET_B1" in (await mem_b1.recall("SECRET_B1")).context
        assert mem_b1._cold.count_total() == 1
        assert mem_b1._cold.all_turn_text() == {1: "Value is SECRET_B1"}

        assert len(mem_a2._hot.get_all()) == 1
        assert "SECRET_A2" in (await mem_a2.recall("SECRET_A2")).context
        assert mem_a2._cold.count_total() == 1

        # Conversation wipe on agent_a/conv_1 also leaves others untouched.
        await mem_a1.erase_conversation(purge_storage=True)
        assert len(mem_b1._hot.get_all()) == 1
        assert len(mem_a2._hot.get_all()) == 1
    finally:
        mem_a1.close()
        mem_b1.close()
        mem_a2.close()


@pytest.mark.asyncio
async def test_erase_preserves_monotonic_turn_clock_across_reopen(
    tmp_path: Path,
) -> None:
    mem, _ = _make_memory(tmp_path)
    try:
        await mem.ingest_updates([
            MemoryStateUpdate(
                entity_name="fact_one",
                fact_content="First fact.",
                memory_type=MemoryType.CORE_ANCHOR,
            )
        ])
        await mem.ingest_updates([
            MemoryStateUpdate(
                entity_name="fact_two",
                fact_content="Second fact.",
                memory_type=MemoryType.CORE_ANCHOR,
            )
        ])
        await mem.ingest_updates([
            MemoryStateUpdate(
                entity_name="fact_three",
                fact_content="Third fact.",
                memory_type=MemoryType.CORE_ANCHOR,
            )
        ])
        assert mem.current_turn == 3

        # Erase the highest-turn entity; clock must NOT drop to 2 on reopen.
        await mem.erase_entity("fact_three", purge_storage=True)
        assert mem.current_turn == 3
    finally:
        mem.close()

    reopened, _ = _make_memory(tmp_path)
    try:
        assert reopened.current_turn == 3
        await reopened.ingest_updates([
            MemoryStateUpdate(
                entity_name="fact_four",
                fact_content="Fourth fact.",
                memory_type=MemoryType.CORE_ANCHOR,
            )
        ])
        assert reopened.current_turn == 4
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_erase_drops_buffered_deferred_reinforcements(tmp_path: Path) -> None:
    mem, _ = _make_memory(
        tmp_path, decay=DecayConfig(defer_reinforcement_writes=True)
    )
    try:
        await mem.ingest_updates([
            MemoryStateUpdate(
                entity_name="ephemeral_secret",
                fact_content="Secret code 1234.",
                memory_type=MemoryType.ACTIVE_CONTEXT,
            ),
            MemoryStateUpdate(
                entity_name="keep_me",
                fact_content="Permanent fact.",
                memory_type=MemoryType.CORE_ANCHOR,
            ),
        ])
        secret_id = mem._hot.get_by_entity("ephemeral_secret")[0].id

        # Mutating retrieve buffers LTP reinforcement for both records.
        await mem._router.retrieve("Secret code", mem.current_turn)
        assert secret_id in mem._router._pending_reinforcements

        await mem.erase_entity("ephemeral_secret")
        assert secret_id not in mem._router._pending_reinforcements

        # Flushing remaining reinforcements must succeed and never resurrect secret.
        mem._router.flush_reinforcements()
        assert mem._hot.get_record(secret_id) is None
    finally:
        mem.close()


@pytest.mark.asyncio
async def test_evict_invalidated_from_hot_removes_superseded_rows_but_keeps_cold_history(
    tmp_path: Path,
) -> None:
    mem, _ = _make_memory(
        tmp_path, decay=DecayConfig(evict_invalidated_from_hot=True)
    )
    try:
        await mem.ingest_updates([
            MemoryStateUpdate(
                entity_name="residence",
                fact_content="Lives in Paris.",
                memory_type=MemoryType.CORE_ANCHOR,
            )
        ])
        await mem.ingest_updates([
            MemoryStateUpdate(
                entity_name="residence",
                fact_content="Lives in Berlin.",
                memory_type=MemoryType.CORE_ANCHOR,
                overrides_entity="residence",
            )
        ])

        # Hot RAM holds only Berlin; Paris was physically deleted from Hot RAM.
        hot_facts = [r.fact_content for r in mem._hot.get_all()]
        assert hot_facts == ["Lives in Berlin."]

        # Cold ROM still holds both rows, with Paris invalidated at turn 2.
        assert mem._cold.count_total() == 2
        assert [e["fact_content"] for e in mem._cold.get_active_events()] == ["Lives in Berlin."]
        recalled = await mem.recall("where do I live")
        assert "Berlin" in recalled.context
        assert "Paris" not in recalled.context

        # Soft forget_entity also deletes from Hot RAM while preserving Cold ROM.
        assert await mem.forget_entity("residence") == 1
        assert mem._hot.get_all() == []
        assert mem._cold.count_total() == 2
        assert mem._cold.get_active_events() == []
        assert (await mem.recall("Berlin")).hits == []
    finally:
        mem.close()


@pytest.mark.asyncio
async def test_scrub_turn_text_false_keeps_source_turn(tmp_path: Path) -> None:
    mem, llm = _make_memory(tmp_path)
    try:
        llm.push(
            "",
            [
                MemoryStateUpdate(
                    entity_name="pet_name",
                    fact_content="Dog is named Comet.",
                    memory_type=MemoryType.CORE_ANCHOR,
                )
            ],
        )
        await mem.remember([{"role": "user", "content": "My dog is named Comet"}])

        res = await mem.erase_entity("pet_name", scrub_turn_text=False)
        assert res.hot_deleted == 1
        assert res.cold_deleted == 1
        assert res.turn_texts_deleted == 0
        assert mem._cold.all_turn_text() == {1: "My dog is named Comet"}
    finally:
        mem.close()


def test_sync_wrapper_erase_apis(tmp_path: Path) -> None:
    llm = QueuedLLMProvider()
    cfg = _make_config(tmp_path)
    with SyncNeuromorphicMemory.from_providers(
        llm_provider=llm, embedding_provider=DeterministicEmbedder(), config=cfg
    ) as mem:
        llm.push(
            "",
            [
                MemoryStateUpdate(
                    entity_name="alpha",
                    fact_content="Alpha secret.",
                    memory_type=MemoryType.CORE_ANCHOR,
                )
            ],
        )
        mem.remember([{"role": "user", "content": "Alpha secret"}])
        llm.push(
            "",
            [
                MemoryStateUpdate(
                    entity_name="beta",
                    fact_content="Beta secret.",
                    memory_type=MemoryType.CORE_ANCHOR,
                )
            ],
        )
        mem.remember([{"role": "user", "content": "Beta secret"}])

        r1 = mem.erase_entity("alpha")
        assert r1.hot_deleted == 1 and r1.cold_deleted == 1

        beta_id = mem._memory._hot.get_by_entity("beta")[0].id
        r2 = mem.erase_record(beta_id)
        assert r2.hot_deleted == 1 and r2.cold_deleted == 1

        # Add one more and wipe the whole conversation.
        llm.push(
            "",
            [
                MemoryStateUpdate(
                    entity_name="gamma",
                    fact_content="Gamma secret.",
                    memory_type=MemoryType.CORE_ANCHOR,
                )
            ],
        )
        mem.remember([{"role": "user", "content": "Gamma secret"}])
        r3 = mem.erase_conversation()
        assert r3.hot_deleted == 1 and mem.current_turn == 0


def test_erase_rejects_wrong_tenant_scope(tmp_path: Path) -> None:
    mem, _ = _make_memory(tmp_path, agent_id="a", conversation_id="c")
    try:
        with pytest.raises(ValueError, match="bound to agent_id='a'"):
            asyncio.run(mem.erase_entity("x", agent_id="other"))
        with pytest.raises(ValueError, match="bound to agent_id='a'"):
            asyncio.run(mem.erase_record("id-1", conversation_id="other"))
        with pytest.raises(ValueError, match="bound to agent_id='a'"):
            asyncio.run(mem.erase_conversation(agent_id="other"))
    finally:
        mem.close()

