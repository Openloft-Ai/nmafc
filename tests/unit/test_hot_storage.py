import math
import tempfile
from pathlib import Path

import pytest

from nmafc.schemas.memory import MemoryRecord, MemoryType
from nmafc.storage.config import StorageConfig
from nmafc.storage.hot import HotStorage

EMBED_DIM = 8


@pytest.fixture
def hot() -> HotStorage:
    tmp = tempfile.mkdtemp()
    config = StorageConfig(
        hot_uri=str(Path(tmp) / "test_lance"),
        embedding_dim=EMBED_DIM,
    )
    return HotStorage(config)


def make_embedding(seed: float = 0.1) -> list[float]:
    return [seed + i * 0.01 for i in range(EMBED_DIM)]


def make_record(entity: str = "test_entity", **kwargs) -> MemoryRecord:
    defaults = {
        "entity_name": entity,
        "fact_content": f"Fact about {entity}",
        "memory_type": MemoryType.ACTIVE_CONTEXT,
        "weight": 1.0,
        "consolidation_index": 0,
        "created_at_turn": 1,
        "last_reinforced_turn": 1,
    }
    defaults.update(kwargs)
    return MemoryRecord(**defaults)


class TestUpsertAndCount:
    def test_upsert_adds_record(self, hot: HotStorage):
        record = make_record()
        hot.upsert(record, make_embedding())
        assert hot.count() == 1

    def test_upsert_same_id_replaces(self, hot: HotStorage):
        record = make_record()
        hot.upsert(record, make_embedding(0.1))
        hot.upsert(record, make_embedding(0.5))
        assert hot.count() == 1

    def test_multiple_records(self, hot: HotStorage):
        for i in range(5):
            r = make_record(entity=f"entity_{i}")
            hot.upsert(r, make_embedding(seed=i * 0.1))
        assert hot.count() == 5


class TestSearch:
    def test_search_returns_results(self, hot: HotStorage):
        record = make_record()
        emb = make_embedding(0.1)
        hot.upsert(record, emb)
        results = hot.search(emb, top_k=5)
        assert len(results) == 1
        assert results[0].record.entity_name == "test_entity"
        assert results[0].score > 0.9

    def test_search_respects_top_k(self, hot: HotStorage):
        for i in range(10):
            r = make_record(entity=f"entity_{i}")
            hot.upsert(r, make_embedding(seed=i * 0.05))
        results = hot.search(make_embedding(0.1), top_k=3)
        assert len(results) == 3

    def test_search_empty_table(self, hot: HotStorage):
        results = hot.search(make_embedding(), top_k=5)
        assert results == []


class TestSearchScoreIsCosineSimilarity:
    """`score` is consumed as a similarity in [0, 1] and compared to DecayConfig.theta.

    LanceDB defaults to L2, under which `1 - distance` is not a similarity at
    all. These pin the metric by asserting the exact analytic cosine value: a
    query at 45 degrees to a stored vector scores 0.707 under cosine but 0.0
    under the L2 default, so a silent regression to L2 fails loudly here rather
    than by making every retrieval threshold unreachable in production.
    """

    def unit(self, *values: float) -> list[float]:
        return list(values) + [0.0] * (EMBED_DIM - len(values))

    def test_identical_vector_scores_one(self, hot: HotStorage):
        emb = self.unit(1.0)
        hot.upsert(make_record(), emb)
        results = hot.search(emb, top_k=1)
        assert results[0].score == pytest.approx(1.0, abs=1e-4)

    def test_orthogonal_vector_scores_zero(self, hot: HotStorage):
        hot.upsert(make_record(), self.unit(1.0))
        results = hot.search(self.unit(0.0, 1.0), top_k=1)
        assert results[0].score == pytest.approx(0.0, abs=1e-4)

    def test_partial_overlap_matches_analytic_cosine(self, hot: HotStorage):
        hot.upsert(make_record(), self.unit(1.0))
        results = hot.search(self.unit(1.0, 1.0), top_k=1)
        assert results[0].score == pytest.approx(0.70710678, abs=1e-4)

    def test_magnitude_does_not_change_the_score(self, hot: HotStorage):
        """Cosine ignores length; L2 does not. Embedders do not always normalise."""
        hot.upsert(make_record(), self.unit(1.0))
        short = hot.search(self.unit(1.0, 1.0), top_k=1)[0].score
        long = hot.search(self.unit(9.0, 9.0), top_k=1)[0].score
        assert short == pytest.approx(long, abs=1e-4)


class TestGetByEntity:
    def test_finds_matching_entity(self, hot: HotStorage):
        hot.upsert(make_record(entity="medication"), make_embedding(0.1))
        hot.upsert(make_record(entity="hobby"), make_embedding(0.2))
        results = hot.get_by_entity("medication")
        assert len(results) == 1
        assert results[0].entity_name == "medication"

    def test_returns_empty_for_missing(self, hot: HotStorage):
        hot.upsert(make_record(entity="exists"), make_embedding())
        results = hot.get_by_entity("missing")
        assert results == []


class TestDelete:
    def test_delete_removes_record(self, hot: HotStorage):
        record = make_record()
        hot.upsert(record, make_embedding())
        assert hot.count() == 1
        hot.delete(record.id)
        assert hot.count() == 0

    def test_delete_nonexistent_is_safe(self, hot: HotStorage):
        hot.delete("nonexistent-id")


class TestUpdateWeight:
    def test_updates_weight(self, hot: HotStorage):
        record = make_record(weight=1.0)
        hot.upsert(record, make_embedding())
        hot.update_weight(record.id, 0.5)
        updated = hot.get_record(record.id)
        assert updated is not None
        assert abs(updated.weight - 0.5) < 0.01


class TestApplyWeightUpdates:
    def test_applies_weights(self, hot: HotStorage):
        records = [make_record(entity=f"e{i}") for i in range(3)]
        for i, rec in enumerate(records):
            hot.upsert(rec, make_embedding(0.1 + i * 0.05))

        hot.apply_weight_updates([(rec.id, 0.5) for rec in records])

        for rec in records:
            got = hot.get_record(rec.id)
            assert got is not None
            assert abs(got.weight - 0.5) < 1e-6

    def test_decay_turn_advances_the_clock(self, hot: HotStorage):
        record = make_record(last_reinforced_turn=1)
        hot.upsert(record, make_embedding())

        hot.apply_weight_updates([(record.id, 0.9)], decay_turn=7)

        got = hot.get_record(record.id)
        assert got is not None
        assert got.last_reinforced_turn == 7

    def test_clock_is_left_alone_without_decay_turn(self, hot: HotStorage):
        """Suppression and other non-decay writes must not reset the decay clock."""
        record = make_record(last_reinforced_turn=1)
        hot.upsert(record, make_embedding())

        hot.apply_weight_updates([(record.id, 0.4)])

        got = hot.get_record(record.id)
        assert got is not None
        assert got.last_reinforced_turn == 1

    def test_repeated_passes_match_the_closed_form(self, hot: HotStorage):
        """Decay over n turns must equal w0 * e^{-lambda*n}, not compound.

        The stored weight is read back as w0 on the next pass. Without the clock
        advancing, turn n applies the whole elapsed span to a weight that has
        already absorbed n-1 turns of it, giving e^{-lambda*n(n+1)/2}: an
        ActiveContext record hits the 0.1 prune threshold at turn 10 rather than
        turn 46. This pins the arithmetic end to end through storage, which is
        where the double-count lived; decay_record() alone always looked right.
        """
        from nmafc.engine.decay import decay_all
        from nmafc.schemas.memory import DecayConfig

        config = DecayConfig()
        turns = 12
        record = make_record(
            memory_type=MemoryType.ACTIVE_CONTEXT,
            weight=1.0,
            consolidation_index=0,
            created_at_turn=0,
            last_reinforced_turn=0,
        )
        hot.upsert(record, make_embedding())

        for turn in range(1, turns + 1):
            updates = decay_all(hot.get_all_mutable(), turn, config)
            hot.apply_weight_updates(updates, decay_turn=turn)

        got = hot.get_record(record.id)
        assert got is not None
        expected = math.exp(-config.lambda_active_context * turns)
        assert got.weight == pytest.approx(expected, rel=1e-6)

    def test_core_anchors_keep_their_clock(self, hot: HotStorage):
        """decay_all skips anchors, so the pass must never stamp one."""
        from nmafc.engine.decay import decay_all
        from nmafc.schemas.memory import DecayConfig

        anchor = make_record(
            entity="identity",
            memory_type=MemoryType.CORE_ANCHOR,
            last_reinforced_turn=1,
        )
        hot.upsert(anchor, make_embedding())

        hot.apply_weight_updates(
            decay_all(hot.get_all_mutable(), 9, DecayConfig()), decay_turn=9
        )

        got = hot.get_record(anchor.id)
        assert got is not None
        assert got.weight == 1.0
        assert got.last_reinforced_turn == 1


class TestUpdateReinforcement:
    def test_updates_k_and_turn(self, hot: HotStorage):
        record = make_record(consolidation_index=2, last_reinforced_turn=5)
        hot.upsert(record, make_embedding())
        hot.update_reinforcement(record.id, new_k=3, turn=10)
        updated = hot.get_record(record.id)
        assert updated is not None
        assert updated.consolidation_index == 3
        assert updated.last_reinforced_turn == 10
        assert updated.weight == 1.0


class TestApplyReinforcements:
    def test_batch_matches_sequential_loop(self, hot: HotStorage):
        """The batched path must be indistinguishable from the per-record loop.

        Retrieval reinforces every record Spreading Activation surfaces, so this
        runs on the hot path for every question; a divergence here would silently
        corrupt weights rather than fail loudly.
        """
        records = [
            make_record(entity=f"e{i}", consolidation_index=i, last_reinforced_turn=1)
            for i in range(5)
        ]
        for i, rec in enumerate(records):
            hot.upsert(rec, make_embedding(0.1 + i * 0.05))

        updates = [(rec.id, i + 10) for i, rec in enumerate(records)]
        hot.apply_reinforcements(updates, turn=42)

        for rec, (_, new_k) in zip(records, updates):
            got = hot.get_record(rec.id)
            assert got is not None
            assert got.consolidation_index == new_k
            assert got.last_reinforced_turn == 42
            assert got.weight == 1.0

    def test_leaves_untouched_records_alone(self, hot: HotStorage):
        target = make_record(entity="target", consolidation_index=0)
        other = make_record(entity="other", consolidation_index=7, weight=0.4)
        hot.upsert(target, make_embedding(0.1))
        hot.upsert(other, make_embedding(0.9))

        hot.apply_reinforcements([(target.id, 3)], turn=20)

        untouched = hot.get_record(other.id)
        assert untouched is not None
        assert untouched.consolidation_index == 7
        assert abs(untouched.weight - 0.4) < 0.01
        assert untouched.last_reinforced_turn == 1

    def test_empty_updates_is_a_noop(self, hot: HotStorage):
        record = make_record(consolidation_index=2)
        hot.upsert(record, make_embedding())
        hot.apply_reinforcements([], turn=99)
        got = hot.get_record(record.id)
        assert got is not None
        assert got.consolidation_index == 2
        assert got.last_reinforced_turn == 1


class TestGetAllMutable:
    def test_excludes_core_anchors(self, hot: HotStorage):
        hot.upsert(
            make_record(entity="anchor", memory_type=MemoryType.CORE_ANCHOR),
            make_embedding(0.1),
        )
        hot.upsert(
            make_record(entity="active", memory_type=MemoryType.ACTIVE_CONTEXT),
            make_embedding(0.2),
        )
        hot.upsert(
            make_record(entity="ephemeral", memory_type=MemoryType.EPHEMERAL_STATE),
            make_embedding(0.3),
        )
        mutable = hot.get_all_mutable()
        types = {r.memory_type for r in mutable}
        assert MemoryType.CORE_ANCHOR not in types
        assert len(mutable) == 2


class TestClear:
    def test_clear_removes_all(self, hot: HotStorage):
        for i in range(3):
            hot.upsert(make_record(entity=f"e{i}"), make_embedding(i * 0.1))
        assert hot.count() == 3
        hot.clear()
        assert hot.count() == 0


class TestTenantIsolation:
    """agent_id / conversation_id scoping, including id-based accessors.

    These ids come from client headers in the web tier, so a tenant must never
    be able to read, mutate, or clear another tenant's records even when it
    knows the other tenant's record id or uses hostile ids.
    """

    def _tenant(self, tmp_path, agent: str, conv: str) -> HotStorage:
        config = StorageConfig(
            hot_uri=str(Path(tmp_path) / "test_lance"),
            embedding_dim=EMBED_DIM,
            agent_id=agent,
            conversation_id=conv,
        )
        return HotStorage(config)

    def test_same_lance_file_isolates_tenants(self, tmp_path):
        a = self._tenant(tmp_path, "agent_a", "conv_a")
        b = self._tenant(tmp_path, "agent_b", "conv_b")
        b_rec = make_record()
        b.upsert(b_rec, make_embedding())
        assert a.count() == 0
        assert b.count() == 1

    def test_get_record_is_tenant_scoped(self, tmp_path):
        a = self._tenant(tmp_path, "agent_a", "conv_a")
        b = self._tenant(tmp_path, "agent_b", "conv_b")
        b_rec = make_record()
        b.upsert(b_rec, make_embedding())
        assert a.get_record(b_rec.id) is None
        assert b.get_record(b_rec.id) is not None

    def test_delete_and_reinforce_are_tenant_scoped(self, tmp_path):
        a = self._tenant(tmp_path, "agent_a", "conv_a")
        b = self._tenant(tmp_path, "agent_b", "conv_b")
        b_rec = make_record()
        b.upsert(b_rec, make_embedding())
        # a deleting by b's id must not touch b's record
        a.delete(b_rec.id)
        assert b.get_record(b_rec.id) is not None
        # a reinforcing b's id must not touch b's record
        a.apply_reinforcements([(b_rec.id, 5)], turn=10)
        got = b.get_record(b_rec.id)
        assert got is not None
        assert got.consolidation_index == 0

    def test_hostile_agent_id_is_escaped(self, tmp_path):
        a = self._tenant(tmp_path, "agent_a", "conv_a")
        hostile = self._tenant(
            tmp_path, "x' OR '1'='1", "conv_b"
        )
        b_rec = make_record()
        a.upsert(b_rec, make_embedding())
        # If the hostile id were not SQL-escaped, this scan would return a's
        # record; scoped + escaped it must return nothing.
        assert hostile.get_all() == []
        assert hostile.count() == 0


def test_agreement_round_trips_through_storage(hot: HotStorage):
    # Regression: the write gate wrote agreement to MemoryRecord, but Hot RAM
    # had no column for it, so every read returned None and the provenance
    # the merge produced was silently lost.
    record = make_record(agreement="2/3")
    hot.upsert(record, make_embedding())
    got = hot.get_record(record.id)
    assert got is not None
    assert got.agreement == "2/3"


class TestStaleHandleRetry:
    """S3 and local LanceDB stale-handle recovery after another tenant compacts/purges."""

    @pytest.mark.parametrize(
        "error_msg",
        [
            (
                "lance error: LanceError(IO): Object at location "
                "nmafc/memory_vectors.lance/data/abc.lance not found: "
                "404 Not Found: <Code>NoSuchKey</Code>"
            ),
            "LanceError(IO): Not found: /tmp/foo.lance",
            "No such file or directory",
        ],
    )
    def test_retry_read_reopens_on_s3_and_local_missing_fragment(
        self, error_msg: str
    ) -> None:
        from types import SimpleNamespace
        from typing import Any

        from nmafc.storage.hot import TABLE_NAME

        reopened: list[str] = []
        fresh_table = SimpleNamespace(name="fresh")

        class _FakeDB:
            def open_table(self, name: str) -> Any:
                reopened.append(name)
                return fresh_table

        hot_inst: Any = HotStorage.__new__(HotStorage)
        hot_inst._db = _FakeDB()
        hot_inst._table = SimpleNamespace(name="stale")

        attempts = 0

        def op(t: Any) -> str:
            nonlocal attempts
            attempts += 1
            if t.name == "stale":
                raise RuntimeError(error_msg)
            return "ok"

        assert hot_inst._retry_read(op) == "ok"
        assert attempts == 2
        assert reopened == [TABLE_NAME]
        assert hot_inst._table is fresh_table

    def test_shared_table_survives_other_tenant_purge_versions(self, tmp_path) -> None:
        cfg_a = StorageConfig(
            hot_uri=str(Path(tmp_path) / "shared_lance"),
            embedding_dim=EMBED_DIM,
            agent_id="tenant_a",
            conversation_id="conv",
        )
        cfg_b = StorageConfig(
            hot_uri=str(Path(tmp_path) / "shared_lance"),
            embedding_dim=EMBED_DIM,
            agent_id="tenant_b",
            conversation_id="conv",
        )
        hot_a = HotStorage(cfg_a)
        hot_b = HotStorage(cfg_b)

        rec_a = make_record(entity="alpha", fact="Alpha stays intact")
        hot_a.upsert(rec_a, make_embedding(0.2))
        assert hot_a.count() == 1

        # Tenant B writes multiple fragments and runs physical hard erasure.
        rec_b1 = make_record(entity="beta", fact="Beta one")
        rec_b2 = make_record(entity="beta", fact="Beta two")
        hot_b.upsert(rec_b1, make_embedding(0.5))
        hot_b.upsert(rec_b2, make_embedding(0.6))
        hot_b.erase_entity("beta", purge_versions=True)

        # Tenant A's cached handle must continue reading, counting, and mutating cleanly.
        assert hot_a.count() == 1
        assert len(hot_a.search(make_embedding(0.2), top_k=5)) == 1
        hot_a.apply_reinforcements([(rec_a.id, 2)], turn=5)
        hot_a.apply_weight_updates([(rec_a.id, 0.85)], decay_turn=6)
        updated = hot_a.get_record(rec_a.id)
        assert updated is not None
        assert updated.consolidation_index == 2
        assert updated.weight == pytest.approx(0.85)
