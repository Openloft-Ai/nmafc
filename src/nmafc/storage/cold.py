from __future__ import annotations

import array
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nmafc.schemas.memory import MemoryStateUpdate
from nmafc.storage.cold_base import ColdStorageBase


class ColdStorage(ColdStorageBase):
    """Append-only SQLite event log (Cold ROM).

    Stores 100% of raw state-change events as an immutable audit trail.
    Retrieval is hybrid: FTS5 keyword search plus dense vector search over the
    same embeddings Hot RAM already holds.

    Why the archive carries vectors at all
    --------------------------------------
    Cold ROM is the only complete record -- Hot RAM prunes, Cold ROM never
    does -- but keyword matching could only find facts that reuse the question's
    words. A question asking about someone's aunt cannot keyword-match a fact
    stored as "mother's sister", so the archive held the answer and could not
    reach it. That is precisely the retrieval a dense vector handles, and it is
    what the fallback existed to provide.

    The embeddings cost nothing extra. The wrapper already computes one vector
    per fact to write into Hot RAM, and simply hands the same vector here on the
    way past, so the archive gains semantic search for zero additional
    embedding calls. Vectors are optional: rows written before this existed have
    NULL and are still reachable by keyword.
    """

    def __init__(
        self, db_path: str, agent_id: str = "default", conversation_id: str = "default"
    ) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._agent_id = agent_id
        self._conversation_id = conversation_id
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA secure_delete=ON")
        self._create_tables()
        # (ids, matrix) for this tenant's embedded rows, rebuilt lazily and
        # dropped on every append. Cold ROM is append-only and a conversation
        # holds a few hundred to a few thousand facts, so a brute-force scan
        # over an in-memory matrix is both exact and fast enough that an index
        # would add a dependency and an approximation for no measurable gain.
        self._vector_cache: tuple[list[int], Any] | None = None
        # Every turn's wording for this tenant, read whole and dropped on every
        # write. `text_for_turns` answers from the primary key and is the right
        # call when the turns wanted are known; this one exists for the caller
        # that has to score all of them to find out which it wants, and reading
        # a few hundred short rows per query is worth avoiding once a handle
        # asks for it repeatedly.
        self._turn_text_cache: dict[int, str] | None = None
        self._turn_vector_cache: dict[int, list[float]] | None = None

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memory_event_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL DEFAULT 'default',
                conversation_id TEXT NOT NULL DEFAULT 'default',
                timestamp TEXT NOT NULL,
                turn INTEGER NOT NULL,
                entity_name TEXT NOT NULL,
                fact_content TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                overrides_entity TEXT,
                is_active INTEGER DEFAULT 1,
                related_entities TEXT,
                embedding BLOB
            );

            CREATE INDEX IF NOT EXISTS idx_entity_name
                ON memory_event_log(entity_name);

            CREATE INDEX IF NOT EXISTS idx_is_active
                ON memory_event_log(is_active);

            CREATE INDEX IF NOT EXISTS idx_agent_conversation
                ON memory_event_log(agent_id, conversation_id);

            -- When each turn actually happened, in whatever wording the caller
            -- uses. One row per turn rather than per fact: the date belongs to
            -- the conversation, not to each thing said in it, and a turn
            -- routinely produces six facts that would otherwise carry six
            -- copies of one string.
            --
            -- This exists because turn numbers were reaching the model in place
            -- of dates. Facts were presented as "(Valid: turn 220 - present)",
            -- and an ordinal is not a date, so answers came back saying "it was
            -- mentioned in turn 220 but no specific date is given" -- which is
            -- a correct reading of what it was shown.
            CREATE TABLE IF NOT EXISTS turn_timestamps (
                agent_id TEXT NOT NULL DEFAULT 'default',
                conversation_id TEXT NOT NULL DEFAULT 'default',
                turn INTEGER NOT NULL,
                occurred_at TEXT NOT NULL,
                PRIMARY KEY (agent_id, conversation_id, turn)
            );

            -- What was actually said, kept verbatim, one row per turn.
            --
            -- Extraction is lossy and nothing else in this store survives it:
            -- the hot vector and the event log both hold only the summarised
            -- fact, so once a turn is processed its wording is gone. Measured
            -- over 1,540 questions, restoring the source text behind the five
            -- best-ranked facts moved strict answer reachability from 52.7% to
            -- 59.4%, and on the temporal category from 50.5% to 59.8%, because
            -- the dataset's own phrasing ("two weekends before 17 July 2023")
            -- lives in the utterance while the fact carries a date the
            -- extractor resolved for itself.
            --
            -- Deliberately outside memory_fts and carrying no embedding. Facts
            -- are what decays and what gets ranked; this is evidence, reachable
            -- only through a fact that already won a slot, by its turn number.
            -- Indexing it would put raw turns into the candidate pool where
            -- they would compete with facts for the retrieval budget, which is
            -- the one way storing it could cost anything.
            CREATE TABLE IF NOT EXISTS turn_text (
                agent_id TEXT NOT NULL DEFAULT 'default',
                conversation_id TEXT NOT NULL DEFAULT 'default',
                turn INTEGER NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (agent_id, conversation_id, turn)
            );

            -- An optional index over the turns above, and only over the turns:
            -- these vectors are never searched to answer a query, only to order
            -- turns competing for a hydration slot a fact has already won. The
            -- objection the comment above raises against indexing turn text is
            -- that it would put raw turns into the retrieval budget, and this
            -- does not, for the same reason `all_turn_text` does not.
            --
            -- Separate from the turn text rather than a column on it because it
            -- is written by a separate pass and a store is perfectly usable
            -- without it. Empty means rank turns by words, which is the
            -- behaviour every store had before this existed.
            CREATE TABLE IF NOT EXISTS turn_vectors (
                agent_id TEXT NOT NULL DEFAULT 'default',
                conversation_id TEXT NOT NULL DEFAULT 'default',
                turn INTEGER NOT NULL,
                vector TEXT NOT NULL,
                PRIMARY KEY (agent_id, conversation_id, turn)
            );

            CREATE TABLE IF NOT EXISTS turn_clock (
                agent_id TEXT NOT NULL DEFAULT 'default',
                conversation_id TEXT NOT NULL DEFAULT 'default',
                max_turn INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (agent_id, conversation_id)
            );

            -- Turns said but not extracted yet (see integration/extraction_gate).
            CREATE TABLE IF NOT EXISTS pending_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL DEFAULT 'default',
                conversation_id TEXT NOT NULL DEFAULT 'default',
                text TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
                USING fts5(entity_name, fact_content, content=memory_event_log, content_rowid=id);

            CREATE TRIGGER IF NOT EXISTS memory_fts_insert AFTER INSERT ON memory_event_log
            BEGIN
                INSERT INTO memory_fts(rowid, entity_name, fact_content)
                VALUES (new.id, new.entity_name, new.fact_content);
            END;

            CREATE TRIGGER IF NOT EXISTS memory_fts_delete AFTER DELETE ON memory_event_log
            BEGIN
                INSERT INTO memory_fts(memory_fts, rowid, entity_name, fact_content)
                VALUES ('delete', old.id, old.entity_name, old.fact_content);
            END;
        """)
        # Databases written before related_entities and embedding existed are
        # still valid archives, and the archive is the one store that must never
        # be rebuilt from scratch. Add the columns in place; the old rows keep
        # NULL and stay keyword-reachable.
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(memory_event_log)")}
        for column, decl in (
            ("related_entities", "TEXT"),
            ("embedding", "BLOB"),
            ("valid_at", "INTEGER"),
            ("invalid_at", "INTEGER"),
        ):
            if column not in existing:
                self._conn.execute(
                    f"ALTER TABLE memory_event_log ADD COLUMN {column} {decl}"
                )
        self._conn.commit()

    def append_event(
        self,
        update: MemoryStateUpdate,
        turn: int,
        embedding: list[float] | None = None,
        valid_at: int | None = None,
    ) -> int:
        """Append one immutable event, optionally with its dense vector.

        `embedding` is the same vector the caller is about to write into Hot RAM.
        Passing it here is what makes semantic_search possible; omitting it
        leaves the row keyword-only, which is what every pre-existing archive
        and every caller that has no embedder will get.
        """
        cursor = self._conn.execute(
            """INSERT INTO memory_event_log
               (agent_id, conversation_id, timestamp, turn, entity_name, fact_content,
                memory_type, overrides_entity, related_entities, embedding, valid_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                self._agent_id,
                self._conversation_id,
                datetime.now(timezone.utc).isoformat(),
                turn,
                update.entity_name,
                update.fact_content,
                update.memory_type.value,
                update.overrides_entity,
                json.dumps(list(update.related_entities)),
                self._pack(embedding),
                valid_at,
            ),
        )
        self._bump_turn_clock(turn)
        self._conn.commit()
        self._vector_cache = None
        return cursor.lastrowid  # type: ignore[return-value]

    def _bump_turn_clock(self, turn: int) -> None:
        if turn <= 0:
            return
        self._conn.execute(
            """INSERT INTO turn_clock (agent_id, conversation_id, max_turn)
               VALUES (?, ?, ?)
               ON CONFLICT(agent_id, conversation_id)
               DO UPDATE SET max_turn = MAX(turn_clock.max_turn, excluded.max_turn)""",
            (self._agent_id, self._conversation_id, int(turn)),
        )

    def record_max_turn(self, turn: int) -> None:
        if turn <= 0:
            return
        self._bump_turn_clock(turn)
        self._conn.commit()

    def add_pending_turn(self, text: str) -> int | None:
        cursor = self._conn.execute(
            "INSERT INTO pending_turns (agent_id, conversation_id, text) VALUES (?, ?, ?)",
            (self._agent_id, self._conversation_id, text),
        )
        self._conn.commit()
        return cursor.lastrowid

    def pending_turns(self) -> list[tuple[int, str]]:
        rows = self._conn.execute(
            "SELECT id, text FROM pending_turns "
            "WHERE agent_id = ? AND conversation_id = ? ORDER BY id",
            (self._agent_id, self._conversation_id),
        ).fetchall()
        return [(row["id"], row["text"]) for row in rows]

    def delete_pending_turns(self, ids: list[int]) -> None:
        self._conn.executemany(
            "DELETE FROM pending_turns WHERE id = ? AND agent_id = ? AND conversation_id = ?",
            [(i, self._agent_id, self._conversation_id) for i in ids],
        )
        self._conn.commit()

    def record_turn_timestamp(self, turn: int, occurred_at: str) -> None:
        """Note when a turn happened, so its facts can be dated at answer time.

        Last write wins. Re-ingesting a turn or backfilling a finished store
        should correct the date rather than fail on the primary key.
        """
        self._conn.execute(
            """INSERT INTO turn_timestamps (agent_id, conversation_id, turn, occurred_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(agent_id, conversation_id, turn)
               DO UPDATE SET occurred_at = excluded.occurred_at""",
            (self._agent_id, self._conversation_id, turn, occurred_at),
        )
        self._conn.commit()

    def turn_timestamps(self) -> dict[int, str]:
        """Every dated turn for this tenant, as turn -> date."""
        rows = self._conn.execute(
            "SELECT turn, occurred_at FROM turn_timestamps "
            "WHERE agent_id = ? AND conversation_id = ?",
            (self._agent_id, self._conversation_id),
        ).fetchall()
        return {row["turn"]: row["occurred_at"] for row in rows}

    def record_turn_text(self, turn: int, text: str) -> None:
        """Keep a turn's wording, so facts extracted from it stay recoverable.

        Last write wins, matching `record_turn_timestamp`: re-ingesting a turn
        or backfilling a finished store should correct the text rather than
        fail on the primary key.
        """
        self._conn.execute(
            """INSERT INTO turn_text (agent_id, conversation_id, turn, text)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(agent_id, conversation_id, turn)
               DO UPDATE SET text = excluded.text""",
            (self._agent_id, self._conversation_id, turn, text),
        )
        self._conn.commit()
        self._turn_text_cache = None
        # A vector describes the wording it was built from, so rewriting a turn
        # invalidates its vector as surely as its text. Dropping the whole cache
        # is heavier than it needs to be and is the only version that cannot
        # leave a vector pointing at wording that no longer exists.
        self._turn_vector_cache = None

    def store_turn_vector(self, turn: int, vector: list[float]) -> None:
        """Index one turn for hydration ranking. Written by a separate pass.

        Not called during ingestion. Embedding every turn is a cost a store
        should be able to decline, and a store without this is not degraded --
        it ranks turns for hydration by words, which is what every store did
        before the table existed.
        """
        self._conn.execute(
            """INSERT INTO turn_vectors (agent_id, conversation_id, turn, vector)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(agent_id, conversation_id, turn)
               DO UPDATE SET vector = excluded.vector""",
            (self._agent_id, self._conversation_id, turn, json.dumps(vector)),
        )
        self._conn.commit()
        self._turn_vector_cache = None

    def all_turn_text(self) -> dict[int, str]:
        """Every turn this tenant has, as turn -> text.

        The schema comment above says turn text is "reachable only through a
        fact that already won a slot", and that was the whole design: turns are
        evidence, facts are what competes. This method does not change that. It
        exists so a caller can rank turns *for hydration*, a budget that is
        fixed at `hydrate_top_k` and separate from the retrieval budget, so a
        turn read here still never takes a slot from a fact.

        What it does change is the reachability of a turn whose facts all ranked
        below the cut. Under `text_for_turns` such a turn cannot be hydrated
        however well it answers the question, because nothing nominates it.

        Cached and dropped on write. A conversation is a few hundred turns of a
        few hundred characters, so this is a small read; it is cached because
        the caller runs it per query and the answer only changes on ingestion.
        """
        if self._turn_text_cache is None:
            rows = self._conn.execute(
                "SELECT turn, text FROM turn_text "
                "WHERE agent_id = ? AND conversation_id = ?",
                (self._agent_id, self._conversation_id),
            ).fetchall()
            self._turn_text_cache = {row["turn"]: row["text"] for row in rows}
        return self._turn_text_cache

    def all_turn_vectors(self) -> dict[int, list[float]]:
        """Every turn this tenant has embedded, as turn -> vector.

        Empty for a store built before the index existed or never indexed, and
        the caller treats empty as "rank turns by words alone", so this is
        additive to every store already on disk.

        The index is why it is worth having. Ranking turns for hydration by BM25
        finds a turn that repeats the question's rare word and misses a turn that
        answers it in different words entirely. Measured on the 106 open-domain
        losses whose answer is in a turn: asked how John feels while surfing, the
        turn saying "super exciting and free-feeling" is 834th by word overlap
        and 5th by meaning. Inside the eight turns the scan actually takes, words
        find the answering turn half the time and meaning finds it 65% of the
        time.

        Cached like the text, and dropped on the same write, because both are
        answers that only change on ingestion.
        """
        if self._turn_vector_cache is None:
            try:
                rows = self._conn.execute(
                    "SELECT turn, vector FROM turn_vectors "
                    "WHERE agent_id = ? AND conversation_id = ?",
                    (self._agent_id, self._conversation_id),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            self._turn_vector_cache = {
                row["turn"]: json.loads(row["vector"]) for row in rows}
        return self._turn_vector_cache

    def text_for_turns(self, turns: list[int]) -> dict[int, str]:
        """The wording of specific turns, as turn -> text.

        Takes the turns wanted rather than returning the lot. A conversation
        holds hundreds of turns and a prompt hydrates a handful, so reading the
        whole table per query would be the expensive way to answer a question
        the primary key already answers.
        """
        wanted = sorted({t for t in turns if t})
        if not wanted:
            return {}
        placeholders = ",".join("?" for _ in wanted)
        rows = self._conn.execute(
            f"""SELECT turn, text FROM turn_text
                WHERE agent_id = ? AND conversation_id = ?
                  AND turn IN ({placeholders})""",
            (self._agent_id, self._conversation_id, *wanted),
        ).fetchall()
        return {row["turn"]: row["text"] for row in rows}

    @staticmethod
    def _pack(embedding: list[float] | None) -> bytes | None:
        """Float32 little-endian bytes. Half the size of float64 and lossless
        against what the providers return, which is float32 to begin with."""
        if not embedding:
            return None
        return array.array("f", embedding).tobytes()

    def mark_inactive(self, event_id: int) -> None:
        self._conn.execute(
            "UPDATE memory_event_log SET is_active = 0 "
            "WHERE id = ? AND agent_id = ? AND conversation_id = ?",
            (event_id, self._agent_id, self._conversation_id),
        )
        self._conn.commit()
        # The vector matrix only holds active rows, so retiring one invalidates
        # it. Without this a superseded fact keeps being returned by semantic
        # search after it has been withdrawn.
        self._vector_cache = None

    def invalidate_facts(self, facts: list[tuple[str, str, int]]) -> int:
        """Record in the archive that a fact has been superseded.

        Hot RAM already drops invalidated records from search, but the router
        queries the archive on every retrieval, so without this the superseded
        fact is pulled straight back into the prompt and the invalidation is
        invisible to the answer. Measured over 101 belief-update questions: with
        Hot-only invalidation the stale value still reached the prompt 64 times
        out of 101, one MORE than with no invalidation at all.

        Matched on (entity_name, fact_content) because the archive autoincrements
        its own primary key and does not carry the Hot record's UUID. Rows
        already carrying an `invalid_at` are left alone, so the earliest
        supersession stands.

        Distinct from `mark_inactive`, and deliberately so. A pruned fact is
        weak but still true and stays reachable; a superseded fact is wrong.
        """
        if not facts:
            return 0
        changed = 0
        max_inv = 0
        for entity_name, fact_content, turn in facts:
            cursor = self._conn.execute(
                """UPDATE memory_event_log SET invalid_at = ?
                   WHERE agent_id = ? AND conversation_id = ?
                     AND entity_name = ? AND fact_content = ?
                     AND invalid_at IS NULL""",
                (turn, self._agent_id, self._conversation_id,
                 entity_name, fact_content),
            )
            changed += cursor.rowcount
            if turn > max_inv:
                max_inv = turn
        if changed > 0 and max_inv > 0:
            self._bump_turn_clock(max_inv)
        self._conn.commit()
        # Same reasoning as mark_inactive: the matrix is built from the rows
        # that survive the filter, so it is stale the moment one is withdrawn.
        self._vector_cache = None
        return changed

    def _vacuum(self) -> None:
        """Compact FTS5 and reclaim/zero deleted SQLite pages and WAL frames."""
        self._conn.execute("INSERT INTO memory_fts(memory_fts) VALUES('optimize')")
        self._conn.commit()
        self._conn.execute("VACUUM")
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _scrub_turn_rows(self, turns: set[int]) -> int:
        if not turns:
            return 0
        ordered = sorted(t for t in turns if t > 0)
        if not ordered:
            return 0
        placeholders = ",".join("?" for _ in ordered)
        params = (self._agent_id, self._conversation_id, *ordered)
        cur = self._conn.execute(
            f"""DELETE FROM turn_text
                WHERE agent_id = ? AND conversation_id = ?
                  AND turn IN ({placeholders})""",
            params,
        )
        deleted = cur.rowcount
        self._conn.execute(
            f"""DELETE FROM turn_vectors
                WHERE agent_id = ? AND conversation_id = ?
                  AND turn IN ({placeholders})""",
            params,
        )
        return deleted

    def _scrub_entity_references(self, entity_name: str) -> int:
        """Remove references to an erased entity from surviving archive rows."""
        target = entity_name.lower()
        updated = self._conn.execute(
            """UPDATE memory_event_log SET overrides_entity = NULL
               WHERE agent_id = ? AND conversation_id = ?
                 AND LOWER(overrides_entity) = ?""",
            (self._agent_id, self._conversation_id, target),
        ).rowcount
        rows = self._conn.execute(
            """SELECT id, related_entities FROM memory_event_log
               WHERE agent_id = ? AND conversation_id = ?
                 AND related_entities IS NOT NULL""",
            (self._agent_id, self._conversation_id),
        ).fetchall()
        for row in rows:
            raw = row["related_entities"]
            try:
                links = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(links, list):
                continue
            cleaned = [x for x in links if str(x).lower() != target]
            if len(cleaned) != len(links):
                self._conn.execute(
                    "UPDATE memory_event_log SET related_entities = ? WHERE id = ?",
                    (json.dumps(cleaned), row["id"]),
                )
                updated += 1
        return updated

    def erase_entity(
        self,
        entity_name: str,
        *,
        scrub_turn_text: bool = True,
        vacuum: bool = True,
    ) -> tuple[int, int]:
        """Physically delete every archive row for an entity (plus FTS5 & turn text)."""
        target = entity_name.lower()
        rows = self._conn.execute(
            """SELECT turn, invalid_at FROM memory_event_log
               WHERE agent_id = ? AND conversation_id = ?
                 AND LOWER(entity_name) = ?""",
            (self._agent_id, self._conversation_id, target),
        ).fetchall()
        turns: set[int] = set()
        high_turn = 0
        for row in rows:
            t = int(row["turn"] or 0)
            inv = int(row["invalid_at"] or 0)
            if t > 0:
                turns.add(t)
            high_turn = max(high_turn, t, inv)
        if high_turn > 0:
            self._bump_turn_clock(high_turn)

        cur = self._conn.execute(
            """DELETE FROM memory_event_log
               WHERE agent_id = ? AND conversation_id = ?
                 AND LOWER(entity_name) = ?""",
            (self._agent_id, self._conversation_id, target),
        )
        events_deleted = cur.rowcount
        refs_scrubbed = self._scrub_entity_references(entity_name)
        turn_texts_deleted = self._scrub_turn_rows(turns) if scrub_turn_text else 0

        self._conn.commit()
        self._vector_cache = None
        self._turn_text_cache = None
        self._turn_vector_cache = None
        if vacuum and (events_deleted > 0 or turn_texts_deleted > 0 or refs_scrubbed > 0):
            self._vacuum()
        return events_deleted, turn_texts_deleted

    def erase_facts(
        self,
        facts: list[tuple[str, str]],
        *,
        turns: list[int] | None = None,
        scrub_turn_text: bool = True,
        vacuum: bool = True,
    ) -> tuple[int, int]:
        """Physically delete matching (entity_name, fact_content) archive rows."""
        affected_turns: set[int] = {t for t in (turns or []) if t and t > 0}
        affected_entities: set[str] = set()
        events_deleted = 0
        high_turn = max(affected_turns, default=0)

        for entity_name, fact_content in facts:
            affected_entities.add(entity_name)
            rows = self._conn.execute(
                """SELECT turn, invalid_at FROM memory_event_log
                   WHERE agent_id = ? AND conversation_id = ?
                     AND entity_name = ? AND fact_content = ?""",
                (self._agent_id, self._conversation_id, entity_name, fact_content),
            ).fetchall()
            for row in rows:
                t = int(row["turn"] or 0)
                inv = int(row["invalid_at"] or 0)
                if t > 0:
                    affected_turns.add(t)
                high_turn = max(high_turn, t, inv)
            cur = self._conn.execute(
                """DELETE FROM memory_event_log
                   WHERE agent_id = ? AND conversation_id = ?
                     AND entity_name = ? AND fact_content = ?""",
                (self._agent_id, self._conversation_id, entity_name, fact_content),
            )
            events_deleted += cur.rowcount

        refs_scrubbed = 0
        for entity_name in affected_entities:
            rem = self._conn.execute(
                """SELECT 1 FROM memory_event_log
                   WHERE agent_id = ? AND conversation_id = ?
                     AND LOWER(entity_name) = ? LIMIT 1""",
                (self._agent_id, self._conversation_id, entity_name.lower()),
            ).fetchone()
            if rem is None:
                refs_scrubbed += self._scrub_entity_references(entity_name)

        if high_turn > 0:
            self._bump_turn_clock(high_turn)
        turn_texts_deleted = (
            self._scrub_turn_rows(affected_turns) if scrub_turn_text else 0
        )

        self._conn.commit()
        self._vector_cache = None
        self._turn_text_cache = None
        self._turn_vector_cache = None
        if vacuum and (events_deleted > 0 or turn_texts_deleted > 0 or refs_scrubbed > 0):
            self._vacuum()
        return events_deleted, turn_texts_deleted

    def erase_conversation(self, *, vacuum: bool = True) -> tuple[int, int]:
        """Physically wipe all archive rows, turn text, timestamps, and clock for this scope."""
        scope = (self._agent_id, self._conversation_id)
        events_deleted = self._conn.execute(
            "DELETE FROM memory_event_log WHERE agent_id = ? AND conversation_id = ?",
            scope,
        ).rowcount
        turn_texts_deleted = self._conn.execute(
            "DELETE FROM turn_text WHERE agent_id = ? AND conversation_id = ?",
            scope,
        ).rowcount
        self._conn.execute(
            "DELETE FROM turn_vectors WHERE agent_id = ? AND conversation_id = ?",
            scope,
        )
        self._conn.execute(
            "DELETE FROM turn_timestamps WHERE agent_id = ? AND conversation_id = ?",
            scope,
        )
        self._conn.execute(
            "DELETE FROM turn_clock WHERE agent_id = ? AND conversation_id = ?",
            scope,
        )
        self._conn.execute(
            "DELETE FROM pending_turns WHERE agent_id = ? AND conversation_id = ?",
            scope,
        )
        self._conn.commit()
        self._vector_cache = None
        self._turn_text_cache = None
        self._turn_vector_cache = None
        if vacuum:
            self._vacuum()
        return events_deleted, turn_texts_deleted

    def get_active_events(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """SELECT * FROM memory_event_log
               WHERE agent_id = ? AND conversation_id = ? AND is_active = 1
                 AND invalid_at IS NULL
               ORDER BY turn ASC, id ASC""",
            (self._agent_id, self._conversation_id),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_events_for_entity(self, entity_name: str) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """SELECT * FROM memory_event_log
               WHERE agent_id = ? AND conversation_id = ? AND entity_name = ? AND is_active = 1
                 AND invalid_at IS NULL
               ORDER BY turn ASC""",
            (self._agent_id, self._conversation_id, entity_name),
        )
        return [dict(row) for row in cursor.fetchall()]

    def keyword_search(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        sanitized = self._sanitize_fts_query(query)
        if not sanitized:
            return []
        cursor = self._conn.execute(
            """SELECT mel.* FROM memory_fts
               JOIN memory_event_log mel ON memory_fts.rowid = mel.id
               WHERE memory_fts MATCH ? AND mel.agent_id = ? AND mel.conversation_id = ?
                 AND mel.is_active = 1 AND mel.invalid_at IS NULL
               ORDER BY rank
               LIMIT ?""",
            (sanitized, self._agent_id, self._conversation_id, limit),
        )
        return [dict(row) for row in cursor.fetchall()]

    def semantic_search(
        self, query_embedding: list[float], limit: int = 20
    ) -> list[dict[str, Any]]:
        """Rank archived events by cosine similarity to the query vector.

        Returns rows in descending similarity with a `score` key added, so a
        caller can threshold on relevance rather than taking a fixed top-N of
        possibly unrelated facts. Rows stored without an embedding are invisible
        here and remain reachable only by keyword_search; the router runs both
        and merges, so nothing is lost either way.
        """
        if not query_embedding:
            return []

        ids, matrix = self._load_vectors()
        if not ids:
            return []

        import numpy as np

        q = np.asarray(query_embedding, dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm == 0.0:
            return []
        # Row norms are folded in at load time, so this is one matrix-vector
        # product per query rather than a per-row normalisation.
        scores = matrix @ (q / norm)

        top = np.argsort(-scores)[: max(0, limit)]
        chosen = [(ids[int(i)], float(scores[int(i)])) for i in top]
        if not chosen:
            return []

        placeholders = ",".join("?" for _ in chosen)
        cursor = self._conn.execute(
            f"""SELECT * FROM memory_event_log
                WHERE id IN ({placeholders}) AND agent_id = ? AND conversation_id = ?
                  AND is_active = 1 AND invalid_at IS NULL""",
            [i for i, _ in chosen] + [self._agent_id, self._conversation_id],
        )
        by_id = {row["id"]: dict(row) for row in cursor.fetchall()}

        results = []
        for event_id, score in chosen:
            row = by_id.get(event_id)
            if row is not None:
                row["score"] = score
                results.append(row)
        return results

    def _load_vectors(self) -> tuple[list[int], Any]:
        """Build (ids, L2-normalised matrix) for this tenant's embedded rows."""
        if self._vector_cache is not None:
            return self._vector_cache

        import numpy as np

        cursor = self._conn.execute(
            """SELECT id, embedding FROM memory_event_log
               WHERE agent_id = ? AND conversation_id = ?
                 AND is_active = 1 AND invalid_at IS NULL AND embedding IS NOT NULL
               ORDER BY id ASC""",
            (self._agent_id, self._conversation_id),
        )
        ids: list[int] = []
        vectors: list[Any] = []
        width = None
        for row in cursor.fetchall():
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            # A dimension change mid-archive means the embedding model was
            # swapped. Those vectors are not comparable, so keep the first
            # width seen and let the odd ones out fall back to keyword search
            # rather than silently scoring nonsense.
            if width is None:
                width = vec.shape[0]
            elif vec.shape[0] != width:
                continue
            ids.append(int(row["id"]))
            vectors.append(vec)

        if not ids:
            self._vector_cache = ([], None)
            return self._vector_cache

        matrix = np.vstack(vectors)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self._vector_cache = (ids, matrix / norms)
        return self._vector_cache

    def get_events_for_entities(
        self, entity_names: list[str], limit: int = 50
    ) -> list[dict[str, Any]]:
        """Fetch archived events for a set of entity names, case-insensitively.

        This is what lets spreading activation continue into Cold ROM. Hot RAM
        traversal stops at whatever it still holds, so a link pointing at a
        pruned fact used to be a dead end; the archive still has that fact.
        """
        names = [n.lower() for n in entity_names if n]
        if not names:
            return []
        placeholders = ",".join("?" for _ in names)
        cursor = self._conn.execute(
            f"""SELECT * FROM memory_event_log
                WHERE agent_id = ? AND conversation_id = ? AND is_active = 1
                  AND LOWER(entity_name) IN ({placeholders})
                  AND invalid_at IS NULL
                ORDER BY turn ASC, id ASC
                LIMIT ?""",
            [self._agent_id, self._conversation_id] + names + [limit],
        )
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def _sanitize_fts_query(query: str) -> str:
        """Sanitize a raw user query into valid FTS5 syntax.

        Splits into words, removes non-alphanumeric tokens,
        and joins with OR for broad matching.
        """
        import re
        words = re.findall(r"[a-zA-Z0-9]+", query)
        if not words:
            return ""
        return " OR ".join(f'"{w}"' for w in words)

    def count_active(self) -> int:
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM memory_event_log "
            "WHERE agent_id = ? AND conversation_id = ? AND is_active = 1",
            (self._agent_id, self._conversation_id),
        )
        row = cursor.fetchone()
        return int(row[0]) if row else 0

    def count_total(self) -> int:
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM memory_event_log WHERE agent_id = ? AND conversation_id = ?",
            (self._agent_id, self._conversation_id),
        )
        row = cursor.fetchone()
        return int(row[0]) if row else 0

    def max_turn(self) -> int:
        # Take the high-water mark across every table that records a turn:
        # turn_text (written on process_turn when hydration is on),
        # turn_timestamps, and memory_event_log's creation turn AND invalid_at
        # (written by overrides and forget_* without inserting a new row).
        # Returning early from turn_text alone would drop later ingest_updates
        # or forget turns.
        best = 0
        for table, col in (
            ("turn_text", "MAX(turn)"),
            ("turn_timestamps", "MAX(turn)"),
            ("turn_clock", "max_turn"),
        ):
            try:
                row = self._conn.execute(
                    f"SELECT {col} FROM {table} "
                    "WHERE agent_id = ? AND conversation_id = ?",
                    (self._agent_id, self._conversation_id),
                ).fetchone()
                if row and row[0] is not None:
                    best = max(best, int(row[0]))
            except sqlite3.OperationalError:
                pass
        row = self._conn.execute(
            "SELECT MAX(turn), MAX(invalid_at) FROM memory_event_log "
            "WHERE agent_id = ? AND conversation_id = ?",
            (self._agent_id, self._conversation_id),
        ).fetchone()
        if row:
            if row[0] is not None:
                best = max(best, int(row[0]))
            if row[1] is not None:
                best = max(best, int(row[1]))
        return best

    def close(self) -> None:
        self._conn.close()
