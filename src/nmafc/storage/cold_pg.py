from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from nmafc.exceptions import MissingExtraError
from nmafc.schemas.memory import MemoryStateUpdate
from nmafc.storage.cold_base import ColdStorageBase


class PostgresColdStorage(ColdStorageBase):
    """Append-only PostgreSQL event log (Cold ROM) for remote/scaled deployments.

    Drop-in replacement for ColdStorage (SQLite) when you need:
    - Multi-instance access (serverless, horizontal scaling)
    - Remote persistence (managed Postgres: Supabase, Neon, RDS, etc.)
    - Full-text search via PostgreSQL tsvector

    Usage:
        cold = PostgresColdStorage("postgresql://user:pass@host:5432/nmafc")
    """

    def __init__(
        self, dsn: str, agent_id: str = "default", conversation_id: str = "default"
    ) -> None:
        try:
            import psycopg2
        except ImportError as e:
            raise MissingExtraError(
                "psycopg2 is required for PostgreSQL cold storage: "
                "pip install 'nmafc[postgres]'"
            ) from e

        self._agent_id = agent_id
        self._conversation_id = conversation_id
        self._conn = psycopg2.connect(dsn)
        self._conn.autocommit = False
        self._create_tables()

    def _create_tables(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS memory_event_log (
                    id SERIAL PRIMARY KEY,
                    agent_id TEXT NOT NULL DEFAULT 'default',
                    conversation_id TEXT NOT NULL DEFAULT 'default',
                    timestamp TIMESTAMPTZ NOT NULL,
                    turn INTEGER NOT NULL,
                    entity_name TEXT NOT NULL,
                    fact_content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    overrides_entity TEXT,
                    is_active BOOLEAN DEFAULT TRUE,
                    valid_at INTEGER,
                    invalid_at INTEGER,
                    search_vector TSVECTOR GENERATED ALWAYS AS (
                        to_tsvector('english', entity_name || ' ' || fact_content)
                    ) STORED
                );

                CREATE INDEX IF NOT EXISTS idx_mel_entity_name
                    ON memory_event_log(entity_name);

                CREATE INDEX IF NOT EXISTS idx_mel_is_active
                    ON memory_event_log(is_active);

                CREATE INDEX IF NOT EXISTS idx_mel_agent_conversation
                    ON memory_event_log(agent_id, conversation_id);

                CREATE INDEX IF NOT EXISTS idx_mel_search_vector
                    ON memory_event_log USING GIN(search_vector);

                CREATE TABLE IF NOT EXISTS turn_clock (
                    agent_id TEXT NOT NULL DEFAULT 'default',
                    conversation_id TEXT NOT NULL DEFAULT 'default',
                    max_turn INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (agent_id, conversation_id)
                );

                CREATE TABLE IF NOT EXISTS pending_turns (
                    id SERIAL PRIMARY KEY,
                    agent_id TEXT NOT NULL DEFAULT 'default',
                    conversation_id TEXT NOT NULL DEFAULT 'default',
                    text TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_pending_turns_scope
                    ON pending_turns(agent_id, conversation_id);
            """)
        self._conn.commit()

    def _bump_turn_clock_cur(self, cur: Any, turn: int) -> None:
        if turn <= 0:
            return
        cur.execute(
            """INSERT INTO turn_clock (agent_id, conversation_id, max_turn)
               VALUES (%s, %s, %s)
               ON CONFLICT (agent_id, conversation_id)
               DO UPDATE SET max_turn = GREATEST(turn_clock.max_turn, EXCLUDED.max_turn)""",
            (self._agent_id, self._conversation_id, int(turn)),
        )

    def record_max_turn(self, turn: int) -> None:
        if turn <= 0:
            return
        with self._conn.cursor() as cur:
            self._bump_turn_clock_cur(cur, turn)
        self._conn.commit()

    def add_pending_turn(self, text: str) -> int | None:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO pending_turns (agent_id, conversation_id, text) "
                "VALUES (%s, %s, %s) RETURNING id",
                (self._agent_id, self._conversation_id, text),
            )
            row = cur.fetchone()
        self._conn.commit()
        return int(row[0]) if row else None

    def pending_turns(self) -> list[tuple[int, str]]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT id, text FROM pending_turns "
                "WHERE agent_id = %s AND conversation_id = %s ORDER BY id",
                (self._agent_id, self._conversation_id),
            )
            rows = cur.fetchall()
        self._conn.commit()
        return [(int(row[0]), str(row[1])) for row in rows]

    def delete_pending_turns(self, ids: list[int]) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM pending_turns "
                "WHERE id = ANY(%s) AND agent_id = %s AND conversation_id = %s",
                (ids, self._agent_id, self._conversation_id),
            )
        self._conn.commit()

    def append_event(
        self,
        update: MemoryStateUpdate,
        turn: int,
        embedding: list[float] | None = None,
        valid_at: int | None = None,
    ) -> int:
        """Append one immutable event.

        `embedding` is accepted for interface parity with the SQLite backend and
        currently discarded: dense retrieval over the archive needs a vector
        column, and adding one here means requiring the pgvector extension,
        which is a deployment decision rather than a code change. Until then
        this backend inherits ColdStorageBase.semantic_search, which returns
        nothing, so the router falls back to keyword search alone -- the
        behaviour every backend had before dense fallback existed.

        `valid_at` records the turn at which the update takes effect and is
        persisted; an update can be scheduled forwards but that alone does not
        suppress the superseded fact until override handling runs, mirroring
        the SQLite backend.
        """
        if not isinstance(update, MemoryStateUpdate):
            raise TypeError("update must be a MemoryStateUpdate instance")
        with self._conn.cursor() as cur:
            cur.execute(
                """INSERT INTO memory_event_log
                   (agent_id, conversation_id, timestamp, turn, entity_name,
                    fact_content, memory_type, overrides_entity, valid_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                   RETURNING id""",
                (
                    self._agent_id,
                    self._conversation_id,
                    datetime.now(timezone.utc),
                    turn,
                    update.entity_name,
                    update.fact_content,
                    update.memory_type.value,
                    update.overrides_entity,
                    valid_at,
                ),
            )
            row = cur.fetchone()
            if row is None:
                raise RuntimeError("INSERT RETURNING did not return a row")
            event_id: int = row[0]
            self._bump_turn_clock_cur(cur, turn)
        self._conn.commit()
        return event_id

    def mark_inactive(self, event_id: int) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "UPDATE memory_event_log SET is_active = FALSE "
                "WHERE id = %s AND agent_id = %s AND conversation_id = %s",
                (event_id, self._agent_id, self._conversation_id),
            )
        self._conn.commit()

    def invalidate_facts(self, facts: list[tuple[str, str, int]]) -> int:
        """Set invalid_at on active events matching the superseded facts.

        Mirrors ColdStorage.invalidate_facts: only rows with no invalid_at yet
        are updated, so the earliest supersession wins.
        """
        count = 0
        max_inv = 0
        with self._conn.cursor() as cur:
            for entity_name, fact_content, turn in facts:
                cur.execute(
                    """UPDATE memory_event_log SET invalid_at = %s
                       WHERE agent_id = %s AND conversation_id = %s
                         AND entity_name = %s AND fact_content = %s
                         AND is_active = TRUE AND invalid_at IS NULL""",
                    (turn, self._agent_id, self._conversation_id, entity_name, fact_content),
                )
                count += cur.rowcount
                if turn > max_inv:
                    max_inv = turn
            if count > 0 and max_inv > 0:
                self._bump_turn_clock_cur(cur, max_inv)
        self._conn.commit()
        return count

    def erase_entity(
        self,
        entity_name: str,
        *,
        scrub_turn_text: bool = True,
        vacuum: bool = True,
    ) -> tuple[int, int]:
        target = entity_name.lower()
        with self._conn.cursor() as cur:
            cur.execute(
                """SELECT COALESCE(MAX(turn), 0), COALESCE(MAX(invalid_at), 0)
                   FROM memory_event_log
                   WHERE agent_id = %s AND conversation_id = %s
                     AND LOWER(entity_name) = %s""",
                (self._agent_id, self._conversation_id, target),
            )
            row = cur.fetchone()
            high_turn = max(int(row[0]), int(row[1])) if row else 0
            if high_turn > 0:
                self._bump_turn_clock_cur(cur, high_turn)
            cur.execute(
                """DELETE FROM memory_event_log
                   WHERE agent_id = %s AND conversation_id = %s
                     AND LOWER(entity_name) = %s""",
                (self._agent_id, self._conversation_id, target),
            )
            deleted = cur.rowcount
            cur.execute(
                """UPDATE memory_event_log SET overrides_entity = NULL
                   WHERE agent_id = %s AND conversation_id = %s
                     AND LOWER(overrides_entity) = %s""",
                (self._agent_id, self._conversation_id, target),
            )
        self._conn.commit()
        return deleted, 0

    def erase_facts(
        self,
        facts: list[tuple[str, str]],
        *,
        turns: list[int] | None = None,
        scrub_turn_text: bool = True,
        vacuum: bool = True,
    ) -> tuple[int, int]:
        deleted = 0
        high_turn = max((t for t in (turns or []) if t and t > 0), default=0)
        affected_entities: set[str] = set()
        with self._conn.cursor() as cur:
            for entity_name, fact_content in facts:
                affected_entities.add(entity_name)
                cur.execute(
                    """SELECT COALESCE(MAX(turn), 0), COALESCE(MAX(invalid_at), 0)
                       FROM memory_event_log
                       WHERE agent_id = %s AND conversation_id = %s
                         AND entity_name = %s AND fact_content = %s""",
                    (self._agent_id, self._conversation_id, entity_name, fact_content),
                )
                row = cur.fetchone()
                if row:
                    high_turn = max(high_turn, int(row[0]), int(row[1]))
                cur.execute(
                    """DELETE FROM memory_event_log
                       WHERE agent_id = %s AND conversation_id = %s
                         AND entity_name = %s AND fact_content = %s""",
                    (self._agent_id, self._conversation_id, entity_name, fact_content),
                )
                deleted += cur.rowcount
            for entity_name in affected_entities:
                cur.execute(
                    """SELECT 1 FROM memory_event_log
                       WHERE agent_id = %s AND conversation_id = %s
                         AND LOWER(entity_name) = %s LIMIT 1""",
                    (self._agent_id, self._conversation_id, entity_name.lower()),
                )
                if cur.fetchone() is None:
                    cur.execute(
                        """UPDATE memory_event_log SET overrides_entity = NULL
                           WHERE agent_id = %s AND conversation_id = %s
                             AND LOWER(overrides_entity) = %s""",
                        (self._agent_id, self._conversation_id, entity_name.lower()),
                    )
            if high_turn > 0:
                self._bump_turn_clock_cur(cur, high_turn)
        self._conn.commit()
        return deleted, 0

    def erase_conversation(self, *, vacuum: bool = True) -> tuple[int, int]:
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM memory_event_log "
                "WHERE agent_id = %s AND conversation_id = %s",
                (self._agent_id, self._conversation_id),
            )
            deleted = cur.rowcount
            cur.execute(
                "DELETE FROM turn_clock WHERE agent_id = %s AND conversation_id = %s",
                (self._agent_id, self._conversation_id),
            )
            cur.execute(
                "DELETE FROM pending_turns WHERE agent_id = %s AND conversation_id = %s",
                (self._agent_id, self._conversation_id),
            )
        self._conn.commit()
        return deleted, 0

    def get_active_events(self) -> list[dict[str, Any]]:
        with self._conn.cursor() as cur:
            cur.execute(
                """SELECT id, timestamp, turn, entity_name, fact_content,
                          memory_type, overrides_entity, is_active, valid_at, invalid_at
                   FROM memory_event_log
                   WHERE agent_id = %s AND conversation_id = %s AND is_active = TRUE
                     AND invalid_at IS NULL
                   ORDER BY turn ASC, id ASC""",
                (self._agent_id, self._conversation_id),
            )
            if cur.description is None:
                return []
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]

    def get_events_for_entity(self, entity_name: str) -> list[dict[str, Any]]:
        with self._conn.cursor() as cur:
            cur.execute(
                """SELECT id, timestamp, turn, entity_name, fact_content,
                          memory_type, overrides_entity, is_active, valid_at, invalid_at
                   FROM memory_event_log
                   WHERE agent_id = %s AND conversation_id = %s
                     AND entity_name = %s AND is_active = TRUE
                     AND invalid_at IS NULL
                   ORDER BY turn ASC""",
                (self._agent_id, self._conversation_id, entity_name),
            )
            if cur.description is None:
                return []
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]

    def keyword_search(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        sanitized = self._sanitize_query(query)
        if not sanitized:
            return []
        with self._conn.cursor() as cur:
            cur.execute(
                """SELECT id, timestamp, turn, entity_name, fact_content,
                          memory_type, overrides_entity, is_active, valid_at, invalid_at
                   FROM memory_event_log
                   WHERE agent_id = %s AND conversation_id = %s
                     AND search_vector @@ plainto_tsquery('english', %s)
                     AND is_active = TRUE AND invalid_at IS NULL
                   ORDER BY ts_rank(search_vector, plainto_tsquery('english', %s)) DESC
                   LIMIT %s""",
                (self._agent_id, self._conversation_id, sanitized, sanitized, limit),
            )
            if cur.description is None:
                return []
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]

    @staticmethod
    def _sanitize_query(query: str) -> str:
        import re
        words = re.findall(r"[a-zA-Z0-9]+", query)
        return " ".join(words) if words else ""

    def count_active(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM memory_event_log "
                "WHERE agent_id = %s AND conversation_id = %s AND is_active = TRUE",
                (self._agent_id, self._conversation_id),
            )
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def count_total(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM memory_event_log "
                "WHERE agent_id = %s AND conversation_id = %s",
                (self._agent_id, self._conversation_id),
            )
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def max_turn(self) -> int:
        best = 0
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(MAX(turn), 0), COALESCE(MAX(invalid_at), 0) "
                "FROM memory_event_log "
                "WHERE agent_id = %s AND conversation_id = %s",
                (self._agent_id, self._conversation_id),
            )
            row = cur.fetchone()
            if row:
                best = max(best, int(row[0]), int(row[1]))
            cur.execute(
                "SELECT COALESCE(max_turn, 0) FROM turn_clock "
                "WHERE agent_id = %s AND conversation_id = %s",
                (self._agent_id, self._conversation_id),
            )
            clock_row = cur.fetchone()
            if clock_row:
                best = max(best, int(clock_row[0]))
        return best

    def close(self) -> None:
        self._conn.close()
