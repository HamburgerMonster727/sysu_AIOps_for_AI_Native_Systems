"""SQLite persistence layer for versioned docs, index snapshots, 4-stage RAG logs, and remediation archive."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RagOpsDB:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_version TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    clause_group TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    effective_from TEXT NOT NULL,
                    effective_to TEXT NOT NULL,
                    is_changed_in_v2 INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (doc_version, chunk_id)
                );

                CREATE TABLE IF NOT EXISTS index_snapshots (
                    index_version TEXT PRIMARY KEY,
                    doc_version TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    num_chunks INTEGER NOT NULL,
                    vector_path TEXT NOT NULL,
                    meta_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    parent_version TEXT,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS prompt_versions (
                    prompt_version TEXT PRIMARY KEY,
                    system_prompt TEXT NOT NULL,
                    user_template TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS request_logs (
                    request_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    query_date TEXT NOT NULL,
                    index_version TEXT NOT NULL,
                    doc_version TEXT NOT NULL,
                    candidates_json TEXT NOT NULL,
                    context_chunk_ids_json TEXT NOT NULL,
                    final_context_text TEXT NOT NULL,
                    dropped_chunks_json TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    reasoning_effort TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    raw_messages_json TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    reasoning_text TEXT,
                    cited_chunk_ids_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    output_replaced_flag INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_request_logs_index_version
                    ON request_logs(index_version);
                CREATE INDEX IF NOT EXISTS idx_request_logs_doc_version
                    ON request_logs(doc_version);
                CREATE INDEX IF NOT EXISTS idx_request_logs_question_id
                    ON request_logs(question_id);
                CREATE INDEX IF NOT EXISTS idx_request_logs_run_id
                    ON request_logs(run_id);

                CREATE TABLE IF NOT EXISTS document_archive (
                    archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    affected_doc_version TEXT NOT NULL,
                    affected_index_version TEXT NOT NULL,
                    affected_question_ids_json TEXT NOT NULL,
                    affected_request_ids_json TEXT NOT NULL,
                    diagnosed_root_cause TEXT NOT NULL,
                    remediation_action TEXT NOT NULL,
                    before_version_state_json TEXT NOT NULL,
                    after_version_state_json TEXT NOT NULL,
                    rollback_target_json TEXT NOT NULL,
                    verification_summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_documents(self, doc_version: str, chunks: List[Dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO documents (
                    doc_version, chunk_id, clause_group, title, text,
                    effective_from, effective_to, is_changed_in_v2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc_version,
                        c["chunk_id"],
                        c["clause_group"],
                        c["title"],
                        c["text"],
                        c["effective_from"],
                        c["effective_to"],
                        int(bool(c.get("is_changed_in_v2", False))),
                    )
                    for c in chunks
                ],
            )

    def get_documents(self, doc_version: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE doc_version = ? ORDER BY chunk_id ASC",
                (doc_version,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_document_chunk(self, doc_version: str, chunk_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_version = ? AND chunk_id = ?",
                (doc_version, chunk_id),
            ).fetchone()
        return dict(row) if row else None

    def register_index_snapshot(
        self,
        index_version: str,
        doc_version: str,
        embedding_model: str,
        num_chunks: int,
        vector_path: str,
        meta_path: str,
        is_active: bool = False,
        parent_version: Optional[str] = None,
        notes: str = "",
    ) -> None:
        with self._connect() as conn:
            if is_active:
                conn.execute("UPDATE index_snapshots SET is_active = 0")
            conn.execute(
                """
                INSERT OR REPLACE INTO index_snapshots (
                    index_version, doc_version, embedding_model, num_chunks,
                    vector_path, meta_path, created_at, is_active, parent_version, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    index_version,
                    doc_version,
                    embedding_model,
                    num_chunks,
                    vector_path,
                    meta_path,
                    utc_now(),
                    int(is_active),
                    parent_version,
                    notes,
                ),
            )

    def set_active_index(self, index_version: str) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT index_version FROM index_snapshots WHERE index_version = ?",
                (index_version,),
            ).fetchone()
            if not row:
                raise ValueError(f"Unknown index_version: {index_version}")
            conn.execute("UPDATE index_snapshots SET is_active = 0")
            conn.execute(
                "UPDATE index_snapshots SET is_active = 1 WHERE index_version = ?",
                (index_version,),
            )

    def get_index_snapshot(self, index_version: Optional[str] = None) -> Dict[str, Any]:
        with self._connect() as conn:
            if index_version is None:
                row = conn.execute(
                    "SELECT * FROM index_snapshots WHERE is_active = 1 LIMIT 1"
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM index_snapshots WHERE index_version = ?",
                    (index_version,),
                ).fetchone()
        if not row:
            raise ValueError(f"Index snapshot not found: {index_version}")
        return dict(row)

    def list_index_snapshots(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM index_snapshots ORDER BY created_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def register_prompt_version(
        self,
        prompt_version: str,
        system_prompt: str,
        user_template: str,
        is_active: bool = False,
        notes: str = "",
    ) -> None:
        with self._connect() as conn:
            if is_active:
                conn.execute("UPDATE prompt_versions SET is_active = 0")
            conn.execute(
                """
                INSERT OR REPLACE INTO prompt_versions (
                    prompt_version, system_prompt, user_template, created_at, is_active, notes
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    prompt_version,
                    system_prompt,
                    user_template,
                    utc_now(),
                    int(is_active),
                    notes,
                ),
            )

    def set_active_prompt(self, prompt_version: str) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT prompt_version FROM prompt_versions WHERE prompt_version = ?",
                (prompt_version,),
            ).fetchone()
            if not row:
                raise ValueError(f"Unknown prompt_version: {prompt_version}")
            conn.execute("UPDATE prompt_versions SET is_active = 0")
            conn.execute(
                "UPDATE prompt_versions SET is_active = 1 WHERE prompt_version = ?",
                (prompt_version,),
            )

    def get_prompt_version(self, prompt_version: Optional[str] = None) -> Dict[str, Any]:
        with self._connect() as conn:
            if prompt_version is None:
                row = conn.execute(
                    "SELECT * FROM prompt_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM prompt_versions WHERE prompt_version = ?",
                    (prompt_version,),
                ).fetchone()
        if not row:
            raise ValueError(f"Prompt version not found: {prompt_version}")
        return dict(row)

    def log_request(self, record: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO request_logs (
                    request_id, run_id, question_id, query_text, query_date,
                    index_version, doc_version,
                    candidates_json, context_chunk_ids_json, final_context_text, dropped_chunks_json,
                    model_name, reasoning_effort, prompt_version, raw_messages_json,
                    answer_text, reasoning_text, cited_chunk_ids_json,
                    latency_ms, prompt_tokens, completion_tokens, total_tokens,
                    output_replaced_flag, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["request_id"],
                    record["run_id"],
                    record["question_id"],
                    record["query_text"],
                    record["query_date"],
                    record["index_version"],
                    record["doc_version"],
                    json.dumps(record["candidates"], ensure_ascii=False),
                    json.dumps(record["context_chunk_ids"], ensure_ascii=False),
                    record["final_context_text"],
                    json.dumps(record.get("dropped_chunks", []), ensure_ascii=False),
                    record["model_name"],
                    record["reasoning_effort"],
                    record["prompt_version"],
                    json.dumps(record["raw_messages"], ensure_ascii=False),
                    record["answer_text"],
                    record.get("reasoning_text", ""),
                    json.dumps(record["cited_chunk_ids"], ensure_ascii=False),
                    float(record["latency_ms"]),
                    int(record["prompt_tokens"]),
                    int(record["completion_tokens"]),
                    int(record["total_tokens"]),
                    int(bool(record.get("output_replaced_flag", False))),
                    record.get("created_at", utc_now()),
                ),
            )

    def _hydrate_request(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["candidates"] = json.loads(d.pop("candidates_json"))
        d["context_chunk_ids"] = json.loads(d.pop("context_chunk_ids_json"))
        d["dropped_chunks"] = json.loads(d.pop("dropped_chunks_json"))
        d["raw_messages"] = json.loads(d.pop("raw_messages_json"))
        d["cited_chunk_ids"] = json.loads(d.pop("cited_chunk_ids_json"))
        d["output_replaced_flag"] = bool(d["output_replaced_flag"])
        return d

    def get_request(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM request_logs WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        return self._hydrate_request(row) if row else None

    def get_requests_by_run(self, run_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM request_logs WHERE run_id = ? ORDER BY created_at ASC, request_id ASC",
                (run_id,),
            ).fetchall()
        return [self._hydrate_request(r) for r in rows]

    def find_requests_affected_by_doc_or_index(
        self,
        doc_version: Optional[str] = None,
        index_version: Optional[str] = None,
        chunk_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Reverse lookup: find all requests impacted by a faulty document/index version or chunk."""
        clauses: List[str] = []
        params: List[Any] = []
        if doc_version:
            clauses.append("doc_version = ?")
            params.append(doc_version)
        if index_version:
            clauses.append("index_version = ?")
            params.append(index_version)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM request_logs {where_sql} ORDER BY created_at ASC",
                params,
            ).fetchall()
        results = [self._hydrate_request(r) for r in rows]
        if chunk_id:
            filtered = []
            for r in results:
                cand_ids = {c["chunk_id"] for c in r["candidates"]}
                ctx_ids = set(r["context_chunk_ids"])
                cited_ids = set(r["cited_chunk_ids"])
                if chunk_id in cand_ids or chunk_id in ctx_ids or chunk_id in cited_ids:
                    filtered.append(r)
            return filtered
        return results

    def add_archive_entry(self, entry: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO document_archive (
                    event_id, affected_doc_version, affected_index_version,
                    affected_question_ids_json, affected_request_ids_json,
                    diagnosed_root_cause, remediation_action,
                    before_version_state_json, after_version_state_json,
                    rollback_target_json, verification_summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry["event_id"],
                    entry["affected_doc_version"],
                    entry["affected_index_version"],
                    json.dumps(entry["affected_question_ids"], ensure_ascii=False),
                    json.dumps(entry["affected_request_ids"], ensure_ascii=False),
                    entry["diagnosed_root_cause"],
                    entry["remediation_action"],
                    json.dumps(entry["before_version_state"], ensure_ascii=False),
                    json.dumps(entry["after_version_state"], ensure_ascii=False),
                    json.dumps(entry["rollback_target"], ensure_ascii=False),
                    json.dumps(entry["verification_summary"], ensure_ascii=False),
                    entry.get("created_at", utc_now()),
                ),
            )
            return int(cur.lastrowid)

    def list_archive_entries(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM document_archive ORDER BY archive_id ASC"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for key in [
                "affected_question_ids",
                "affected_request_ids",
                "before_version_state",
                "after_version_state",
                "rollback_target",
                "verification_summary",
            ]:
                d[key] = json.loads(d.pop(f"{key}_json"))
            out.append(d)
        return out
