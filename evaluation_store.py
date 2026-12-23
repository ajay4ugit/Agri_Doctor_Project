import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


DATABASE_PATH = Path(__file__).resolve().parent / ".agri_doctor" / "evaluation_metrics.sqlite3"


class EvaluationStoreError(RuntimeError):
    """Raised when local evaluation metrics cannot be persisted or read."""


def initialize_store(database_path: str | Path = DATABASE_PATH) -> None:
    path = Path(database_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=5)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('running', 'success', 'failed')),
                    failure_stage TEXT,
                    pathologist_attempted INTEGER NOT NULL DEFAULT 0,
                    pathologist_success INTEGER NOT NULL DEFAULT 0,
                    pathologist_latency_ms REAL,
                    pathologist_input_tokens INTEGER,
                    pathologist_output_tokens INTEGER,
                    extension_attempted INTEGER NOT NULL DEFAULT 0,
                    extension_success INTEGER NOT NULL DEFAULT 0,
                    extension_latency_ms REAL,
                    extension_input_tokens INTEGER,
                    extension_output_tokens INTEGER,
                    handoff_passed INTEGER NOT NULL DEFAULT 0,
                    guardrail_interventions INTEGER NOT NULL DEFAULT 0,
                    total_latency_ms REAL,
                    predicted_diagnosis TEXT,
                    reference_diagnosis TEXT,
                    advisory_helpful INTEGER,
                    advisory_grounded INTEGER
                )
                """
            )
    except (OSError, sqlite3.Error):
        raise EvaluationStoreError(
            "The local evaluation metrics store could not be initialized."
        ) from None


def start_run(run_id: str, started_at: str, database_path: str | Path = DATABASE_PATH) -> None:
    initialize_store(database_path)
    try:
        with closing(sqlite3.connect(database_path, timeout=5)) as connection, connection:
            connection.execute(
                "INSERT INTO evaluation_runs (run_id, started_at, status) "
                "VALUES (?, ?, 'running')",
                (run_id, started_at),
            )
            connection.execute(
                """
                DELETE FROM evaluation_runs
                WHERE run_id NOT IN (
                    SELECT run_id FROM evaluation_runs
                    ORDER BY started_at DESC LIMIT 1000
                )
                """
            )
    except sqlite3.Error:
        raise EvaluationStoreError(
            "The assessment could not be recorded in the local metrics store."
        ) from None


def finish_run(
    run_id: str,
    *,
    status: str,
    failure_stage: str | None,
    pathologist_attempted: bool,
    pathologist_success: bool,
    pathologist_latency_ms: float | None,
    pathologist_input_tokens: int | None,
    pathologist_output_tokens: int | None,
    extension_attempted: bool,
    extension_success: bool,
    extension_latency_ms: float | None,
    extension_input_tokens: int | None,
    extension_output_tokens: int | None,
    handoff_passed: bool,
    guardrail_interventions: int,
    total_latency_ms: float,
    predicted_diagnosis: str | None,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    if status not in {"success", "failed"}:
        raise ValueError("A finished evaluation run must be successful or failed.")
    initialize_store(database_path)
    try:
        with closing(sqlite3.connect(database_path, timeout=5)) as connection, connection:
            cursor = connection.execute(
                """
                UPDATE evaluation_runs
                SET status = ?,
                    failure_stage = ?,
                    pathologist_attempted = ?,
                    pathologist_success = ?,
                    pathologist_latency_ms = ?,
                    pathologist_input_tokens = ?,
                    pathologist_output_tokens = ?,
                    extension_attempted = ?,
                    extension_success = ?,
                    extension_latency_ms = ?,
                    extension_input_tokens = ?,
                    extension_output_tokens = ?,
                    handoff_passed = ?,
                    guardrail_interventions = ?,
                    total_latency_ms = ?,
                    predicted_diagnosis = ?
                WHERE run_id = ?
                """,
                (
                    status,
                    failure_stage,
                    int(pathologist_attempted),
                    int(pathologist_success),
                    pathologist_latency_ms,
                    pathologist_input_tokens,
                    pathologist_output_tokens,
                    int(extension_attempted),
                    int(extension_success),
                    extension_latency_ms,
                    extension_input_tokens,
                    extension_output_tokens,
                    int(handoff_passed),
                    guardrail_interventions,
                    total_latency_ms,
                    predicted_diagnosis,
                    run_id,
                ),
            )
            if cursor.rowcount != 1:
                raise EvaluationStoreError(
                    "The evaluation run was not found in the local metrics store."
                )
    except sqlite3.Error:
        raise EvaluationStoreError(
            "The final assessment metrics could not be saved locally."
        ) from None


def save_human_review(
    run_id: str,
    *,
    reference_diagnosis: str,
    advisory_helpful: bool | None,
    advisory_grounded: bool | None,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    initialize_store(database_path)
    try:
        with closing(sqlite3.connect(database_path, timeout=5)) as connection, connection:
            cursor = connection.execute(
                """
                UPDATE evaluation_runs
                SET reference_diagnosis = ?,
                    advisory_helpful = ?,
                    advisory_grounded = ?
                WHERE run_id = ? AND status = 'success'
                """,
                (
                    reference_diagnosis.strip(),
                    _to_database_bool(advisory_helpful),
                    _to_database_bool(advisory_grounded),
                    run_id,
                ),
            )
            if cursor.rowcount != 1:
                raise EvaluationStoreError(
                    "The selected completed assessment could not be reviewed."
                )
    except sqlite3.Error:
        raise EvaluationStoreError(
            "The human evaluation could not be saved locally."
        ) from None


def _to_database_bool(value: bool | None) -> int | None:
    return None if value is None else int(value)


def load_runs(
    *,
    limit: int = 1000,
    database_path: str | Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 1000:
        raise ValueError("Evaluation history limit must be from 1 to 1000.")
    initialize_store(database_path)
    try:
        with closing(sqlite3.connect(database_path, timeout=5)) as connection, connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT run_id, started_at, status, failure_stage,
                       pathologist_attempted, pathologist_success,
                       pathologist_latency_ms, pathologist_input_tokens,
                       pathologist_output_tokens, extension_attempted,
                       extension_success, extension_latency_ms,
                       extension_input_tokens, extension_output_tokens,
                       handoff_passed, guardrail_interventions, total_latency_ms,
                       predicted_diagnosis, reference_diagnosis,
                       advisory_helpful, advisory_grounded
                FROM evaluation_runs
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    except sqlite3.Error:
        raise EvaluationStoreError(
            "Evaluation metrics could not be read from the local store."
        ) from None
    return [dict(row) for row in rows]
