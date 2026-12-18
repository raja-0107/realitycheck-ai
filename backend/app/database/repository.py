"""Parameterized SQLite repository enforcing strict per-user ownership isolation."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.database.db import get_connection


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# User & Token Revocation Queries
# ---------------------------------------------------------------------------


def create_user(
    user_id: str,
    full_name: str,
    email: str,
    password_hash: str,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    created_at = _utc_now_iso()
    normalized_email = email.strip().lower()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO users (id, full_name, email, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, full_name.strip(), normalized_email, password_hash, created_at),
        )
    return {
        "id": user_id,
        "full_name": full_name.strip(),
        "email": normalized_email,
        "created_at": created_at,
    }


def get_user_by_email(email: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    normalized_email = email.strip().lower()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email = ?",
            (normalized_email,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


DEFAULT_WORKSPACE_USER_ID = "usr_workspace"


def ensure_default_workspace_user(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Ensure the built-in local workspace user row exists in SQLite for login-free mode."""
    existing = get_user_by_id(DEFAULT_WORKSPACE_USER_ID, db_path=db_path)
    if existing:
        return existing

    created_at = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO users (id, full_name, email, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                DEFAULT_WORKSPACE_USER_ID,
                "Workspace Investigator",
                "workspace@realitycheck.local",
                "!workspace-no-login!",
                created_at,
            ),
        )
    return get_user_by_id(DEFAULT_WORKSPACE_USER_ID, db_path=db_path) or {
        "id": DEFAULT_WORKSPACE_USER_ID,
        "full_name": "Workspace Investigator",
        "email": "workspace@realitycheck.local",
        "created_at": created_at,
    }


def revoke_token(jti: str, expires_at: int, db_path: Optional[Path] = None) -> None:
    now_ts = int(datetime.now(timezone.utc).timestamp())
    with get_connection(db_path) as conn:
        # Opportunistically prune already-expired revocation rows
        conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now_ts,))
        conn.execute(
            """
            INSERT OR REPLACE INTO revoked_tokens (jti, expires_at, revoked_at)
            VALUES (?, ?, ?)
            """,
            (jti, int(expires_at), _utc_now_iso()),
        )


def is_token_revoked(jti: str, db_path: Optional[Path] = None) -> bool:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM revoked_tokens WHERE jti = ?",
            (jti,),
        ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Analysis Persistence & Per-User Ownership Queries
# ---------------------------------------------------------------------------


def _extract_analysis_index_fields(result: Dict[str, Any]) -> Dict[str, Any]:
    media_type = str(result.get("media_type", "image")).lower()
    if media_type == "video":
        filename = str((result.get("video_information") or {}).get("filename") or "video.mp4")
        summary = result.get("analysis_summary") or {}
        frames_extracted = summary.get("frames_extracted")
        frames_analyzed = summary.get("frames_analyzed")
        suspicious_frames = summary.get("suspicious_frames")
        assessment_label = str(
            (result.get("overall_assessment") or {}).get("label")
            or summary.get("overall_assessment")
            or "Inconclusive"
        )
    elif media_type == "audio":
        filename = str(
            (result.get("audio_metadata") or {}).get("filename")
            or (result.get("file_information") or {}).get("filename")
            or "audio.wav"
        )
        frames_extracted = None
        frames_analyzed = None
        suspicious_frames = None
        assessment_label = str(
            (result.get("overall_assessment") or {}).get("label") or "Inconclusive"
        )
    else:
        filename = str((result.get("file_information") or {}).get("filename") or "upload")
        frames_extracted = None
        frames_analyzed = None
        suspicious_frames = None
        assessment_label = str(
            (result.get("overall_assessment") or {}).get("label") or "Inconclusive"
        )

    suspicious = bool(
        (result.get("overall_assessment") or {}).get("suspicious_indicator_present", False)
    )
    return {
        "media_type": media_type,
        "filename": filename,
        "analysis_status": str(result.get("status") or "completed"),
        "assessment_label": assessment_label,
        "suspicious_indicator": 1 if suspicious else 0,
        "processing_time_ms": result.get("processing_time_ms"),
        "frames_extracted": frames_extracted,
        "frames_analyzed": frames_analyzed,
        "suspicious_frames": suspicious_frames,
    }


def save_analysis(
    user_id: str,
    result: Dict[str, Any],
    artifact_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> None:
    if user_id == DEFAULT_WORKSPACE_USER_ID:
        ensure_default_workspace_user(db_path=db_path)

    analysis_id = str(result["analysis_id"])
    meta = _extract_analysis_index_fields(result)
    now = _utc_now_iso()
    payload_str = json.dumps(result)
    art_str = str(artifact_dir) if artifact_dir is not None else None

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                id, user_id, media_type, filename, analysis_status,
                assessment_label, suspicious_indicator, processing_time_ms,
                result_json, artifact_dir, report_path, report_available,
                frames_extracted, frames_analyzed, suspicious_frames,
                created_at, completed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                media_type = excluded.media_type,
                filename = excluded.filename,
                analysis_status = excluded.analysis_status,
                assessment_label = excluded.assessment_label,
                suspicious_indicator = excluded.suspicious_indicator,
                processing_time_ms = excluded.processing_time_ms,
                result_json = excluded.result_json,
                artifact_dir = COALESCE(excluded.artifact_dir, analyses.artifact_dir),
                frames_extracted = excluded.frames_extracted,
                frames_analyzed = excluded.frames_analyzed,
                suspicious_frames = excluded.suspicious_frames,
                completed_at = excluded.completed_at
            """,
            (
                analysis_id,
                user_id,
                meta["media_type"],
                meta["filename"],
                meta["analysis_status"],
                meta["assessment_label"],
                meta["suspicious_indicator"],
                meta["processing_time_ms"],
                payload_str,
                art_str,
                meta["frames_extracted"],
                meta["frames_analyzed"],
                meta["suspicious_frames"],
                now,
                now,
            ),
        )


def update_analysis_result(
    analysis_id: str,
    user_id: str,
    result: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> bool:
    payload_str = json.dumps(result)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE analyses SET result_json = ? WHERE id = ? AND user_id = ?",
            (payload_str, analysis_id, user_id),
        )
    return cur.rowcount > 0


def get_analysis_record(
    analysis_id: str,
    user_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, user_id, media_type, filename, analysis_status,
                   assessment_label, suspicious_indicator, processing_time_ms,
                   result_json, artifact_dir, report_path, report_available,
                   frames_extracted, frames_analyzed, suspicious_frames,
                   created_at, completed_at
            FROM analyses
            WHERE id = ? AND user_id = ?
            """,
            (analysis_id, user_id),
        ).fetchone()
    if not row:
        return None
    record = dict(row)
    record["result"] = json.loads(record.pop("result_json"))
    record["report_available"] = bool(record["report_available"])
    record["suspicious_indicator"] = bool(record["suspicious_indicator"])
    return record


def mark_report_generated(
    analysis_id: str,
    user_id: str,
    report_path: Path,
    db_path: Optional[Path] = None,
) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE analyses
            SET report_path = ?, report_available = 1
            WHERE id = ? AND user_id = ?
            """,
            (str(report_path), analysis_id, user_id),
        )
    return cur.rowcount > 0


def list_history(
    user_id: str,
    media_type: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 200,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    sql = """
        SELECT id, filename, media_type, analysis_status, assessment_label,
               suspicious_indicator, processing_time_ms,
               created_at, completed_at, report_available,
               frames_extracted, frames_analyzed, suspicious_frames
        FROM analyses
        WHERE user_id = ?
    """
    params: List[Any] = [user_id]

    if media_type and media_type.lower() in {"image", "video", "audio"}:
        sql += " AND media_type = ?"
        params.append(media_type.lower())

    if search and search.strip():
        escaped = (
            search.strip()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        like = f"%{escaped}%"
        sql += " AND (filename LIKE ? ESCAPE '\\' OR id LIKE ? ESCAPE '\\' OR assessment_label LIKE ? ESCAPE '\\')"
        params.extend([like, like, like])

    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(max(1, min(int(limit), 500)))

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()

    items: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["report_available"] = bool(item["report_available"])
        item["suspicious_indicator"] = bool(item["suspicious_indicator"])
        items.append(item)
    return items


def delete_analysis(
    analysis_id: str,
    user_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    record = get_analysis_record(analysis_id, user_id, db_path=db_path)
    if not record:
        return None
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM analyses WHERE id = ? AND user_id = ?",
            (analysis_id, user_id),
        )
    return record


def get_user_dashboard_summary(
    user_id: str,
    days: int = 30,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute strictly real dashboard metrics and trends from user-owned SQLite analyses."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, media_type, filename, assessment_label,
                   suspicious_indicator, processing_time_ms,
                   result_json, report_available, created_at
            FROM analyses
            WHERE user_id = ?
            ORDER BY created_at DESC
            """,
            (user_id,),
        ).fetchall()

    total = len(rows)
    suspicious_count = 0
    nominal_count = 0
    inconclusive_count = 0
    times_ms: List[float] = []
    media_counts: Dict[str, int] = {"image": 0, "video": 0, "audio": 0}

    cutoff_dt: Optional[datetime] = None
    if days > 0:
        cutoff_dt = datetime.now(timezone.utc) - timedelta(days=days)

    daily_buckets: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"images": 0, "videos": 0, "audio": 0, "total": 0, "suspicious": 0}
    )

    recent_investigations: List[Dict[str, Any]] = []
    key_insights: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows):
        mtype = str(row["media_type"]).lower()
        if mtype in media_counts:
            media_counts[mtype] += 1

        is_suspicious = bool(row["suspicious_indicator"])
        label = str(row["assessment_label"] or "")
        lowered = label.lower()

        if is_suspicious:
            suspicious_count += 1
        elif "no strong suspicious" in lowered:
            nominal_count += 1
        else:
            inconclusive_count += 1

        if row["processing_time_ms"] is not None:
            times_ms.append(float(row["processing_time_ms"]))

        created_str = str(row["created_at"])
        try:
            created_dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
        except Exception:
            created_dt = datetime.now(timezone.utc)

        if cutoff_dt is None or created_dt >= cutoff_dt:
            day_key = created_dt.strftime("%Y-%m-%d")
            bucket = daily_buckets[day_key]
            bucket["total"] += 1
            if mtype == "image":
                bucket["images"] += 1
            elif mtype == "video":
                bucket["videos"] += 1
            elif mtype == "audio":
                bucket["audio"] += 1
            if is_suspicious:
                bucket["suspicious"] += 1

        if idx < 6:
            recent_investigations.append(
                {
                    "id": row["id"],
                    "filename": row["filename"],
                    "media_type": mtype,
                    "assessment_label": label,
                    "suspicious_indicator": is_suspicious,
                    "processing_time_ms": row["processing_time_ms"],
                    "report_available": bool(row["report_available"]),
                    "created_at": created_str,
                }
            )

        if len(key_insights) < 4:
            try:
                parsed = json.loads(row["result_json"])
            except Exception:
                parsed = {}
            gemini = parsed.get("gemini_explanation") or {}
            insight_text = (
                gemini.get("what_was_detected")
                if gemini.get("status") == "completed" and gemini.get("what_was_detected")
                else (parsed.get("overall_assessment") or {}).get("explanation") or label
            )
            key_insights.append(
                {
                    "analysis_id": row["id"],
                    "filename": row["filename"],
                    "media_type": mtype,
                    "assessment_label": label,
                    "summary": str(insight_text),
                    "source": "gemini" if gemini.get("status") == "completed" else "pipeline",
                    "created_at": created_str,
                }
            )

    avg_ms = round(sum(times_ms) / len(times_ms), 1) if times_ms else None
    daily_series = [
        {"date": day, **daily_buckets[day]} for day in sorted(daily_buckets.keys())
    ]

    def _pct(n: int) -> float:
        return round((n / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "total_analyses": total,
        "suspicious_media": suspicious_count,
        "no_strong_indicators": nominal_count,
        "inconclusive_or_incomplete": inconclusive_count,
        "avg_processing_time_ms": avg_ms,
        "media_breakdown": {
            "image": {"count": media_counts["image"], "percent": _pct(media_counts["image"])},
            "video": {"count": media_counts["video"], "percent": _pct(media_counts["video"])},
            "audio": {"count": media_counts["audio"], "percent": _pct(media_counts["audio"])},
        },
        "daily_series": daily_series,
        "recent_investigations": recent_investigations,
        "key_insights": key_insights,
    }


# ---------------------------------------------------------------------------
# Background Job Tracking
# ---------------------------------------------------------------------------


def create_job(
    job_id: str,
    analysis_id: str,
    user_id: str,
    total_frames: int = 0,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if user_id == DEFAULT_WORKSPACE_USER_ID:
        ensure_default_workspace_user(db_path=db_path)

    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, analysis_id, user_id, status,
                progress_percent, frames_processed, total_frames,
                error, created_at, updated_at
            )
            VALUES (?, ?, ?, 'queued', 0, 0, ?, NULL, ?, ?)
            """,
            (job_id, analysis_id, user_id, total_frames, now, now),
        )
    return {
        "job_id": job_id,
        "analysis_id": analysis_id,
        "status": "queued",
        "progress_percent": 0,
        "frames_processed": 0,
        "total_frames": total_frames,
        "error": None,
        "result": None,
    }


def fail_stale_inflight_jobs(db_path: Optional[Path] = None) -> int:
    """Mark orphaned queued/processing jobs left over from a prior server shutdown as failed."""
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE jobs
            SET status = 'failed',
                progress_percent = 100,
                error = COALESCE(error, 'Interrupted by backend restart before completion.'),
                updated_at = ?
            WHERE status IN ('queued', 'processing')
            """,
            (now,),
        )
    return int(cur.rowcount or 0)


def update_job(
    job_id: str,
    user_id: str,
    status: str,
    progress_percent: int,
    frames_processed: int,
    total_frames: int,
    error: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> None:
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE jobs
            SET status = ?, progress_percent = ?, frames_processed = ?,
                total_frames = ?, error = ?, updated_at = ?
            WHERE job_id = ? AND user_id = ?
            """,
            (
                status,
                int(max(0, min(100, progress_percent))),
                int(max(0, frames_processed)),
                int(max(0, total_frames)),
                error,
                now,
                job_id,
                user_id,
            ),
        )


def get_job(
    job_id: str,
    user_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT job_id, analysis_id, user_id, status,
                   progress_percent, frames_processed, total_frames, error
            FROM jobs
            WHERE job_id = ? AND user_id = ?
            """,
            (job_id, user_id),
        ).fetchone()
    if not row:
        return None
    job = dict(row)
    result = None
    if job["status"] == "completed":
        rec = get_analysis_record(job["analysis_id"], user_id, db_path=db_path)
        if rec:
            result = rec["result"]
    return {
        "job_id": job["job_id"],
        "analysis_id": job["analysis_id"],
        "status": job["status"],
        "progress_percent": job["progress_percent"],
        "frames_processed": job["frames_processed"],
        "total_frames": job["total_frames"],
        "error": job["error"],
        "result": result,
    }


# ---------------------------------------------------------------------------
# Media Origin & Tool Attribution Persistence
# ---------------------------------------------------------------------------


def _extract_attribution_index_fields(result: Dict[str, Any]) -> Dict[str, Any]:
    file_info = result.get("file_information") or {}
    cls_info = result.get("media_classification") or {}
    ai_attr = result.get("ai_generation_attribution") or {}
    ed_attr = result.get("editing_application_attribution") or {}
    c2pa = result.get("c2pa_verification") or {}

    return {
        "media_type": str(result.get("media_type") or "image").lower(),
        "filename": str(file_info.get("filename") or "upload"),
        "sha256": str(result.get("sha256") or "") or None,
        "classification": str(cls_info.get("classification") or "Real / Human-created"),
        "ai_tool": str(ai_attr.get("tool") or "Unknown"),
        "ai_tool_status": str(ai_attr.get("status") or "UNKNOWN"),
        "editing_app": str(ed_attr.get("application") or "Unknown"),
        "editing_app_status": str(ed_attr.get("status") or "UNKNOWN"),
        "c2pa_status": str(c2pa.get("status") or "NOT_FOUND"),
        "processing_time_ms": result.get("processing_time_ms"),
    }


def save_attribution_investigation(
    user_id: str,
    result: Dict[str, Any],
    artifact_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if user_id == DEFAULT_WORKSPACE_USER_ID:
        ensure_default_workspace_user(db_path=db_path)

    investigation_id = str(result["investigation_id"])
    meta = _extract_attribution_index_fields(result)
    now = result.get("created_at") or _utc_now_iso()
    enriched_result = dict(result)
    enriched_result.setdefault("created_at", now)
    payload_str = json.dumps(enriched_result)
    art_str = str(artifact_dir) if artifact_dir is not None else None

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO attribution_investigations (
                investigation_id, user_id, media_type, filename, sha256,
                classification, ai_tool, ai_tool_status,
                editing_app, editing_app_status, c2pa_status,
                processing_time_ms, result_json, artifact_dir,
                report_path, report_available, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?)
            ON CONFLICT(investigation_id) DO UPDATE SET
                media_type = excluded.media_type,
                filename = excluded.filename,
                sha256 = excluded.sha256,
                classification = excluded.classification,
                ai_tool = excluded.ai_tool,
                ai_tool_status = excluded.ai_tool_status,
                editing_app = excluded.editing_app,
                editing_app_status = excluded.editing_app_status,
                c2pa_status = excluded.c2pa_status,
                processing_time_ms = excluded.processing_time_ms,
                result_json = excluded.result_json,
                artifact_dir = COALESCE(excluded.artifact_dir, attribution_investigations.artifact_dir)
            """,
            (
                investigation_id,
                user_id,
                meta["media_type"],
                meta["filename"],
                meta["sha256"],
                meta["classification"],
                meta["ai_tool"],
                meta["ai_tool_status"],
                meta["editing_app"],
                meta["editing_app_status"],
                meta["c2pa_status"],
                meta["processing_time_ms"],
                payload_str,
                art_str,
                now,
            ),
        )
    return enriched_result


def get_attribution_investigation(
    investigation_id: str,
    user_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT investigation_id, user_id, media_type, filename, sha256,
                   classification, ai_tool, ai_tool_status,
                   editing_app, editing_app_status, c2pa_status,
                   processing_time_ms, result_json, artifact_dir,
                   report_path, report_available, created_at
            FROM attribution_investigations
            WHERE investigation_id = ? AND user_id = ?
            """,
            (investigation_id, user_id),
        ).fetchone()
    if not row:
        return None
    record = dict(row)
    record["result"] = json.loads(record.pop("result_json"))
    record["report_available"] = bool(record["report_available"])
    record["result"]["report_available"] = record["report_available"]
    return record


def update_attribution_investigation_result(
    investigation_id: str,
    user_id: str,
    result: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> bool:
    payload_str = json.dumps(result)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE attribution_investigations
            SET result_json = ?
            WHERE investigation_id = ? AND user_id = ?
            """,
            (payload_str, investigation_id, user_id),
        )
    return cur.rowcount > 0


def mark_attribution_report_generated(
    investigation_id: str,
    user_id: str,
    report_path: Path,
    db_path: Optional[Path] = None,
) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE attribution_investigations
            SET report_path = ?, report_available = 1
            WHERE investigation_id = ? AND user_id = ?
            """,
            (str(report_path), investigation_id, user_id),
        )
    return cur.rowcount > 0


def list_attribution_history(
    user_id: str,
    media_type: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 200,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    sql = """
        SELECT investigation_id, filename, media_type, classification,
               ai_tool, ai_tool_status, editing_app, editing_app_status,
               c2pa_status, created_at, processing_time_ms, report_available
        FROM attribution_investigations
        WHERE user_id = ?
    """
    params: List[Any] = [user_id]

    if media_type and media_type.lower() in {"image", "video", "audio"}:
        sql += " AND media_type = ?"
        params.append(media_type.lower())

    if search and search.strip():
        escaped = (
            search.strip()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        like = f"%{escaped}%"
        sql += (
            " AND (filename LIKE ? ESCAPE '\\' OR investigation_id LIKE ? ESCAPE '\\' "
            "OR classification LIKE ? ESCAPE '\\' OR ai_tool LIKE ? ESCAPE '\\' "
            "OR editing_app LIKE ? ESCAPE '\\')"
        )
        params.extend([like, like, like, like, like])

    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(max(1, min(int(limit), 500)))

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()

    items: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["report_available"] = bool(item["report_available"])
        items.append(item)
    return items


def delete_attribution_investigation(
    investigation_id: str,
    user_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    record = get_attribution_investigation(investigation_id, user_id, db_path=db_path)
    if not record:
        return None
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM attribution_investigations WHERE investigation_id = ? AND user_id = ?",
            (investigation_id, user_id),
        )
    return record

