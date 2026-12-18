"""SQLite persistence package for REALITYCHECK AI."""

from app.database.db import get_connection, init_db
from app.database.repository import (
    create_job,
    create_user,
    delete_analysis,
    get_analysis_record,
    get_job,
    get_user_by_email,
    get_user_by_id,
    get_user_dashboard_summary,
    is_token_revoked,
    list_history,
    mark_report_generated,
    revoke_token,
    save_analysis,
    update_analysis_result,
    update_job,
)

__all__ = [
    "create_job",
    "create_user",
    "delete_analysis",
    "get_analysis_record",
    "get_connection",
    "get_job",
    "get_user_by_email",
    "get_user_by_id",
    "get_user_dashboard_summary",
    "init_db",
    "is_token_revoked",
    "list_history",
    "mark_report_generated",
    "revoke_token",
    "save_analysis",
    "update_analysis_result",
    "update_job",
]
