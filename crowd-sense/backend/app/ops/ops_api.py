from fastapi import APIRouter

from app.journey.journey_api import plan_journey
from app.journey.sanity_guard import (
    clear_anomalies,
    get_last_agent_run,
    get_recent_anomalies,
)
from .ops_agent import inspect_storage_environment, run_ops_agent

router = APIRouter(prefix="/api/ops", tags=["Ops Supervisor Agent"])


@router.get("/status")
def ops_status():
    from app.main import DB_PATH

    return {
        "storage": inspect_storage_environment(DB_PATH),
        "anomalies": get_recent_anomalies(limit=25),
        "last_run": get_last_agent_run(),
    }


@router.post("/run-agent")
def trigger_ops_agent():
    from app.main import DB_PATH, get_db

    return run_ops_agent(gtfs_db_path=DB_PATH, get_db_fn=get_db, plan_fn=plan_journey)


@router.post("/anomalies/clear")
def reset_anomalies():
    deleted = clear_anomalies()
    return {"deleted": deleted, "status": "ok"}