import logging

from fastapi import HTTPException
from redis.exceptions import RedisError
from sqlalchemy import select

from src.business.profile import PROFILE
from src.config.settings import Session, redis
from src.models.evaluation import Evaluation
from src.models.run import Run
from src.schemas.resources import run_view
from src.services import datasets
from src.services.audit import record

WAKE_KEY = "workbench:wake"
logger = logging.getLogger(__name__)


def require(db, run_id):
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "计算单不存在。")
    return run


def list_runs():
    with Session() as db:
        return [run_view(run) for run in db.scalars(select(Run).order_by(Run.created_at.desc(), Run.id.desc()))]


def submit(body, actor):
    control = PROFILE["parameter"]
    if not control["min"] <= body.parameter <= control["max"]:
        raise HTTPException(422, f"「{control['label']}」超出允许范围。")
    if not body.dataset_id and not body.evaluation_id:
        raise HTTPException(422, "请选择一份登记或一张评估单再提交计算。")
    if body.dataset_id and body.evaluation_id:
        raise HTTPException(422, "单登记计算与多登记评估只能二选一。")
    with Session.begin() as db:
        if body.dataset_id:
            datasets.require(db, body.dataset_id)
            run = Run(dataset_id=body.dataset_id, label=body.label, parameter=body.parameter, actor=actor)
        else:
            evaluation = db.get(Evaluation, body.evaluation_id)
            if evaluation is None:
                raise HTTPException(404, "评估单不存在。")
            run = Run(evaluation_id=evaluation.id, label=body.label, parameter=body.parameter, actor=actor)
        db.add(run)
        db.flush()
        record(db, actor, "run_queued", run.id)
        response = run_view(run)
    try:
        with redis.pipeline() as commands:
            commands.lpush(WAKE_KEY, run.id)
            commands.ltrim(WAKE_KEY, 0, 99)
            commands.execute()
    except RedisError:
        logger.warning("Redis wake signal failed for %s. Worker will poll the database.", run.id)
    return response
