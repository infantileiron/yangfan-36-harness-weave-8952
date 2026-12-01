import hashlib
import json

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.business.grouping import PlanningError, plan_registrations
from src.config.settings import Session
from src.models.dataset import Dataset
from src.models.evaluation import Evaluation
from src.schemas.resources import evaluation_view
from src.services.audit import record


def fingerprint_for(dataset_ids):
    payload = json.dumps(sorted(set(dataset_ids)), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def require(db, evaluation_id):
    evaluation = db.get(Evaluation, evaluation_id)
    if evaluation is None:
        raise HTTPException(404, "评估单不存在。")
    return evaluation


def list_evaluations():
    with Session() as db:
        return [evaluation_view(item) for item in db.scalars(
            select(Evaluation).order_by(Evaluation.created_at.desc(), Evaluation.id.desc()))]


def create(name, dataset_ids, actor):
    unique_ids = list(dict.fromkeys(dataset_ids))
    if len(unique_ids) < 1:
        raise HTTPException(422, "至少选择一份登记。")
    fingerprint = fingerprint_for(unique_ids)
    with Session.begin() as db:
        existing = db.scalar(select(Evaluation).where(Evaluation.fingerprint == fingerprint))
        if existing is not None:
            return evaluation_view(existing), False

        datasets = []
        missing = []
        for dataset_id in unique_ids:
            dataset = db.get(Dataset, dataset_id)
            if dataset is None:
                missing.append(dataset_id)
            else:
                datasets.append((dataset.id, dataset.rows))
        if missing:
            raise HTTPException(404, f"登记不存在：{', '.join(missing)}")

        try:
            plan = plan_registrations(datasets)
        except PlanningError as exc:
            # 规划不成立：不写任何评估单，只把诊断退回给操作员。
            raise HTTPException(422, detail={"message": "评估规划不成立，未生成评估结果。",
                                             "diagnostics": exc.diagnostics}) from exc

        evaluation = Evaluation(
            fingerprint=fingerprint, name=name, dataset_ids=unique_ids,
            groups=plan["groups"], loom_counts=plan["loom_counts"],
            merged_rows=plan["merged_rows"], author=actor,
        )
        try:
            with db.begin_nested():
                db.add(evaluation)
                db.flush()
        except IntegrityError:
            existing = db.scalar(
                select(Evaluation).where(Evaluation.fingerprint == fingerprint).with_for_update())
            if existing is None:
                raise
            return evaluation_view(existing), False
        record(db, actor, "evaluation_created", evaluation.id)
        return evaluation_view(evaluation), True


def details(evaluation_id):
    with Session() as db:
        return evaluation_view(require(db, evaluation_id), include_groups=True)
