"""评估单与计算链路的集成测试，用 SQLite 内存库代替 MySQL/Redis。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# settings 在导入时读取环境变量，测试用本地占位值，随后替换 Session。
os.environ.setdefault("DATABASE_URL", "sqlite+pysqlite:///:memory:")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("JWT_SECRET", "test-secret-at-least-32-characters-long")
os.environ.setdefault("JWT_ISSUER", "test-issuer")
_ARTIFACT_DIR = tempfile.mkdtemp(prefix="weave-test-")
os.environ.setdefault("ARTIFACTS_DIR", _ARTIFACT_DIR)

from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from migrations.bootstrap import SCHEMA, migrate  # noqa: E402
from src.business.grouping import PlanningError  # noqa: E402
from src.models.dataset import Dataset  # noqa: E402
from src.models.evaluation import Evaluation  # noqa: E402
from src.models.run import Run  # noqa: E402
from src.services import evaluations, runs  # noqa: E402
from src.services.executor import execute  # noqa: E402
from src.schemas.requests import RunRequest  # noqa: E402
from src.utils.csv_data import digest  # noqa: E402

LOOMS = ("ZS-1", "ZS-2", "ZS-3")


def row(sample, split, loom, fault, tension=5.0, opening=10.0, repeat=15.0):
    return {"sample_id": sample, "split": split, "loom": loom,
            "tension": tension, "opening": opening, "repeat": repeat, "fault": fault}


def balanced_rows(prefix, per_side=6):
    rows = []
    counter = 0
    for loom in LOOMS:
        for split in ("训练", "校准", "留出"):
            for label in (0, 1):
                for _ in range(per_side):
                    counter += 1
                    # 让测值随编号变化，保证特征缩放器有非零方差。
                    tension = 2.0 + (counter % 9)
                    opening = 3.0 + (counter % 19)
                    repeat = 4.0 + (counter % 23)
                    rows.append(row(f"{prefix}-{counter:03d}", split, loom, label,
                                    tension=tension, opening=opening, repeat=repeat))
        rows.append(row(f"{prefix}-P-{loom}", "待处理", loom, None,
                        tension=8.0, opening=6.0, repeat=12.0))
    return rows


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite+pysqlite:///:memory:")
        migrate(self.engine)
        self.session = sessionmaker(self.engine, expire_on_commit=False)
        # 把服务层依赖的 Session 替换为内存会话。
        import src.services.evaluations as eval_service
        import src.services.runs as run_service
        import src.services.executor as executor_service
        self._patches = []
        for module in (eval_service, run_service, executor_service):
            self._patches.append((module, "Session", module.Session))
            module.Session = self.session

    def tearDown(self):
        for module, name, original in self._patches:
            setattr(module, name, original)
        self.engine.dispose()

    def _insert_dataset(self, name, rows):
        with self.session.begin() as db:
            item = Dataset(name=name, checksum=digest(rows), rows=rows, author="analyst@demo.local")
            db.add(item)
            db.flush()
            return item.id

    def test_evaluation_idempotent_across_order(self):
        id_a = self._insert_dataset("登记A", balanced_rows("A"))
        id_b = self._insert_dataset("登记B", balanced_rows("B"))
        first, created_first = evaluations.create("评估单", [id_a, id_b], "analyst@demo.local")
        second, created_second = evaluations.create("评估单", [id_b, id_a], "analyst@demo.local")
        self.assertTrue(created_first)
        self.assertFalse(created_second)
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        with self.session() as db:
            self.assertEqual(db.scalar(select(Evaluation)), db.get(Evaluation, first["id"]))

    def test_evaluation_merges_shared_sample_once(self):
        rows_a = balanced_rows("A")
        rows_b = balanced_rows("B")
        rows_b.append({**rows_a[0]})
        id_a = self._insert_dataset("登记A", rows_a)
        id_b = self._insert_dataset("登记B", rows_b)
        view, _ = evaluations.create("评估单", [id_a, id_b], "analyst@demo.local")
        self.assertEqual(view["rows_count"], len(rows_a) + len(rows_b) - 1)

    def test_conflict_returns_diagnostics_and_persists_nothing(self):
        rows_a = balanced_rows("A")
        rows_b = balanced_rows("B")
        rows_b.append({**rows_a[0], "tension": rows_a[0]["tension"] + 2})
        id_a = self._insert_dataset("登记A", rows_a)
        id_b = self._insert_dataset("登记B", rows_b)
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as caught:
            evaluations.create("评估单", [id_a, id_b], "analyst@demo.local")
        self.assertEqual(caught.exception.status_code, 422)
        self.assertIn("diagnostics", caught.exception.detail)
        with self.session() as db:
            self.assertEqual(db.scalar(select(Evaluation)), None)

    def test_run_from_evaluation_executes_end_to_end(self):
        dataset_id = self._insert_dataset("单登记", balanced_rows("D"))
        view, _ = evaluations.create("评估单", [dataset_id], "analyst@demo.local")
        request = RunRequest(evaluation_id=view["id"], label="评估计算", parameter=0.7)
        # 绕过 Redis，直接构造运行单并交给执行器。
        with self.session.begin() as db:
            run = Run(evaluation_id=view["id"], label=request.label,
                      parameter=request.parameter, actor="analyst@demo.local",
                      status="running", lease="lease-1")
            db.add(run)
            db.flush()
            run_id = run.id
        with self.session() as db:
            merged_rows = db.get(Evaluation, view["id"]).merged_rows
        execute((run_id, "lease-1", 0.7, merged_rows))
        with self.session() as db:
            finished = db.get(Run, run_id)
            self.assertEqual(finished.status, "succeeded")
            self.assertIsNotNone(finished.result)
            self.assertTrue(finished.result["rows"])

    def test_run_requires_dataset_or_evaluation(self):
        request = RunRequest(label="无来源", parameter=0.7)
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as caught:
            runs.submit(request, "analyst@demo.local")
        self.assertEqual(caught.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
