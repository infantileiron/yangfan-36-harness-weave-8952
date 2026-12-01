"""HTTP 层冒烟测试：登录 → 导入登记 → 评估单（成功/退回/幂等）→ 提交计算。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite+pysqlite:///:memory:")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("JWT_SECRET", "test-secret-at-least-32-characters-long")
os.environ.setdefault("JWT_ISSUER", "test-issuer")
os.environ.setdefault("ARTIFACTS_DIR", tempfile.mkdtemp(prefix="weave-http-"))

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from migrations.bootstrap import migrate  # noqa: E402
from src.config import settings  # noqa: E402
from src.main import app  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.utils.passwords import hash_password  # noqa: E402
from src.utils.csv_data import render_csv  # noqa: E402
from src.business.profile import PROFILE  # noqa: E402

# 内存 SQLite 需 StaticPool 才能让所有连接共享同一个库。
test_engine = create_engine(
    "sqlite+pysqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = __import__("sqlalchemy.orm", fromlist=["sessionmaker"]).sessionmaker(
    test_engine, expire_on_commit=False)
settings.engine = test_engine
settings.Session = TestSession
import src.services.evaluations as eval_svc  # noqa: E402
import src.services.runs as run_svc  # noqa: E402
import src.services.datasets as data_svc  # noqa: E402
import src.services.auth as auth_svc  # noqa: E402
for module in (eval_svc, run_svc, data_svc, auth_svc):
    module.Session = TestSession

COLUMNS = [field["key"] for field in PROFILE["columns"]]
LOOMS = ("ZS-1", "ZS-2", "ZS-3")


def make_csv(rows):
    return render_csv(rows, COLUMNS)


def balanced_rows(prefix):
    rows, counter = [], 0
    for loom in LOOMS:
        for split in ("训练", "校准", "留出"):
            for label in (0, 1):
                for _ in range(6):
                    counter += 1
                    rows.append({"sample_id": f"{prefix}-{counter:03d}", "split": split, "loom": loom,
                                 "tension": 2.0 + (counter % 9), "opening": 3.0 + (counter % 19),
                                 "repeat": 4.0 + (counter % 23), "fault": label})
        rows.append({"sample_id": f"{prefix}-P-{loom}", "split": "待处理", "loom": loom,
                     "tension": 8.0, "opening": 6.0, "repeat": 12.0, "fault": None})
    return rows


class HttpSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        migrate(test_engine)
        with TestSession.begin() as db:
            db.add(Account(email="analyst@demo.local", role="analyst",
                           password_hash=hash_password("pw-12345678")))
        cls.client = TestClient(app)
        token = cls.client.post("/api/auth/login", json={
            "email": "analyst@demo.local", "password": "pw-12345678"}).json()["token"]
        cls.auth = {"Authorization": f"Bearer {token}"}

    def _import(self, name, rows):
        resp = self.client.post("/api/datasets", headers=self.auth,
                                json={"name": name, "csv": make_csv(rows)})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["id"]

    def test_full_evaluation_flow(self):
        id_a = self._import("登记A", balanced_rows("A"))
        id_b = self._import("登记B", balanced_rows("B"))

        # 同一组登记换顺序：第二次不新增。
        first = self.client.post("/api/evaluations", headers=self.auth,
                                 json={"name": "联合评估", "dataset_ids": [id_a, id_b]})
        self.assertEqual(first.status_code, 201, first.text)
        self.assertTrue(first.json()["created"])
        second = self.client.post("/api/evaluations", headers=self.auth,
                                  json={"name": "联合评估", "dataset_ids": [id_b, id_a]})
        self.assertEqual(second.status_code, 201, second.text)
        self.assertFalse(second.json()["created"])
        self.assertEqual(first.json()["id"], second.json()["id"])

        # 明细可查，含分组。
        detail = self.client.get(f"/api/evaluations/{first.json()['id']}", headers=self.auth)
        self.assertEqual(detail.status_code, 200)
        self.assertIn("groups", detail.json())

        # 基于评估单提交计算（Redis 不可用时仅告警，运行单仍入队）。
        run = self.client.post("/api/runs", headers=self.auth, json={
            "evaluation_id": first.json()["id"], "label": "评估计算", "parameter": 0.7})
        self.assertEqual(run.status_code, 202, run.text)
        self.assertEqual(run.json()["evaluation_id"], first.json()["id"])
        self.assertIsNone(run.json()["dataset_id"])

    def test_conflict_returns_422_with_diagnostics(self):
        rows_a = balanced_rows("C")
        rows_b = balanced_rows("D")
        rows_b.append({**rows_a[0], "tension": rows_a[0]["tension"] + 2})
        id_a = self._import("登记C", rows_a)
        id_b = self._import("登记D", rows_b)
        resp = self.client.post("/api/evaluations", headers=self.auth,
                                json={"name": "冲突评估", "dataset_ids": [id_a, id_b]})
        self.assertEqual(resp.status_code, 422)
        self.assertIn("diagnostics", resp.json()["detail"])
        # 退回后列表里不应出现这张评估单。
        listing = self.client.get("/api/evaluations", headers=self.auth).json()
        self.assertFalse(any(item["name"] == "冲突评估" for item in listing))

    def test_unknown_registration_rejected(self):
        resp = self.client.post("/api/evaluations", headers=self.auth,
                                json={"name": "空评估", "dataset_ids": ["x" * 36]})
        self.assertEqual(resp.status_code, 404)


if __name__ == "__main__":
    unittest.main()
