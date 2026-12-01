"""多登记评估规划的单元测试，只覆盖纯业务逻辑，不依赖数据库。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.business.grouping import (  # noqa: E402
    MIN_PER_SIDE,
    SUPERVISED_SPLITS,
    PlanningError,
    build_groups,
    plan_registrations,
)

LOOMS = ("ZS-1", "ZS-2", "ZS-3")


def row(sample, split, loom, fault, tension=5.0, opening=10.0, repeat=15.0):
    return {"sample_id": sample, "split": split, "loom": loom,
            "tension": tension, "opening": opening, "repeat": repeat, "fault": fault}


def balanced_registration(reg_id, prefix, looms=LOOMS, per_side=6, with_pending=True):
    """每台织机每个三边各 per_side 正例 + per_side 负例，可选每台一条待处理样。"""
    rows = []
    counter = 0
    for loom in looms:
        for split in SUPERVISED_SPLITS:
            for label in (0, 1):
                for _ in range(per_side):
                    counter += 1
                    rows.append(row(f"{prefix}-{counter:03d}", split, loom, label))
        if with_pending:
            rows.append(row(f"{prefix}-P-{loom}", "待处理", loom, None))
    return reg_id, rows


def types(diagnostics):
    return {item["type"] for item in diagnostics}


class GroupingTests(unittest.TestCase):
    def test_same_sample_chains_registrations_into_one_group(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        rows_b.append({**rows_a[0]})  # B 复用 A 的同号样片 -> 两份登记串成同一布卷
        plan = plan_registrations([("A", rows_a), ("B", rows_b)])
        chained = [group for group in plan["groups"]
                   if set(group["registrations"]) == {"A", "B"}]
        self.assertEqual(len(chained), 1)
        # 同号样片只算一次：合并后总数小于两份登记行数之和。
        self.assertEqual(len(plan["merged_rows"]), len(rows_a) + len(rows_b) - 1)

    def test_transitive_chain_across_three_registrations(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        _, rows_c = balanced_registration("C", "C")
        rows_b.append({**rows_a[0]})          # A-B 共享 A-001
        rows_c.append({**rows_b[0]})          # B-C 共享 B-001
        plan = plan_registrations([("A", rows_a), ("B", rows_b), ("C", rows_c)])
        chained = [group for group in plan["groups"]
                   if set(group["registrations"]) == {"A", "B", "C"}]
        self.assertEqual(len(chained), 1)

    def test_independent_registrations_stay_separate_groups(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        plan = plan_registrations([("A", rows_a), ("B", rows_b)])
        groups_by_reg = {tuple(group["registrations"]) for group in plan["groups"]}
        self.assertEqual(groups_by_reg, {("A",), ("B",)})

    def test_order_independent_result(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        rows_b.append({**rows_a[0]})
        first = plan_registrations([("A", rows_a), ("B", rows_b)])
        second = plan_registrations([("B", rows_b), ("A", rows_a)])
        signature = lambda plan: [(r["sample_id"], r["split"], r["_group"]) for r in plan["merged_rows"]]
        self.assertEqual(signature(first), signature(second))
        self.assertEqual(first["groups"], second["groups"])

    def test_measure_conflict_rejects_without_result(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        shared = rows_a[0]
        rows_b.append({**shared, "tension": shared["tension"] + 1.5})
        with self.assertRaises(PlanningError) as caught:
            plan_registrations([("A", rows_a), ("B", rows_b)])
        self.assertIn("sample_conflict", types(caught.exception.diagnostics))

    def test_label_conflict_rejects(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        shared = rows_a[0]
        rows_b.append({**shared, "fault": 1 - shared["fault"]})
        with self.assertRaises(PlanningError) as caught:
            plan_registrations([("A", rows_a), ("B", rows_b)])
        conflict = next(item for item in caught.exception.diagnostics if item["type"] == "sample_conflict")
        self.assertIn("fault", conflict["fields"])

    def test_split_and_loom_conflict_rejects(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        shared = rows_a[0]
        rows_b.append({**shared, "split": "留出" if shared["split"] == "训练" else "训练"})
        with self.assertRaises(PlanningError) as caught:
            plan_registrations([("A", rows_a), ("B", rows_b)])
        self.assertIn("split", caught.exception.diagnostics[0]["fields"])

    def test_group_never_split_across_sides(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        rows_b.append({**rows_a[0]})
        plan = plan_registrations([("A", rows_a), ("B", rows_b)])
        for group in plan["groups"]:
            splits = {r["split"] for r in plan["merged_rows"] if r["_group"] == group["group_id"]}
            self.assertEqual(len(splits), 1)

    def test_every_loom_has_positive_and_negative_on_each_side(self):
        _, rows_a = balanced_registration("A", "A")
        plan = plan_registrations([("A", rows_a)])
        for loom, sides in plan["loom_counts"].items():
            for split in SUPERVISED_SPLITS:
                self.assertGreaterEqual(sides[split]["positive"], MIN_PER_SIDE)
                self.assertGreaterEqual(sides[split]["negative"], MIN_PER_SIDE)

    def test_shortage_reports_missing_label_instead_of_result(self):
        rows = []
        for loom in LOOMS:
            for split in SUPERVISED_SPLITS:
                for _ in range(12):
                    rows.append(row(f"X-{loom}-{split}-{len(rows)}", split, loom, 1))
            rows.append(row(f"X-P-{loom}", "待处理", loom, None))
        with self.assertRaises(PlanningError) as caught:
            plan_registrations([("X", rows)])
        shortages = [item for item in caught.exception.diagnostics
                     if item["type"] == "split_shortage" and item["label"] == "negative"]
        # 每台织机三个边都缺负例。
        self.assertEqual(len(shortages), len(LOOMS) * len(SUPERVISED_SPLITS))
        self.assertTrue(all(item["needed"] == MIN_PER_SIDE for item in shortages))

    def test_pending_shortage_reported(self):
        # 两台织机的监督样齐全，但完全没有待处理样片。
        _, rows = balanced_registration("A", "A", looms=("ZS-1", "ZS-2"), with_pending=False)
        with self.assertRaises(PlanningError) as caught:
            plan_registrations([("A", rows)])
        self.assertIn("pending_shortage", types(caught.exception.diagnostics))

    def test_cross_loom_group_rejected(self):
        # 两个同号样片把 A、B 串成同一布卷，但两台织机不一致 -> 整组跨织机。
        entries = [
            ("A", [row("S1", "训练", "ZS-1", 1), row("S2", "训练", "ZS-2", 0)]),
            ("B", [row("S1", "训练", "ZS-1", 1), row("S2", "训练", "ZS-2", 0)]),
        ]
        with self.assertRaises(PlanningError) as caught:
            build_groups(sorted(
                ((reg, r) for reg, rs in entries for r in rs),
                key=lambda item: (item[0], item[1]["sample_id"])))
        self.assertIn("cross_loom_group", types(caught.exception.diagnostics))

    def test_mixed_split_group_rejected(self):
        entries = [
            ("A", [row("S1", "训练", "ZS-1", 1), row("S2", "留出", "ZS-1", 0)]),
            ("B", [row("S1", "训练", "ZS-1", 1), row("S2", "留出", "ZS-1", 0)]),
        ]
        with self.assertRaises(PlanningError) as caught:
            build_groups(sorted(
                ((reg, r) for reg, rs in entries for r in rs),
                key=lambda item: (item[0], item[1]["sample_id"])))
        self.assertIn("mixed_split_group", types(caught.exception.diagnostics))

    def test_unlabeled_supervised_sample_reported_as_stuck(self):
        rows = []
        for loom in LOOMS:
            for split in SUPERVISED_SPLITS:
                for label in (0, 1):
                    for _ in range(6):
                        rows.append(row(f"X-{loom}-{split}-{label}-{len(rows)}", split, loom, label))
            rows.append(row(f"X-P-{loom}", "待处理", loom, None))
        rows[0]["fault"] = None  # 监督组里混入无真值样片
        with self.assertRaises(PlanningError) as caught:
            plan_registrations([("X", rows)])
        self.assertIn("missing_label", types(caught.exception.diagnostics))

    def test_exact_duplicate_rows_count_once(self):
        _, rows_a = balanced_registration("A", "A")
        _, rows_b = balanced_registration("B", "B")
        overlap = rows_a[:10]
        rows_b.extend({**r} for r in overlap)
        plan = plan_registrations([("A", rows_a), ("B", rows_b)])
        self.assertEqual(len(plan["merged_rows"]), len(rows_a) + len(rows_b) - len(overlap))


if __name__ == "__main__":
    unittest.main()
