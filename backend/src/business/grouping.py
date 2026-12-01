"""多登记评估的布卷分组与三边校验。

同一份试织样片可能散落在多份历史登记（Dataset）中。提交评估时：

1. 先在登记维度做并查集：两份登记共享同号 ``sample_id`` 即串接，传递
   闭包内被共享的样片归为同一个布卷；只在一份登记内出现的样片各自独立。
2. 同号样片在不同登记里只保留一条，测值、标签、用途或织机冲突则整单退回。
3. 布卷组的用途以登记中声明的 ``split`` 为准，整组只能落在训练、校准、
   留出中的一边；待处理组不参与监督三边。
4. 每台织机的三边都必须同时具备至少 5 条正例与 5 条负例，否则报告缺口、
   不产出评估结果。

规划只依赖登记内容，内部全部做稳定排序，与提交时登记的排列顺序无关：
同一组登记调换顺序重跑，布卷分组与三边归属完全一致。
"""

from dataclasses import dataclass, field

# 监督学习的三边与每边最少的正/负例数（沿用单登记算法的既有口径）。
SUPERVISED_SPLITS = ("训练", "校准", "留出")
PENDING_SPLIT = "待处理"
MIN_PER_SIDE = 5
MEASURE_KEYS = ("tension", "opening", "repeat", "loom", "fault", "split")


class PlanningError(ValueError):
    """规划无法成立，diagnostics 携带面向操作员的中文诊断。"""

    def __init__(self, diagnostics):
        super().__init__("；".join(diagnostic["message"] for diagnostic in diagnostics))
        self.diagnostics = diagnostics


@dataclass
class Group:
    group_id: str
    sample_ids: list = field(default_factory=list)
    looms: set = field(default_factory=set)
    splits: set = field(default_factory=set)
    registrations: set = field(default_factory=set)
    rows: list = field(default_factory=list)

    @property
    def kind(self):
        return "待处理" if self.splits == {PENDING_SPLIT} else "监督"

    @property
    def positive(self):
        return sum(1 for row in self.rows if row["fault"] == 1)

    @property
    def negative(self):
        return sum(1 for row in self.rows if row["fault"] == 0)

    def as_dict(self):
        return {
            "group_id": self.group_id,
            "sample_ids": sorted(self.sample_ids),
            "loom": next(iter(self.looms)) if len(self.looms) == 1 else None,
            "kind": self.kind,
            "split": next(iter(self.splits)) if len(self.splits) == 1 else None,
            "registrations": sorted(self.registrations),
            "rows": len(self.rows),
            "positive": self.positive,
            "negative": self.negative,
        }


def _union(parents, a, b):
    def root(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    ra, rb = root(a), root(b)
    if ra != rb:
        # 取较小编号做根，保证分组结果稳定、与输入顺序无关。
        if ra < rb:
            parents[rb] = ra
        else:
            parents[ra] = rb


def build_groups(entries):
    """把 (registration_id, row) 条目聚成布卷组，并做硬冲突校验。

    布卷 = 样片的传递闭包：当两份登记共享同号样片时它们串接，传递闭包
    内的样片属于同一布卷；只在一份登记内出现的样片各自独立成卷。
    冲突会被全部收集后一次性抛出，方便操作员一次修齐。
    """
    sample_regs = {}
    order = []

    for registration_id, row in entries:
        sample = row["sample_id"]
        if sample not in sample_regs:
            sample_regs[sample] = []
            order.append(sample)
        sample_regs[sample].append((registration_id, row))

    # 第一层：登记并查集，凡共享同号样片的两份登记并入同一分量。
    reg_parents = {}
    for registration_id, _ in entries:
        reg_parents.setdefault(registration_id, registration_id)
    for occurrences in sample_regs.values():
        first_reg = occurrences[0][0]
        for registration_id, _ in occurrences[1:]:
            _union(reg_parents, first_reg, registration_id)

    def reg_root(reg):
        while reg_parents[reg] != reg:
            reg_parents[reg] = reg_parents[reg_parents[reg]]
            reg = reg_parents[reg]
        return reg

    # 第二层：布卷成员只含被多份登记共享的样片。多登记分量内的共享样片
    # 串成同一布卷；未被任何其他登记复用的样片即便位于该分量，也仍是
    # 独立布卷；单登记分量内每条样片同样各自独立。
    reg_members = {}
    for reg in reg_parents:
        reg_members.setdefault(reg_root(reg), set()).add(reg)

    buckets = {}

    def put(sample, key):
        buckets.setdefault(key, []).append(sample)

    for sample in order:
        component = reg_root(sample_regs[sample][0][0])
        shared = len({reg for reg, _ in sample_regs[sample]}) >= 2
        if shared and len(reg_members[component]) >= 2:
            put(sample, f"roll:{component}")
        else:
            put(sample, f"single:{sample}")

    conflicts = []
    groups = []
    # 稳定且与登记顺序无关的组号：按组内最小样片编号排序。
    for index, key in enumerate(sorted(buckets, key=lambda node: min(buckets[node])), start=1):
        group = Group(group_id=f"G{index:03d}")
        for sample in sorted(buckets[key]):
            group.sample_ids.append(sample)
            baseline = None
            for registration_id, row in sample_regs[sample]:
                group.registrations.add(registration_id)
                if baseline is None:
                    baseline = row
                    group.rows.append({**row, "_group": group.group_id})
                    continue
                mismatched = [name for name in MEASURE_KEYS if row[name] != baseline[name]]
                if mismatched:
                    conflicts.append({
                        "type": "sample_conflict",
                        "group_id": group.group_id,
                        "sample_id": sample,
                        "registrations": sorted({registration_id, sample_regs[sample][0][0]}),
                        "fields": mismatched,
                        "message": f"样片 {sample} 在登记 {registration_id} 与 {sample_regs[sample][0][0]} 间 "
                                   f"{'/'.join(mismatched)} 不一致，同号样片测值或标签冲突，评估退回。",
                    })
        for row in group.rows:
            group.looms.add(row["loom"])
            group.splits.add(row["split"])
        if len(group.looms) > 1:
            conflicts.append({
                "type": "cross_loom_group",
                "group_id": group.group_id,
                "sample_ids": group.sample_ids,
                "looms": sorted(group.looms),
                "message": f"布卷 {group.group_id}（样片 {', '.join(group.sample_ids)}）跨织机 "
                           f"{'/'.join(sorted(group.looms))}，整组无法归到同一织台，评估退回。",
            })
        if len(group.splits) > 1:
            conflicts.append({
                "type": "mixed_split_group",
                "group_id": group.group_id,
                "sample_ids": group.sample_ids,
                "splits": sorted(group.splits),
                "message": f"布卷 {group.group_id} 同时落在 {'/'.join(sorted(group.splits))}，"
                           "整组用途无法统一，评估退回。",
            })
        groups.append(group)

    if conflicts:
        raise PlanningError(conflicts)
    return groups


def validate_balance(groups):
    """按织机核对三边正负例与待处理样，返回 (loom_counts, diagnostics)。"""
    looms = sorted({loom for group in groups for loom in group.looms})
    counts = {
        loom: {split: {"positive": 0, "negative": 0} for split in SUPERVISED_SPLITS}
        for loom in looms
    }
    diagnostics = []
    stuck_groups = []

    for group in groups:
        if group.kind != "监督":
            continue
        split = next(iter(group.splits))
        loom = next(iter(group.looms))
        unlabeled = [row["sample_id"] for row in group.rows if row["fault"] not in (0, 1)]
        if unlabeled:
            diagnostics.append({
                "type": "missing_label",
                "group_id": group.group_id,
                "sample_ids": unlabeled,
                "message": f"布卷 {group.group_id} 位于{split}但样片 {', '.join(unlabeled)} 缺少错综真值。",
            })
            stuck_groups.append(group.group_id)
            continue
        counts[loom][split]["positive"] += group.positive
        counts[loom][split]["negative"] += group.negative

    for loom in looms:
        for split in SUPERVISED_SPLITS:
            for label, label_name in (("positive", "正例"), ("negative", "负例")):
                have = counts[loom][split][label]
                if have < MIN_PER_SIDE:
                    diagnostics.append({
                        "type": "split_shortage",
                        "loom": loom,
                        "split": split,
                        "label": label,
                        "have": have,
                        "needed": MIN_PER_SIDE,
                        "stuck_groups": stuck_groups,
                        "message": f"织机 {loom} 的{split}边只有 {have} 条{label_name}，"
                                   f"至少需要 {MIN_PER_SIDE} 条；请补该类样片或调整卡住的布卷。",
                    })

    pending_looms = {next(iter(group.looms)) for group in groups if group.kind == "待处理"}
    if not pending_looms:
        diagnostics.append({
            "type": "pending_shortage",
            "looms": looms,
            "message": "缺少无真值的待处理样片，无法生成复穿建议。",
        })
    return counts, diagnostics


def plan_registrations(registrations):
    """登记列表 [(dataset_id, rows), ...] -> 评估规划。

    顺序无关：内部按登记 ID 与样片编号做稳定排序，同一组登记调换顺序
    结果一致。规划失败时抛 :class:`PlanningError`，调用方不得据此产出
    评估结果。
    """
    entries = sorted(
        ((dataset_id, row) for dataset_id, rows in registrations for row in rows),
        key=lambda item: (item[0], item[1]["sample_id"]),
    )
    groups = build_groups(entries)
    loom_counts, diagnostics = validate_balance(groups)
    if diagnostics:
        raise PlanningError(diagnostics)

    merged_rows = []
    group_views = []
    for group in groups:
        split = next(iter(group.splits))
        for row in group.rows:
            merged_rows.append({**row, "split": split, "_group": group.group_id})
        view = group.as_dict()
        view["split"] = split
        group_views.append(view)

    return {
        "merged_rows": merged_rows,
        "groups": group_views,
        "loom_counts": loom_counts,
        "looms": sorted({row["loom"] for row in merged_rows}),
    }
