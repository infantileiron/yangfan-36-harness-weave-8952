from datetime import datetime

from sqlalchemy import JSON, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, new_id, utcnow


class Evaluation(Base):
    """多登记评估单。

    ``fingerprint`` 只由登记 ID 的集合决定（排序后哈希），因此同一组登记
    调换顺序重跑会命中同一张评估单，不会新增。
    """

    __tablename__ = "evaluations"
    __table_args__ = (UniqueConstraint("fingerprint", name="one_sheet_per_registration_set"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    fingerprint: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(120))
    dataset_ids: Mapped[list] = mapped_column(JSON)
    groups: Mapped[list] = mapped_column(JSON)
    loom_counts: Mapped[list] = mapped_column(JSON)
    merged_rows: Mapped[list] = mapped_column(JSON)
    author: Mapped[str] = mapped_column(String(160))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
