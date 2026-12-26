from __future__ import annotations

from sqlalchemy import JSON, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    experiment_path: Mapped[str] = mapped_column(unique=True)
    method: Mapped[str]
    surrogate: Mapped[str]
    dataset_version: Mapped[str]
    status: Mapped[str]
    training_examples: Mapped[int]
    test_examples: Mapped[int]
    seed: Mapped[int]
    parameters: Mapped[dict[str, object]] = mapped_column(JSON)
    delta_l2: Mapped[float]
    delta_linf: Mapped[float]
    metrics: Mapped[list[Measurement]] = relationship(
        cascade="all, delete-orphan", order_by="Measurement.model"
    )


class Measurement(Base):
    __tablename__ = "measurements"

    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"), primary_key=True)
    model: Mapped[str] = mapped_column(primary_key=True)
    clean_accuracy: Mapped[float]
    adversarial_accuracy: Mapped[float]
    eligible_examples: Mapped[int]
    successful_examples: Mapped[int]
    fooling_rate: Mapped[float | None]
    targeted_asr: Mapped[float | None]
