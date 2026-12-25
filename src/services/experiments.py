from math import isclose
from typing import Literal

import yaml
from pydantic import BaseModel, Field, NonNegativeFloat, NonNegativeInt, PositiveInt
from sqlalchemy import case, literal, select
from sqlalchemy.orm import Session

from src.config import ROOT
from src.database.models import Experiment, Measurement
from src.schemas import Comparison, Method, Metric, ModelName, Parameters, Scores


class Dataset(BaseModel):
    name: Literal["cifar10"]
    version: str = "CIFAR-10/python/test_batch"


class Attack(BaseModel):
    name: Method
    params: Parameters


class RunConfig(BaseModel):
    experiment_name: str = Field(min_length=1, max_length=240)
    seed: NonNegativeInt
    dataset: Dataset
    surrogate: ModelName
    attack: Attack


class RunMetrics(BaseModel):
    model_config = {"allow_inf_nan": False}
    experiment_name: str
    attack: Method
    surrogate: ModelName
    training_examples: NonNegativeInt
    test_examples: PositiveInt
    delta_l2: NonNegativeFloat
    delta_linf: NonNegativeFloat
    models: dict[ModelName, Scores] = Field(min_length=1)


def parse_run(path: str, config: bytes, metrics: bytes) -> Experiment:
    cfg = RunConfig.model_validate(yaml.safe_load(config))
    run = RunMetrics.model_validate_json(metrics)
    if (cfg.experiment_name, cfg.surrogate, cfg.attack.name) != (
        run.experiment_name,
        run.surrogate,
        run.attack,
    ):
        raise ValueError("Run metadata mismatch")
    targeted = run.attack == "targeted_spgd"
    if targeted != (cfg.attack.params.target_class is not None):
        raise ValueError("Inconsistent target class")
    rows = []
    for model, scores in run.models.items():
        rate = scores.targeted_asr if targeted else scores.fooling_rate
        if (
            rate is None
            or (scores.targeted_asr is not None and scores.fooling_rate is not None)
            or scores.eligible_examples > run.test_examples
            or scores.successful_examples > scores.eligible_examples
            or not isclose(
                rate, scores.successful_examples / scores.eligible_examples, abs_tol=1e-6
            )
        ):
            raise ValueError("Inconsistent success metric")
        rows.append(Measurement(model=model, **scores.model_dump()))
    return Experiment(
        name=run.experiment_name,
        experiment_path=path,
        method=run.attack,
        surrogate=run.surrogate,
        status="completed",
        dataset_version=cfg.dataset.version,
        training_examples=run.training_examples,
        test_examples=run.test_examples,
        seed=cfg.seed,
        parameters=cfg.attack.params.model_dump(mode="json", exclude_none=True),
        delta_l2=run.delta_l2,
        delta_linf=run.delta_linf,
        metrics=rows,
    )


def seed_demo(session: Session) -> None:
    if session.scalar(select(Experiment.id).limit(1)) is not None:
        return
    root = ROOT / "demo"
    for metrics in sorted(root.glob("experiments/*/*/metrics.json")):
        path = metrics.parent.relative_to(root).as_posix()
        session.add(
            parse_run(path, metrics.with_name("config.yaml").read_bytes(), metrics.read_bytes())
        )
    session.commit()


def compare(
    session: Session, metric: Metric, model: ModelName | None, method: Method | None
) -> list[Comparison]:
    value = getattr(Measurement, metric)
    query = (
        select(
            Experiment.id.label("experiment_id"),
            Experiment.method,
            Measurement.model,
            case((Experiment.method == "deepfool_uap", "L2"), else_="Linf").label("norm"),
            Experiment.parameters["epsilon"].as_float().label("epsilon"),
            literal(metric).label("metric"),
            value.label("value"),
        )
        .join(Measurement, Experiment.id == Measurement.experiment_id)
        .where(value.is_not(None))
        .order_by(value.desc(), Experiment.id, Measurement.model)
    )
    if model is not None:
        query = query.where(Measurement.model == model)
    if method is not None:
        query = query.where(Experiment.method == method)
    return [Comparison.model_validate(row) for row in session.execute(query).mappings()]
