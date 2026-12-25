from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from src.database import SessionDep
from src.database.models import Experiment
from src.schemas import Error, ExperimentOut, MeasurementOut, Method, Results

router = APIRouter(prefix="/experiments", tags=["Эксперименты"])


def find_experiment(session: SessionDep, experiment_id: int) -> Experiment:
    run = session.get(Experiment, experiment_id)
    if run is None:
        raise HTTPException(404, "Эксперимент не найден")
    return run


@router.get("", summary="Каталог результатов", response_model_exclude_none=True)
def catalog(session: SessionDep, method: Method | None = None) -> list[ExperimentOut]:
    query = select(Experiment).order_by(Experiment.id)
    if method is not None:
        query = query.where(Experiment.method == method)
    return [ExperimentOut.model_validate(row) for row in session.scalars(query)]


@router.get(
    "/{experiment_id}",
    summary="Параметры запуска",
    responses={404: {"model": Error}},
    response_model_exclude_none=True,
)
def detail(session: SessionDep, experiment_id: int) -> ExperimentOut:
    return ExperimentOut.model_validate(find_experiment(session, experiment_id))


@router.get(
    "/{experiment_id}/metrics",
    summary="Метрики моделей на CIFAR-10",
    responses={404: {"model": Error}},
    response_model_exclude_none=True,
)
def metrics(session: SessionDep, experiment_id: int) -> Results:
    run = find_experiment(session, experiment_id)
    return Results(
        experiment_id=run.id,
        delta_l2=run.delta_l2,
        delta_linf=run.delta_linf,
        models=[MeasurementOut.model_validate(row) for row in run.metrics],
    )
