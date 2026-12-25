import yaml
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.database import SessionDep
from src.database.models import Experiment
from src.schemas import Error, ExperimentOut, ImportRequest, MeasurementOut, Method, Results
from src.security import require_researcher
from src.services.experiments import parse_run
from src.services.storage import MissingArtifact, StorageDep, StorageError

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


@router.post(
    "/import",
    status_code=201,
    dependencies=[Depends(require_researcher)],
    responses={code: {"model": Error} for code in (400, 401, 403, 404, 409, 503)},
    summary="Импорт завершённого эксперимента",
    response_model_exclude_none=True,
)
def import_run(request: ImportRequest, session: SessionDep, storage: StorageDep) -> ExperimentOut:
    """JWT. Загрузить config.yaml и metrics.json по ключу каталога. Обучение не запускается."""
    path = request.experiment_path
    try:
        run = parse_run(
            path, storage.read(f"{path}/config.yaml"), storage.read(f"{path}/metrics.json")
        )
    except MissingArtifact as exc:
        raise HTTPException(404, "Не найден config.yaml или metrics.json") from exc
    except StorageError as exc:
        raise HTTPException(503, "Не удалось прочитать артефакты") from exc
    except (ValueError, yaml.YAMLError) as exc:
        raise HTTPException(400, "Некорректная конфигурация или несовместимые метрики") from exc
    session.add(run)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(409, "Имя или путь эксперимента уже зарегистрированы") from exc
    return ExperimentOut.model_validate(run)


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


@router.delete(
    "/{experiment_id}",
    status_code=204,
    dependencies=[Depends(require_researcher)],
    responses={code: {"model": Error} for code in (401, 403, 404)},
    summary="Удалить запись из БД",
)
def delete_run(session: SessionDep, experiment_id: int) -> None:
    """JWT. Удаляет запись и её метрики, не затрагивая файлы хранилища."""
    session.delete(find_experiment(session, experiment_id))
    session.commit()
