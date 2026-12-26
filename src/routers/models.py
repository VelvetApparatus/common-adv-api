from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, UploadFile
from PIL import Image

from src.database import SessionDep
from src.routers.experiments import find_experiment
from src.schemas import Comparison, Error, ForwardOut, Method, Metric, ModelInfo, ModelName
from src.services import experiments, inference
from src.services.storage import StorageDep, StorageError

router = APIRouter(tags=["Модели"])


@router.get(
    "/models", summary="Наличие ONNX-моделей в хранилище", responses={503: {"model": Error}}
)
def models(storage: StorageDep) -> list[ModelInfo]:
    try:
        return [
            ModelInfo(name=name, artifact=key, available=storage.exists(key))
            for name, key in inference.MODELS.items()
        ]
    except StorageError as exc:
        raise HTTPException(503, "Хранилище недоступно") from exc


@router.get("/models/compare", summary="Сравнить методы и модели по одной метрике")
def compare(
    session: SessionDep,
    metric: Metric = "fooling_rate",
    model: ModelName | None = None,
    method: Method | None = None,
) -> list[Comparison]:
    """По убыванию значения (доля от 0 до 1). Несовместимые метрики не включаются."""
    return experiments.compare(session, metric, model, method)


@router.post(
    "/forward",
    summary="Классифицировать PNG/JPEG 32×32 на CPU",
    responses={code: {"model": Error} for code in (400, 404, 413, 503)},
    response_model_exclude_none=True,
)
def forward(
    session: SessionDep,
    storage: StorageDep,
    image: UploadFile,
    model: Annotated[ModelName, Form()],
    experiment_id: Annotated[int | None, Form(gt=0)] = None,
) -> ForwardOut:
    """Если указан experiment_id, вернётся также предсказание после применения его δ.
    Максимум 1 МиБ. Если веса не подключены, возвращает 503."""
    data = image.file.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise HTTPException(413, "Размер изображения больше 1 МиБ")
    try:
        rgb = inference.read_image(data)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Ожидается PNG или JPEG размером 32×32") from exc
    path = find_experiment(session, experiment_id).experiment_path if experiment_id else None
    try:
        return inference.predict(storage, rgb, model, path)
    except StorageError as exc:
        raise HTTPException(503, "Модель или возмущение недоступны либо несовместимы") from exc
