from fastapi import APIRouter

from src.database import SessionDep
from src.schemas import Comparison, Method, Metric, ModelName
from src.services import experiments

router = APIRouter(tags=["Модели"])


@router.get("/models/compare", summary="Сравнить методы и модели по одной метрике")
def compare(
    session: SessionDep,
    metric: Metric = "fooling_rate",
    model: ModelName | None = None,
    method: Method | None = None,
) -> list[Comparison]:
    """По убыванию значения (доля от 0 до 1). Несовместимые метрики не включаются."""
    return experiments.compare(session, metric, model, method)
