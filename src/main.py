from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.config import get_settings
from src.database import make_engine
from src.routers import system


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = make_engine(get_settings().database_url)
    app.state.engine = engine
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(
    title="Common-Adv · CIFAR-10 UAP",
    description=(
        "Пилот на ResNet-18 и DenseNet-121. Метрики указаны в долях. "
        "Для импорта и удаления нажмите Authorize и введите логин и пароль исследователя."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(system.router)
