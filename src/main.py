from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.orm import Session

from src.config import get_settings
from src.database import make_engine
from src.routers import experiments, models, system
from src.services.experiments import seed_demo


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = make_engine(get_settings().database_url)
    app.state.engine = engine
    try:
        if get_settings().seed_demo:
            with Session(engine) as session:
                seed_demo(session)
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
app.include_router(experiments.router)
app.include_router(models.router)
