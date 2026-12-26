from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from src.database import SessionDep
from src.database.models import Experiment
from src.schemas import Error, Health, Info, Token
from src.security import SettingsDep, issue_token
from src.services.inference import MODELS

router = APIRouter(tags=["Сервис"])


@router.get("/info", summary="Описание исследования")
def info(settings: SettingsDep) -> Info:
    return Info(
        description="Эффективность и переносимость универсальных состязательных возмущений (UAP) между архитектурами.",
        dataset="CIFAR-10",
        models=list(MODELS),
        storage=settings.storage_backend,
    )


@router.get("/health", summary="Доступность БД и схемы каталога", responses={503: {"model": Error}})
def health(session: SessionDep) -> Health:
    try:
        session.scalar(select(Experiment.id).limit(1))
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База недоступна") from exc
    return Health(status="ok")


@router.post("/auth/token", summary="Получить JWT на 30 минут", responses={401: {"model": Error}})
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], settings: SettingsDep) -> Token:
    return issue_token(form, settings)
