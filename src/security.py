from datetime import datetime, timedelta, timezone
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from src.config import Settings, get_settings
from src.schemas import Token

SettingsDep = Annotated[Settings, Depends(get_settings)]
oauth = OAuth2PasswordBearer(tokenUrl="auth/token", description="Учётная запись исследователя")


def unauthorized() -> HTTPException:
    return HTTPException(
        401, "Неверные данные входа или токен", headers={"WWW-Authenticate": "Bearer"}
    )


def issue_token(form: OAuth2PasswordRequestForm, settings: Settings) -> Token:
    user_ok = compare_digest(form.username.encode(), settings.api_username.encode())
    password_ok = compare_digest(
        form.password.encode(), settings.api_password.get_secret_value().encode()
    )
    if not (user_ok and password_ok):
        raise unauthorized()
    now = datetime.now(timezone.utc)
    encoded = jwt.encode(
        {"sub": settings.api_username, "iat": now, "exp": now + timedelta(minutes=30)},
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    return Token(access_token=encoded)


def require_researcher(token: Annotated[str, Depends(oauth)], settings: SettingsDep) -> None:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            options={"require": ["sub", "exp", "iat"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized() from exc
    if payload["sub"] != settings.api_username:
        raise HTTPException(403, "Нет доступа к запуску экспериментов")
