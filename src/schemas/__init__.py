from typing import Literal

from pydantic import BaseModel

ModelName = Literal["resnet18_10", "densenet121_10"]


class Info(BaseModel):
    description: str
    dataset: str
    models: list[ModelName]
    storage: Literal["local", "minio"]


class Health(BaseModel):
    status: Literal["ok"]


class Error(BaseModel):
    detail: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
