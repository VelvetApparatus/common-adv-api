from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", extra="ignore", hide_input_in_errors=True
    )
    database_url: str = f"sqlite:///{ROOT}/api.sqlite3"


class Settings(DatabaseSettings):
    jwt_secret: SecretStr = Field(min_length=32)
    api_username: str = Field(default="researcher", min_length=1)
    api_password: SecretStr = Field(min_length=12)
    seed_demo: bool = True
    storage_backend: Literal["local", "minio"] = "local"
    artifacts_dir: Path = ROOT / "artifacts"
    minio_host: str = ""
    minio_secure: bool = True
    minio_bucket: str = "model-weights"
    minio_prefix: str = "common-adv"
    minio_access_key: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("MINIO_ACCESS_KEY", "MINIO_PUBLIC_KEY")
    )
    minio_secret_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("MINIO_SECRET_KEY", "MINIO_PRIVATE_KEY"),
    )

    @model_validator(mode="after")
    def require_storage(self) -> Self:
        if self.storage_backend == "minio" and not all(
            (
                self.minio_host,
                self.minio_bucket,
                self.minio_access_key.get_secret_value(),
                self.minio_secret_key.get_secret_value(),
            )
        ):
            raise ValueError("Configure the MinIO endpoint, bucket and credentials")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
