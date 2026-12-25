"""Read-only access to artifacts. Object keys come from constrained paths, never URLs."""

from functools import lru_cache
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends
from minio import Minio
from minio.error import MinioException, S3Error
from urllib3 import PoolManager, Timeout
from urllib3.exceptions import HTTPError

from src.config import ROOT, Settings, get_settings


class StorageError(Exception):
    """The configured backend is unavailable."""


class MissingArtifact(StorageError):
    pass


class Storage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client: Minio | None = None
        if settings.storage_backend == "minio":
            host = settings.minio_host
            url = urlsplit(host if "://" in host else f"//{host}")
            if url.path not in ("", "/") or url.scheme not in ("", "http", "https"):
                raise ValueError("MINIO_HOST must be an S3 endpoint without a path")
            self.client = Minio(
                url.netloc,
                access_key=settings.minio_access_key.get_secret_value(),
                secret_key=settings.minio_secret_key.get_secret_value(),
                secure=url.scheme == "https" if url.scheme else settings.minio_secure,
                http_client=PoolManager(timeout=Timeout(connect=3, read=20), retries=False),
            )

    def _read(self, key: str, limit: int) -> bytes:
        if self.client is None:
            root = self.settings.artifacts_dir.resolve()
            path = (root / key).resolve()
            if not path.is_relative_to(root):
                raise MissingArtifact(key)
            if not path.exists() and self.settings.seed_demo:
                path = ROOT / "demo" / key
            if limit == 0:
                path.stat()
                return b""
            with path.open("rb") as stream:
                return stream.read(limit + 1)
        prefix = self.settings.minio_prefix.strip("/")
        obj = f"{prefix}/{key}" if prefix else key
        bucket = self.settings.minio_bucket
        if limit == 0:
            self.client.stat_object(bucket, obj)
            return b""
        response = self.client.get_object(bucket, obj)
        try:
            return response.read(limit + 1)
        finally:
            response.close()
            response.release_conn()

    def read(self, key: str, limit: int = 1024 * 1024) -> bytes:
        try:
            data = self._read(key, limit)
        except FileNotFoundError as exc:
            raise MissingArtifact(key) from exc
        except S3Error as exc:
            if exc.code in {"NoSuchKey", "NoSuchObject", "NotFound"}:
                raise MissingArtifact(key) from exc
            raise StorageError(key) from exc
        except (OSError, HTTPError, MinioException) as exc:
            raise StorageError(key) from exc
        if len(data) > limit:
            raise StorageError("Artifact exceeds size limit")
        return data

    def exists(self, key: str) -> bool:
        try:
            self.read(key, 0)
        except MissingArtifact:
            return False
        return True


@lru_cache(maxsize=1)
def get_storage() -> Storage:
    return Storage(get_settings())


StorageDep = Annotated[Storage, Depends(get_storage)]
