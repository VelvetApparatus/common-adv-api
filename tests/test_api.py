from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from secrets import token_hex
from time import time

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image

from src.config import ROOT, get_settings
from src.main import app
from src.services.storage import get_storage


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.sqlite3")
    monkeypatch.setenv("JWT_SECRET", token_hex(32))
    monkeypatch.setenv("API_USERNAME", "researcher")
    monkeypatch.setenv("API_PASSWORD", token_hex(16))
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("SEED_DEMO", "true")
    get_settings.cache_clear()
    get_storage.cache_clear()
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    with TestClient(app) as test_client:
        yield test_client
    get_settings.cache_clear()
    get_storage.cache_clear()


@pytest.fixture
def auth(client: TestClient) -> dict[str, str]:
    settings = get_settings()
    result = client.post(
        "/auth/token",
        data={
            "username": settings.api_username,
            "password": settings.api_password.get_secret_value(),
        },
    )
    assert result.status_code == 200
    return {"Authorization": "Bearer " + result.json()["access_token"]}


def test_info_health_docs(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["dataset"] == "CIFAR-10"
    assert not any(m["available"] for m in client.get("/models").json())
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert paths["/experiments/import"]["post"]["security"]


def test_pilot_and_comparison(client: TestClient) -> None:
    assert len(client.get("/experiments").json()) == 6
    run = client.get("/experiments?method=sga").json()[0]
    assert run["parameters"]["epochs"] == 5
    assert run["training_examples"] == 5000
    rows = client.get(f"/experiments/{run['id']}/metrics").json()["models"]
    assert len(rows) == 2
    comparison = client.get("/models/compare?model=densenet121_10&metric=fooling_rate").json()
    assert len(comparison) == 5
    assert comparison[0]["experiment_id"] == run["id"]
    assert comparison[0]["value"] == pytest.approx(2850 / 9406)
    targeted = client.get("/models/compare?metric=targeted_asr").json()
    assert len(targeted) == 2
    assert {row["method"] for row in targeted} == {"targeted_spgd"}


def test_validation(client: TestClient, auth: dict[str, str]) -> None:
    assert client.get("/models/compare?metric=unknown").status_code == 422
    assert client.get("/experiments/999/metrics").status_code == 404
    invalid = {"experiment_path": "experiments/../outside"}
    assert client.post("/experiments/import", json=invalid, headers=auth).status_code == 422
    assert (
        client.post(
            "/experiments/import", json={"experiment_path": "experiments/not-found"}, headers=auth
        ).status_code
        == 404
    )


def test_authentication(client: TestClient) -> None:
    wrong = {"username": "researcher", "password": "wrong"}
    assert client.post("/auth/token", data=wrong).status_code == 401
    assert (
        client.post("/experiments/import", json={"experiment_path": "experiments/demo"}).status_code
        == 401
    )
    headers = {"Authorization": "Bearer invalid"}
    assert (
        client.post(
            "/experiments/import", headers=headers, json={"experiment_path": "experiments/demo"}
        ).status_code
        == 401
    )


@pytest.mark.parametrize(("user", "ttl", "code"), [("researcher", -1, 401), ("guest", 60, 403)])
def test_expiry_and_permissions(client: TestClient, user: str, ttl: int, code: int) -> None:
    token = jwt.encode(
        {"sub": user, "iat": int(time()) - 100, "exp": int(time()) + ttl},
        get_settings().jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    response = client.post(
        "/experiments/import",
        json={"experiment_path": "experiments/demo"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == code


def test_forward_validation_and_missing_weights(client: TestClient) -> None:
    data = {"model": "resnet18_10"}
    invalid = client.post("/forward", data=data, files={"image": ("x.png", b"invalid")})
    assert invalid.status_code == 400
    image = BytesIO()
    Image.new("RGB", (32, 32)).save(image, format="PNG")
    files = {"image": ("sample.png", image.getvalue(), "image/png")}
    assert client.post("/forward", data=data, files=files).status_code == 503
    assert client.post("/forward", data={"model": "bad"}, files=files).status_code == 422


def test_delete_and_reimport(client: TestClient, auth: dict[str, str]) -> None:
    run = client.get("/experiments?method=sga").json()[0]
    endpoint = f"/experiments/{run['id']}"
    request = {"experiment_path": run["experiment_path"]}
    assert client.get(endpoint).json() == run
    assert client.delete(endpoint).status_code == 401
    assert client.post("/experiments/import", json=request, headers=auth).status_code == 409
    assert client.delete(endpoint, headers=auth).status_code == 204
    assert client.get(endpoint + "/metrics").status_code == 404
    response = client.post("/experiments/import", json=request, headers=auth)
    assert response.status_code == 201
    new_id = response.json()["id"]
    assert len(client.get(f"/experiments/{new_id}/metrics").json()["models"]) == 2
    assert len(client.get("/experiments").json()) == 6


def test_invalid_import_is_atomic(client: TestClient, auth: dict[str, str], tmp_path: Path) -> None:
    folder = tmp_path / "experiments/broken"
    folder.mkdir(parents=True)
    pilot = ROOT / "demo/experiments/pilot_5000"
    (folder / "config.yaml").write_bytes((pilot / "sga/config.yaml").read_bytes())
    (folder / "metrics.json").write_bytes((pilot / "spgd/metrics.json").read_bytes())
    response = client.post(
        "/experiments/import", json={"experiment_path": "experiments/broken"}, headers=auth
    )
    assert response.status_code == 400
    assert len(client.get("/experiments").json()) == 6


def test_forward_applies_delta(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    import numpy as np

    from src.services import inference

    run = client.get("/experiments?method=sga").json()[0]
    folder = tmp_path / run["experiment_path"]
    folder.mkdir(parents=True)
    np.save(folder / "perturbation.npy", np.full((1, 3, 32, 32), 0.1, dtype=np.float32))
    model = Mock()
    model.get_inputs.return_value = [Mock()]
    model.get_inputs.return_value[0].name = "images"
    model.run.return_value = [np.eye(10)[[3, 5]]]
    monkeypatch.setattr(inference, "classifier", lambda store, name: model)
    stream = BytesIO()
    Image.new("RGB", (32, 32)).save(stream, format="PNG")
    response = client.post(
        "/forward",
        data={"model": "resnet18_10", "experiment_id": str(run["id"])},
        files={"image": ("cat.png", stream.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    batch = model.run.call_args.args[1]["images"]
    np.testing.assert_allclose(batch[0], 0)
    np.testing.assert_allclose(batch[1], 0.1)
    assert response.json()["clean"]["label"] == "cat"
    assert response.json()["perturbed"]["label"] == "dog"
