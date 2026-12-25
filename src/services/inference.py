from functools import lru_cache
from io import BytesIO

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.schemas import ForwardOut, ModelName, Prediction
from src.services.storage import Storage, StorageError

MODELS: dict[ModelName, str] = {
    "resnet18_10": "models/resnet18.onnx",
    "densenet121_10": "models/densenet121.onnx",
}
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def read_image(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
        if image.size != (32, 32):
            raise ValueError("Expected 32x32 pixels")
        return image.convert("RGB")


@lru_cache(maxsize=2)
def classifier(store: Storage, model: ModelName) -> ort.InferenceSession:
    data = store.read(MODELS[model], limit=96 * 1024 * 1024)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])


def predict(store: Storage, image: Image.Image, model: ModelName, path: str | None) -> ForwardOut:
    batch = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    if path:
        raw = store.read(f"{path}/perturbation.npy")
        try:
            delta = np.load(BytesIO(raw), allow_pickle=False)
        except (ValueError, OSError, EOFError) as exc:
            raise StorageError("Invalid perturbation") from exc
        if (
            not isinstance(delta, np.ndarray)
            or delta.shape != batch.shape
            or delta.dtype != np.float32
            or not np.isfinite(delta).all()
        ):
            raise StorageError("Expected a finite float32 [1,3,32,32] perturbation")
        batch = np.concatenate((batch, np.clip(batch + delta, 0, 1)))
    try:
        session = classifier(store, model)
        logits = session.run(None, {session.get_inputs()[0].name: batch})[0]
    except Exception as exc:
        # ONNX Runtime exposes several unrelated native exception classes.
        raise StorageError("Unable to run ONNX model") from exc
    if logits.shape != (len(batch), 10) or not np.isfinite(logits).all():
        raise StorageError("Expected ten finite class logits per image")
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    predictions = []
    for row in exp / exp.sum(axis=1, keepdims=True):
        i = int(row.argmax())
        predictions.append(Prediction(class_id=i, label=CLASSES[i], probability=float(row[i])))
    return ForwardOut(model=model, clean=predictions[0], perturbed=predictions[1] if path else None)
