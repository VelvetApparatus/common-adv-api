"""Run offline in the PyTorch research environment, never in the API container."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("research_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    root = args.research_root.resolve()
    sys.path.insert(0, str(root))
    from src.config.models import ModelConfig
    from src.models.api import get_model

    models = args.output / "models"
    models.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    samples = torch.rand(4, 3, 32, 32)
    for name in ("resnet18", "densenet121"):
        weights = root / "data/weights/pretrained" / f"{name}.pt"
        cfg = ModelConfig(name=f"{name}_10", pretrained=True, weights_path=str(weights))
        model = get_model(cfg, device="cpu")
        path = models / f"{name}.onnx"
        torch.onnx.export(
            model,
            samples[:1],
            str(path),
            dynamo=False,
            opset_version=17,
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        )
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for batch in (samples[:1], samples[:2], samples):
            actual = session.run(None, {"images": batch.numpy()})[0]
            expected = model(batch).detach().numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        print(f"{name}: ONNX and PyTorch agree for batches of 1, 2 and 4")

    for path in sorted((root / "results/pilot_5000/runs").glob("*/metrics.json")):
        method = json.loads(path.read_text())["attack"]
        if not method.replace("_", "").isalnum():
            raise ValueError("Invalid method")
        target = args.output / "experiments/pilot_5000" / method
        target.mkdir(parents=True, exist_ok=True)
        tensor = torch.load(
            path.with_name("perturbation.pt"), weights_only=True, map_location="cpu"
        )
        np.save(target / "perturbation.npy", tensor.numpy(), allow_pickle=False)
        for filename in ("config.yaml", "metrics.json"):
            (target / filename).write_bytes(path.with_name(filename).read_bytes())


if __name__ == "__main__":
    main()
