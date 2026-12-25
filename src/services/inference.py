from src.schemas import ModelName

MODELS: dict[ModelName, str] = {
    "resnet18_10": "models/resnet18.onnx",
    "densenet121_10": "models/densenet121.onnx",
}
