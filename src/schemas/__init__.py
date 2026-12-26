from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

ModelName = Literal["resnet18_10", "densenet121_10"]
Method = Literal["random_uap", "deepfool_uap", "fff", "sga", "spgd", "targeted_spgd"]
Metric = Literal["clean_accuracy", "adversarial_accuracy", "fooling_rate", "targeted_asr"]
Rate = Annotated[float, Field(ge=0, le=1)]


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


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    epsilon: float = Field(gt=0, allow_inf_nan=False)
    epochs: int | None = None
    step_size: float | None = None
    beta: float | None = None
    inner_epochs: int | None = None
    microbatch_size: int | None = None
    passes: int | None = None
    deepfool_steps: int | None = None
    overshoot: float | None = None
    iterations: int | None = None
    learning_rate: float | None = None
    input_shape: tuple[int, int, int] | None = None
    seed: int | None = None
    target_class: int | None = None


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_path: str = Field(
        max_length=400,
        pattern=r"^experiments/([a-zA-Z0-9_-][a-zA-Z0-9_.-]*/)*[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$",
        examples=["experiments/pilot_5000/sga"],
        description="Каталог запуска относительно префикса хранилища",
    )


class ModelInfo(BaseModel):
    name: ModelName
    artifact: str
    available: bool


class ExperimentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    status: Literal["completed"]
    method: Method
    surrogate: ModelName
    dataset_version: str
    training_examples: int
    test_examples: int
    seed: int
    parameters: Parameters
    experiment_path: str


class Scores(BaseModel):
    clean_accuracy: Rate
    adversarial_accuracy: Rate
    eligible_examples: PositiveInt
    successful_examples: int = Field(ge=0)
    fooling_rate: Rate | None = None
    targeted_asr: Rate | None = None


class MeasurementOut(Scores):
    model_config = ConfigDict(from_attributes=True)
    model: ModelName


class Results(BaseModel):
    experiment_id: int
    delta_l2: float
    delta_linf: float
    models: list[MeasurementOut]


class Comparison(BaseModel):
    experiment_id: int
    method: Method
    model: ModelName
    norm: Literal["L2", "Linf"]
    epsilon: float = Field(gt=0, allow_inf_nan=False)
    metric: Metric
    value: Rate


class Prediction(BaseModel):
    class_id: int
    label: str
    probability: Rate


class ForwardOut(BaseModel):
    model: ModelName
    clean: Prediction
    perturbed: Prediction | None = None
