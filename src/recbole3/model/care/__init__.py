from recbole3.model.care.config import CAREConfig
from recbole3.model.care.data import (
    CAREEvalCollator,
    CAREModelDataset,
    CARETigerEvalCollator,
    CARETigerTrainCollator,
    CARETokenCodec,
    CARETrainCollator,
)
from recbole3.model.care.trainer import CARETrainer, CARETrainerConfig


def __getattr__(name: str):
    if name == "CAREModel":
        from recbole3.model.care.model import CAREModel

        return CAREModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CAREConfig",
    "CAREEvalCollator",
    "CAREModel",
    "CAREModelDataset",
    "CARETigerEvalCollator",
    "CARETigerTrainCollator",
    "CARETokenCodec",
    "CARETrainCollator",
    "CARETrainer",
    "CARETrainerConfig",
]