from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from recbole3.model.base import ModelConfig


@dataclass(slots=True)
class R2ecConfig(ModelConfig):
    name: str = "r2ec"
    stage: Literal["prepare", "training", "evaluation", "report"] = "prepare"
    base_model: str | None = None
    resume_checkpoint: str | None = None
    predictions: str | None = None
    trainer_state: str | None = None
    description_order: str | None = None
    history_max_length: int = 20
    cpu_offload: bool = True
    learning_rate: float = 1e-5
    num_train_epochs: int = 3
    early_stopping_patience: int = 3

    def __post_init__(self) -> None:
        if self.stage not in {"prepare", "training", "evaluation", "report"}:
            raise ValueError(f"Unknown R²ec stage {self.stage!r}.")
        if self.stage == "report" and not self.trainer_state:
            raise ValueError("Set model.trainer_state to the saved trainer_state.json.")
        if self.stage == "evaluation" and not self.predictions:
            raise ValueError("Set model.predictions to a full test ranking JSONL file.")
        if self.stage == "training" and not self.base_model:
            raise ValueError("Set model.base_model for R²ec training.")
        if self.history_max_length <= 0:
            raise ValueError("R²ec history_max_length must be positive.")
        if min(self.learning_rate, self.num_train_epochs, self.early_stopping_patience) <= 0:
            raise ValueError("R²ec learning rate, epochs and early stopping patience must be positive.")
