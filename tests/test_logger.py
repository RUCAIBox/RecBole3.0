from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from recbole3.logger import TrainingLogger, _format_scalar, _is_main_process, _is_nested_container
from recbole3.model.base import BaseModel, ModelConfig
from recbole3.trainer import Trainer
from tests.stubs import StubDataset, StubDatasetConfig, StubTrainerConfig, full_eval_config


@dataclasses.dataclass
class _MockConfig:
    name: str = "test_model"
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.1
    use_bias: bool = True


class _MockModel:
    def __init__(self) -> None:
        self.config = _MockConfig()

    def parameters(self):
        return iter([torch.ones(1000, requires_grad=True), torch.ones(2000, requires_grad=False)])


class _MockPreparedData:
    def __init__(self) -> None:
        self.config = _MockConfig(name="test_dataset")

    @property
    def task(self) -> str:
        return "retrieval"

    def get_num_users(self) -> int:
        return 10000

    def get_num_items(self) -> int:
        return 50000

    def get_train_dataset(self):
        return range(400000)

    def get_eval_dataset(self, _split: str):
        return range(10000)


class _LazyInitModel(BaseModel):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.weight: torch.nn.Parameter | None = None

    def ensure_initialized(self, prepared_data) -> None:
        if self.weight is None:
            self.weight = torch.nn.Parameter(torch.ones(int(prepared_data.get_num_items())))

    def build_train_collator(self, prepared_data):
        raise NotImplementedError

    def build_eval_collator(self, prepared_data):
        raise NotImplementedError

    def forward(self, batch):
        raise NotImplementedError

    def compute_loss(self, batch, outputs):
        raise NotImplementedError


def _read_log(log_dir: Path) -> str:
    files = list(log_dir.glob("*.log"))
    assert len(files) == 1
    return files[0].read_text(encoding="utf-8")


# ── unit: helpers ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, "true"),
        (False, "false"),
        (0.1, "0.1"),
        (42, "42"),
        ("hello", "hello"),
    ],
)
def test_format_scalar(value: object, expected: str) -> None:
    assert _format_scalar(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"a": 1}, True),
        ([1, 2], True),
        ((1, 2), True),
        ("abc", False),
        (42, False),
    ],
)
def test_is_nested_container(value: object, expected: bool) -> None:
    assert _is_nested_container(value) is expected


@pytest.mark.parametrize(
    ("rank_value", "expected"),
    [
        (None, True),
        ("0", True),
        ("-1", True),
        ("1", False),
    ],
)
def test_is_main_process(monkeypatch: pytest.MonkeyPatch, rank_value: str | None, expected: bool) -> None:
    if rank_value is None:
        monkeypatch.delenv("RANK", raising=False)
    else:
        monkeypatch.setenv("RANK", rank_value)
    assert _is_main_process() is expected


# ── integration: file creation & lifecycle ───────────────────────────────────


class TestLoggerFileCreation:
    def test_creates_log_directory_filename_and_header(self, tmp_path: Path) -> None:
        logger = TrainingLogger(str(tmp_path), "hstu", "ml-1m", "Music")
        try:
            log_dir = tmp_path / "logs"
            files = list(log_dir.glob("*.log"))
            assert len(files) == 1
            name = files[0].name
            assert name.startswith("hstu_ml-1m_Music_")
            assert name.endswith(".log")
            ts = name[len("hstu_ml-1m_Music_") : -len(".log")]
            assert len(ts) == 15 and ts[8] == "_"
        finally:
            logger.close()

        text = _read_log(tmp_path / "logs")
        assert "RecBole3.0 Training Log" in text
        assert "Model: hstu" in text
        assert "Dataset: ml-1m" in text
        assert "Started:" in text
        assert "Run completed:" in text
        assert "total:" in text

    def test_close_is_idempotent(self, tmp_path: Path) -> None:
        logger = TrainingLogger(str(tmp_path), "m", "d", "")
        logger.close()
        logger.close()
        text = _read_log(tmp_path / "logs")
        assert text.count("Run completed:") == 1

    def test_trainer_setup_logger_output_dir_none_uses_cwd(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
        model = _LazyInitModel(ModelConfig(name="lazy_model"))
        trainer = Trainer(StubTrainerConfig())
        trainer._setup_logger(model, prepared, output_dir=None)
        try:
            assert (tmp_path / "logs").is_dir()
        finally:
            trainer._logger.close()

        text = _read_log(tmp_path / "logs")
        assert "Name:         lazy_model" in text
        assert f"Params:       {prepared.get_num_items():,}" in text


# ── integration: config, model, dataset info ─────────────────────────────────


class TestLoggerMetadata:
    def test_logs_dataclass_dict_and_nested_configs(self, tmp_path: Path) -> None:
        @dataclasses.dataclass
        class Inner:
            value: float = 1.0

        @dataclasses.dataclass
        class Outer:
            inner: Inner = dataclasses.field(default_factory=Inner)
            outer_name: str = "test"

        logger = TrainingLogger(str(tmp_path), "m", "d", "")
        try:
            logger.log_config("Trainer", _MockConfig())
            logger.log_config("Custom", {"lr": 0.01, "batch_size": 64})
            logger.log_config("Nested", Outer())
        finally:
            logger.close()

        text = _read_log(tmp_path / "logs")
        assert "Config: Trainer" in text
        assert "hidden_dim: 128" in text
        assert "dropout: 0.1" in text
        assert "use_bias: true" in text
        assert "lr: 0.01" in text
        assert "batch_size: 64" in text
        assert "inner:" in text
        assert "value: 1" in text
        assert "outer_name: test" in text

    def test_ensure_initialized_base_noop_and_lazy_model_logging(self, tmp_path: Path) -> None:
        class _NoOpModel(BaseModel):
            def build_train_collator(self, prepared_data):
                raise NotImplementedError

            def build_eval_collator(self, prepared_data):
                raise NotImplementedError

            def forward(self, batch):
                raise NotImplementedError

            def compute_loss(self, batch, outputs):
                raise NotImplementedError

        _NoOpModel(ModelConfig(name="noop")).ensure_initialized(None)

        lazy = _LazyInitModel(ModelConfig(name="lazy"))
        assert sum(p.numel() for p in lazy.parameters()) == 0
        lazy.ensure_initialized(_MockPreparedData())
        params_before = sum(p.numel() for p in lazy.parameters())
        assert params_before == 50000
        lazy.ensure_initialized(_MockPreparedData())
        assert sum(p.numel() for p in lazy.parameters()) == params_before

        logger = TrainingLogger(str(tmp_path), "lazy", "test_dataset", "")
        try:
            logger.log_model_info(lazy)
        finally:
            logger.close()
        text = _read_log(tmp_path / "logs")
        assert "Name:         lazy" in text
        assert "Params:       50,000" in text

    def test_logs_model_and_dataset_info(self, tmp_path: Path) -> None:
        logger = TrainingLogger(str(tmp_path), "m", "d", "")
        try:
            logger.log_model_info(_MockModel())
            logger.log_dataset_info(_MockPreparedData())
        finally:
            logger.close()

        text = _read_log(tmp_path / "logs")
        assert "Name:         test_model" in text
        assert "Class:        _MockModel" in text
        assert "Params:       3,000" in text
        assert "Trainable:    1,000" in text
        assert "Name:         test_dataset" in text
        assert "Task:         retrieval" in text
        assert "Users:        10,000" in text
        assert "Items:        50,000" in text
        assert "Train:        400,000 records" in text
        assert "Valid:        10,000 records" in text
        assert "Test:         10,000 records" in text


# ── integration: epoch / validation / results / DDP guard ────────────────────


class TestLoggerTrainingEvents:
    def test_logs_epoch_row_and_none_placeholders(self, tmp_path: Path) -> None:
        logger = TrainingLogger(str(tmp_path), "m", "d", "")
        try:
            logger.log_epoch(1, 10, 0.123456, 1000, 12.34, lr=0.001)
            logger.log_epoch(2, 10, None, 500, 3.0)
        finally:
            logger.close()

        lines = _read_log(tmp_path / "logs").splitlines()
        epoch1_line = next(line for line in lines if "1/10" in line)
        epoch2_line = next(line for line in lines if "2/10" in line)
        assert epoch1_line.split() == ["1/10", "0.123456", "12.34", "1000", "0.001000"]
        assert epoch2_line.split() == ["2/10", "-", "3.00", "500", "-"]

    def test_extra_fields_follow_first_epoch_schema(self, tmp_path: Path) -> None:
        logger_with = TrainingLogger(str(tmp_path / "with"), "m", "d", "")
        try:
            logger_with.log_epoch(1, 10, 1.0, 100, 1.0, lr=0.001, recon_loss=0.5, quant_loss=0.1)
            logger_with.log_epoch(2, 10, 0.9, 100, 0.9, lr=0.0009, recon_loss=0.4, quant_loss=0.08)
        finally:
            logger_with.close()
        text_with = _read_log(tmp_path / "with" / "logs")
        assert "recon_loss" in text_with and "quant_loss" in text_with

        logger_drop = TrainingLogger(str(tmp_path / "drop"), "m", "d", "")
        try:
            logger_drop.log_epoch(1, 10, 1.0, 100, 1.0, lr=0.001)
            logger_drop.log_epoch(2, 10, 0.9, 100, 0.9, lr=0.0009, recon_loss=0.4)
        finally:
            logger_drop.close()
        assert "recon_loss" not in _read_log(tmp_path / "drop" / "logs")

    def test_logs_validation_best_early_stopping_test_and_summary(self, tmp_path: Path) -> None:
        logger = TrainingLogger(str(tmp_path), "hstu", "amazon2023_retrieval", "Musical_Instruments")
        try:
            logger.log_config("Trainer", _MockConfig(name="trainer_cfg"))
            logger.log_model_info(_MockModel())
            logger.log_dataset_info(_MockPreparedData())
            logger.log_epoch(1, 3, 2.345678, 1000, 12.34, lr=0.001)
            logger.log_validation(1, {"ndcg@10": 0.1234, "recall@10": 0.2345})
            logger.log_validation(2, {})
            logger.log_best(1, "ndcg@10", 0.2012)
            logger.log_early_stopping(stopped=True, epoch=2, patience=1)
            logger.log_early_stopping(stopped=False, epoch=3, patience=5)
            logger.log_test(
                {
                    "split": "test",
                    "protocol": "retrieval",
                    "metrics": {"ndcg@10": 0.1987, "recall@10": 0.3456},
                }
            )
            logger.log_summary(stopped_early=False, total_epochs=3, best_epoch=None, total_time=36.11)
        finally:
            logger.close()

        text = _read_log(tmp_path / "logs")
        assert "Valid epoch 1: ndcg@10=0.123400  recall@10=0.234500" in text
        assert "Valid epoch 2: {}" in text
        assert "Best: epoch 1  ndcg@10=0.201200" in text
        assert "Early stopping triggered at epoch 2" in text
        assert "Training completed" in text
        assert "Protocol:     retrieval" in text
        assert "ndcg@10:      0.198700" in text
        assert "recall@10:    0.345600" in text
        assert "Total epochs:   3" in text
        assert "Best epoch:     N/A" in text
        assert "Stopped early:  False" in text
        assert text.index("RecBole3.0") < text.index("Config: Trainer") < text.index("--- Epochs") < text.index("TEST RESULTS") < text.index("Run completed:")

    def test_non_main_process_writes_nothing(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("RANK", "1")
        logger = TrainingLogger(str(tmp_path), "m", "d", "")
        try:
            logger.log_config("Trainer", _MockConfig())
            logger.log_model_info(_MockModel())
            logger.log_dataset_info(_MockPreparedData())
            logger.log_epoch(1, 10, 0.5, 100, 1.0, lr=0.001)
            logger.log_validation(1, {"ndcg@10": 0.1})
            logger.log_best(1, "ndcg@10", 0.1)
            logger.log_early_stopping(stopped=False, epoch=10, patience=5)
            logger.log_test({"split": "test", "protocol": "full", "metrics": {}})
            logger.log_summary(stopped_early=False, total_epochs=10, best_epoch=1, total_time=1.0)
        finally:
            logger.close()

        log_dir = tmp_path / "logs"
        assert not log_dir.exists() or len(list(log_dir.glob("*.log"))) == 0
