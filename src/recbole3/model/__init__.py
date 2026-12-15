from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from recbole3.model.base import (
    BaseCollator,
    BaseModel,
    BaseModelDataset,
    BaseRankingModel,
    BaseRetrievalModel,
    ModelConfig,
    ModelDatasets,
)
from recbole3.model.bigrec.config import BIGRecConfig
from recbole3.model.hstu import (
    HISTORY_TIMESTAMPS,
    HSTUConfig,
    HSTUModel,
    HSTUModelDataset,
)
from recbole3.model.e4srec import (
    E4SRecConfig,
    E4SRecModel,
    E4SRecModelDataset,
    E4SRecTrainer,
)
from recbole3.model.etegrec import (
    ETEGRecConfig,
    ETEGRecModel,
    ETEGRecModelDataset,
    ETEGRecTrainer,
    ETEGRecTrainerConfig,
)
from recbole3.model.lares import (
    LARESConfig,
    LARESModel,
    LARESModelDataset,
    LARESTrainer,
)
from recbole3.model.lsrm import (
    LSRMConfig,
    LSRMModel,
    LSRMModelDataset,
)
from recbole3.model.letter import (
    LETTERConfig,
    LETTERModel,
    LETTERModelDataset,
    LETTERTrainer,
)
from recbole3.model.lcrec.config import LCRecConfig
from recbole3.model.llm4rs import (
    LLM4RSConfig,
    LLM4RSModel,
    LLM4RSModelDataset,
)
from recbole3.model.agentcf import (
    AgentCFConfig,
    AgentCFModel,
    AgentCFModelDataset,
    AgentCFTrainer,
    AgentCFTrainerConfig,
)
from recbole3.model.agentcfpp import (
    AgentCFPPConfig,
    AgentCFPPModel,
    AgentCFPPModelDataset,
    AgentCFPPTrainer,
    AgentCFPPTrainerConfig,
)
from recbole3.model.care import (
    CAREConfig,
    CAREEvalCollator,
    CAREModelDataset,
    CARETokenCodec,
    CARETrainCollator,
    CARETrainer,
    CARETrainerConfig,
)
from recbole3.model.llm4rs.trainer import LLM4RSTrainer, LLM4RSTrainerConfig
from recbole3.model.llmrank import (
    LLMRankConfig,
    LLMRankModel,
    LLMRankModelDataset,
)
from recbole3.model.llmrank.trainer import LLMRankTrainer, LLMRankTrainerConfig
from recbole3.model.rearec import (
    ReaRecConfig,
    ReaRecModel,
    ReaRecModelDataset,
    ReaRecTrainer,
)
from recbole3.model.llamarec import (
    LlamaRecConfig,
    LlamaRecModel,
    LlamaRecTrainer,
    LlamaRecTrainerConfig,
)
from recbole3.model.lrurec import (
    LRURecConfig,
    LRURecModel,
    LRURecModelDataset,
    LRURecTrainer,
    LRURecTrainerConfig,
)
from recbole3.model.mancar import ManCARConfig, ManCARModel, ManCARModelDataset
from recbole3.model.minionerec.config import MiniOneRecConfig
from recbole3.model.rankmixer import (
    RANKMIXER_FEATURES,
    RankMixerConfig,
    RankMixerEvalCollator,
    RankMixerModel,
    RankMixerPipeline,
    RankMixerTrainCollator,
)
from recbole3.model.rpg import (
    RPGConfig,
    RPGModel,
    RPGModelDataset,
    RPGTrainer,
    RPGTrainerConfig,
)
from recbole3.model.r2ec import R2ecConfig
from recbole3.model.rqvae import (
    RQVAEConfig,
    RQVAEModel,
    RQVAEModelDataset,
    RQVAETrainer,
)
from recbole3.model.starec import (
    STARecConfig,
    STARecModel,
    STARecModelDataset,
    STARecTrainer,
    STARecTrainerConfig,
)
from recbole3.model.tiger import (
    TIGERConfig,
    TIGERModel,
    TIGERModelDataset,
)
from recbole3.model.sequential import (
    BaseSequentialModelDataset,
    HISTORY_ITEM_IDS,
    SequentialModelConfig,
    build_history_item_ids,
)
from recbole3.trainer import Trainer
from recbole3.trainer_config import TrainerConfig
from recbole3.pipeline import Pipeline
from recbole3.utils import LazyImport


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Static model table entry."""

    model_cls: type[BaseModel] | LazyImport | Any
    config_cls: type[ModelConfig]
    model_data_cls: type[BaseModelDataset[Any, Any]] | None = None
    trainer_cls: type[Trainer] = Trainer
    trainer_config_cls: type[TrainerConfig] = TrainerConfig
    pipeline_cls: type[Pipeline] | LazyImport = Pipeline


MODEL_TABLE: dict[str, ModelSpec] = {
    "bigrec": ModelSpec(
        model_cls=LazyImport("transformers", "PreTrainedModel"),
        config_cls=BIGRecConfig,
        pipeline_cls=LazyImport("recbole3.model.bigrec.pipeline", "BIGRecPipeline"),
    ),
    "r2ec": ModelSpec(
        model_cls=LazyImport("recbole3.model.r2ec.model", "R2ecModel"),
        config_cls=R2ecConfig,
        pipeline_cls=LazyImport("recbole3.model.r2ec.pipeline", "R2ecPipeline"),
    ),
    "agentcf": ModelSpec(
        model_cls=AgentCFModel,
        config_cls=AgentCFConfig,
        model_data_cls=AgentCFModelDataset,
        trainer_cls=AgentCFTrainer,
        trainer_config_cls=AgentCFTrainerConfig,
        pipeline_cls=LazyImport("recbole3.model.agentcf.pipeline", "AgentCFPipeline"),
    ),
    "agentcfpp": ModelSpec(
        model_cls=AgentCFPPModel,
        config_cls=AgentCFPPConfig,
        model_data_cls=AgentCFPPModelDataset,
        trainer_cls=AgentCFPPTrainer,
        trainer_config_cls=AgentCFPPTrainerConfig,
        pipeline_cls=LazyImport("recbole3.model.agentcfpp.pipeline", "AgentCFPPPipeline"),
    ),
    "care": ModelSpec(
        model_cls=LazyImport("recbole3.model.care.model", "CAREModel"),
        config_cls=CAREConfig,
        model_data_cls=CAREModelDataset,
        trainer_cls=CARETrainer,
        trainer_config_cls=CARETrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "mancar": ModelSpec(
        model_cls=ManCARModel,
        config_cls=ManCARConfig,
        model_data_cls=ManCARModelDataset,
    ),
    "rearec": ModelSpec(
        model_cls=ReaRecModel,
        config_cls=ReaRecConfig,
        model_data_cls=ReaRecModelDataset,
        trainer_cls=ReaRecTrainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "hstu": ModelSpec(
        model_cls=HSTUModel,
        config_cls=HSTUConfig,
        model_data_cls=HSTUModelDataset,
        trainer_cls=Trainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "e4srec": ModelSpec(
        model_cls=E4SRecModel,
        config_cls=E4SRecConfig,
        model_data_cls=E4SRecModelDataset,
        trainer_cls=E4SRecTrainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "etegrec": ModelSpec(
        model_cls=ETEGRecModel,
        config_cls=ETEGRecConfig,
        model_data_cls=ETEGRecModelDataset,
        trainer_cls=ETEGRecTrainer,
        trainer_config_cls=ETEGRecTrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "lares": ModelSpec(
        model_cls=LARESModel,
        config_cls=LARESConfig,
        model_data_cls=LARESModelDataset,
        trainer_cls=LARESTrainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "lsrm": ModelSpec(
        model_cls=LSRMModel,
        config_cls=LSRMConfig,
        model_data_cls=LSRMModelDataset,
        trainer_cls=Trainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "rqvae": ModelSpec(
        model_cls=RQVAEModel,
        config_cls=RQVAEConfig,
        model_data_cls=RQVAEModelDataset,
        trainer_cls=RQVAETrainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "letter": ModelSpec(
        model_cls=LETTERModel,
        config_cls=LETTERConfig,
        model_data_cls=LETTERModelDataset,
        trainer_cls=LETTERTrainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "lcrec": ModelSpec(
        model_cls=LazyImport("transformers", "PreTrainedModel"),
        config_cls=LCRecConfig,
        pipeline_cls=LazyImport("recbole3.model.lcrec.pipeline", "LCRecPipeline"),
    ),
    "llm4rs": ModelSpec(
        model_cls=LLM4RSModel,
        config_cls=LLM4RSConfig,
        model_data_cls=LLM4RSModelDataset,
        trainer_cls=LLM4RSTrainer,
        trainer_config_cls=LLM4RSTrainerConfig,
        pipeline_cls=LazyImport("recbole3.model.llm4rs.pipeline", "LLM4RSPipeline"),
    ),
    "llmrank": ModelSpec(
        model_cls=LLMRankModel,
        config_cls=LLMRankConfig,
        model_data_cls=LLMRankModelDataset,
        trainer_cls=LLMRankTrainer,
        trainer_config_cls=LLMRankTrainerConfig,
        pipeline_cls=LazyImport("recbole3.model.llmrank.pipeline", "LLMRankPipeline"),
    ),

    "llamarec": ModelSpec(
        model_cls=LlamaRecModel,
        config_cls=LlamaRecConfig,
        trainer_config_cls=LlamaRecTrainerConfig,
        pipeline_cls=LazyImport("recbole3.model.llamarec.pipeline", "LlamaRecPipeline"),
    ),
    "lrurec": ModelSpec(
        model_cls=LRURecModel,
        config_cls=LRURecConfig,
        model_data_cls=LRURecModelDataset,
        trainer_cls=LRURecTrainer,
        trainer_config_cls=LRURecTrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "minionerec": ModelSpec(
        model_cls=LazyImport("transformers", "PreTrainedModel"),
        config_cls=MiniOneRecConfig,
        pipeline_cls=LazyImport("recbole3.model.minionerec.pipeline", "MiniOneRecPipeline"),
    ),
    "rankmixer": ModelSpec(
        model_cls=RankMixerModel,
        config_cls=RankMixerConfig,
        trainer_cls=Trainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=RankMixerPipeline,
    ),
    "rpg": ModelSpec(
        model_cls=RPGModel,
        config_cls=RPGConfig,
        model_data_cls=RPGModelDataset,
        trainer_cls=RPGTrainer,
        trainer_config_cls=RPGTrainerConfig,
        pipeline_cls=Pipeline,
    ),
    "starec": ModelSpec(
        model_cls=STARecModel,
        config_cls=STARecConfig,
        model_data_cls=STARecModelDataset,
        trainer_cls=STARecTrainer,
        trainer_config_cls=STARecTrainerConfig,
        pipeline_cls=LazyImport("recbole3.model.starec.pipeline", "STARecPipeline"),
    ),
    "tiger": ModelSpec(
        model_cls=TIGERModel,
        config_cls=TIGERConfig,
        model_data_cls=TIGERModelDataset,
        trainer_cls=Trainer,
        trainer_config_cls=TrainerConfig,
        pipeline_cls=Pipeline,
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    try:
        return MODEL_TABLE[name]
    except KeyError as exc:
        available = ", ".join(sorted(MODEL_TABLE)) or "<empty>"
        raise KeyError(f"Unknown model '{name}'. Available models: {available}") from exc


__all__ = [
    "AgentCFConfig",
    "AgentCFModel",
    "AgentCFModelDataset",
    "AgentCFTrainer",
    "AgentCFTrainerConfig",
    "AgentCFPPConfig",
    "AgentCFPPModel",
    "AgentCFPPModelDataset",
    "AgentCFPPTrainer",
    "AgentCFPPTrainerConfig",
    "BaseCollator",
    "BIGRecConfig",
    "R2ecConfig",
    "ReaRecConfig",
    "ReaRecModel",
    "ReaRecModelDataset",
    "ReaRecTrainer",
    "BaseModel",
    "BaseModelDataset",
    "BaseRankingModel",
    "BaseRetrievalModel",
    "BaseSequentialModelDataset",
    "CAREConfig",
    "CAREEvalCollator",
    "CAREModelDataset",
    "CARETokenCodec",
    "CARETrainCollator",
    "CARETrainer",
    "CARETrainerConfig",
    "E4SRecConfig",
    "E4SRecModel",
    "E4SRecModelDataset",
    "E4SRecTrainer",
    "ETEGRecConfig",
    "ETEGRecModel",
    "ETEGRecModelDataset",
    "ETEGRecTrainer",
    "ETEGRecTrainerConfig",
    "HISTORY_ITEM_IDS",
    "HISTORY_TIMESTAMPS",
    "HSTUConfig",
    "HSTUModel",
    "HSTUModelDataset",
    "LETTERConfig",
    "LETTERModel",
    "LETTERModelDataset",
    "LETTERTrainer",
    "LLM4RSConfig",
    "LLM4RSModel",
    "LLM4RSModelDataset",
    "LLM4RSTrainer",
    "LLM4RSTrainerConfig",
    "LLMRankConfig",
    "LSRMConfig",
    "LSRMModel",
    "LSRMModelDataset",
    "LLMRankModel",
    "LLMRankModelDataset",
    "LlamaRecConfig",
    "LlamaRecModel",
    "LlamaRecTrainer",
    "LlamaRecTrainerConfig",
    "LRURecConfig",
    "LRURecModel",
    "LRURecModelDataset",
    "LRURecTrainer",
    "LRURecTrainerConfig",
    "ManCARConfig",
    "ManCARModel",
    "ManCARModelDataset",
    "MODEL_TABLE",
    "RANKMIXER_FEATURES",
    "RQVAEConfig",
    "RQVAEModel",
    "RQVAEModelDataset",
    "RQVAETrainer",
    "ModelConfig",
    "ModelDatasets",
    "ModelSpec",
    "MiniOneRecConfig",
    "RankMixerConfig",
    "RankMixerEvalCollator",
    "RankMixerModel",
    "RankMixerPipeline",
    "RankMixerTrainCollator",
    "SequentialModelConfig",
    "STARecConfig",
    "STARecModel",
    "STARecModelDataset",
    "STARecTrainer",
    "STARecTrainerConfig",
    "TIGERConfig",
    "TIGERModel",
    "TIGERModelDataset",
    "build_history_item_ids",
    "get_model_spec",
]
