from __future__ import annotations

from dataclasses import dataclass, field

from recbole3.model.sequential import SequentialModelConfig


@dataclass(slots=True)
class CAREConfig(SequentialModelConfig):
    """Configuration for the CARE generative retrieval model (faithful CARE port)."""

    name: str = field(default="care", metadata={"help": "Registered model name."})

    sid_file: str = field(
        default="",
        metadata={
            "help": "Path to item SID JSON keyed by RecBole remapped item ids. "
            "Values may be integer SID lists or CARE textual code-token lists."
        },
    )

    backbone: str = field(
        default="qwen2",
        metadata={
            "help": "Backbone architecture for CARE: 'qwen2' (pretrained Qwen2/Qwen2.5) "
            "or 'tiger' (TIGER T5 encoder-decoder)."
        },
    )

    base_model: str = field(
        default="",
        metadata={"help": "Path or HuggingFace id of the pretrained Qwen2/Qwen2.5 causal LM (qwen2 backbone)."},
    )
    model_max_length: int = field(default=2048, metadata={"help": "Tokenizer max length (qwen2 backbone)."})
    torch_dtype: str = field(default="bfloat16", metadata={"help": "float32, float16, bfloat16, or auto."})
    attn_implementation: str | None = field(default=None, metadata={"help": "Optional HF attention implementation."})
    trust_remote_code: bool = field(default=False, metadata={"help": "Forwarded to from_pretrained."})
    low_cpu_mem_usage: bool = field(default=True, metadata={"help": "Forwarded to from_pretrained."})

    # TIGER (T5 encoder-decoder) backbone settings, used when backbone='tiger'.
    n_user_tokens: int = field(default=1, metadata={"help": "Number of hash buckets for user tokens (tiger backbone)."})
    num_layers: int = field(default=4, metadata={"help": "Number of T5 encoder layers (tiger backbone)."})
    num_decoder_layers: int = field(default=4, metadata={"help": "Number of T5 decoder layers (tiger backbone)."})
    d_model: int = field(default=128, metadata={"help": "T5 hidden size (tiger backbone)."})
    d_ff: int = field(default=1024, metadata={"help": "T5 feed-forward hidden size (tiger backbone)."})
    num_heads: int = field(default=6, metadata={"help": "Number of T5 attention heads (tiger backbone)."})
    d_kv: int = field(default=64, metadata={"help": "T5 key/value projection size per head (tiger backbone)."})
    dropout_rate: float = field(default=0.1, metadata={"help": "T5 dropout rate (tiger backbone)."})
    activation_function: str = field(default="relu", metadata={"help": "T5 activation function (tiger backbone)."})
    feed_forward_proj: str = field(default="relu", metadata={"help": "T5 feed-forward projection type (tiger backbone)."})

    query_list: tuple[int, ...] = field(
        default=(1, 1, 1, 1),
        metadata={"help": "CARE args.query_list: number of learnable query tokens per identifier code."},
    )
    progressive_list: tuple[bool, ...] = field(
        default=(True, True, True, True),
        metadata={"help": "CARE args.progressive_list: per-stage progressive history visibility."},
    )
    progressive_attn: bool = field(default=True, metadata={"help": "CARE args.progressive_attn."})
    attention_strategy: str = field(default="hard", metadata={"help": "CARE args.attention_strategy."})
    query_div_scale: float = field(default=0.3, metadata={"help": "CARE args.query_div_scale."})

    special_token_for_answer: str = field(
        default="|start_of_answer|", metadata={"help": "CARE separator token before the target code."}
    )
    history_separator: str = field(default="", metadata={"help": "CARE args.his_sep used between history identifiers."})
    add_history_prefix: bool = field(default=False, metadata={"help": "CARE args.add_prefix (1., 2., ... prefixes)."})

    num_beams: int = field(default=20, metadata={"help": "CARE args.num_beams used by constrained generation."})
    max_new_token: int = field(default=10, metadata={"help": "CARE args.max_new_token for generation."})
    filter_items: bool = field(
        default=True,
        metadata={"help": "CARE inference.py args.filter_items: filter generated identifiers not in all_items."},
    )

    def __post_init__(self) -> None:
        self.backbone = str(self.backbone).strip().lower()
        if self.backbone not in {"qwen2", "tiger"}:
            raise ValueError(f"CAREConfig.backbone must be 'qwen2' or 'tiger', got {self.backbone!r}.")
        self.query_list = tuple(int(value) for value in self.query_list)
        self.progressive_list = tuple(bool(value) for value in self.progressive_list)
        if not self.query_list:
            raise ValueError("CAREConfig.query_list must contain at least one stage.")
        if len(self.query_list) != len(self.progressive_list):
            raise ValueError(
                "CAREConfig.query_list and CAREConfig.progressive_list must have the same length, "
                f"got {len(self.query_list)} and {len(self.progressive_list)}."
            )
        if any(value < 0 for value in self.query_list):
            raise ValueError(f"CAREConfig.query_list must contain non-negative integers, got {self.query_list}.")
        if str(self.attention_strategy).lower() != "hard":
            raise ValueError(
                "CARE only implements the original hard progressive attention mask. "
                f"Unsupported attention_strategy={self.attention_strategy!r}."
            )
        self.attention_strategy = "hard"
        if int(self.num_beams) <= 0:
            raise ValueError("CAREConfig.num_beams must be positive.")
        if int(self.max_new_token) <= 0:
            raise ValueError("CAREConfig.max_new_token must be positive.")
        if self.backbone == "tiger":
            if int(self.n_user_tokens) <= 0:
                raise ValueError("CAREConfig.n_user_tokens must be positive for tiger backbone.")
            if int(self.num_layers) <= 0 or int(self.num_decoder_layers) <= 0:
                raise ValueError("CAREConfig.num_layers and num_decoder_layers must be positive for tiger backbone.")
            if int(self.d_model) <= 0 or int(self.d_ff) <= 0 or int(self.num_heads) <= 0 or int(self.d_kv) <= 0:
                raise ValueError("CAREConfig T5 dimensions (d_model, d_ff, num_heads, d_kv) must be positive.")
            if not (0.0 <= float(self.dropout_rate) < 1.0):
                raise ValueError(f"CAREConfig.dropout_rate must be in [0, 1), got {self.dropout_rate}.")


__all__ = ["CAREConfig"]