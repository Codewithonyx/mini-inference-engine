"""Model hyperparameters, read from a Hugging Face config."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int        # query heads
    num_kv_heads: int     # key/value heads (fewer than query heads: grouped-query attention)
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @classmethod
    def from_hf(cls, hf_config) -> "ModelConfig":
        # Newer transformers versions keep rope_theta inside rope_parameters.
        rope = getattr(hf_config, "rope_parameters", None) or {}
        theta = rope.get("rope_theta") or getattr(hf_config, "rope_theta", None) or 10000.0
        head_dim = getattr(hf_config, "head_dim", None) or hf_config.hidden_size // hf_config.num_attention_heads
        return cls(
            vocab_size=hf_config.vocab_size,
            hidden_size=hf_config.hidden_size,
            intermediate_size=hf_config.intermediate_size,
            num_layers=hf_config.num_hidden_layers,
            num_heads=hf_config.num_attention_heads,
            num_kv_heads=hf_config.num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=hf_config.rms_norm_eps,
            rope_theta=float(theta),
            tie_word_embeddings=getattr(hf_config, "tie_word_embeddings", True),
        )
