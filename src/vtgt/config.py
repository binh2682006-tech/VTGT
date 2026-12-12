"""Central configuration for VTGT (paper-pinned values + builder defaults)."""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

_VALID_CHOICES = {
    "local_encoder_type": {"gru", "avg", "mlp"},
    "feature_mode": {"full", "local_only", "global_only"},
    "pooling_type": {"attention", "max", "avg", "bbox"},
    "gallery_scope": {"test", "all"},
}


@dataclass
class VTGTConfig:
    # Scene graph limits (paper Sec 5.1)
    max_objects: int = 36
    max_triplets: int = 25
    # Encoders / graph network
    d_local: int = 128
    d_global_proj: int = 128
    gat_hidden_dim: int = 128
    gat_out_dim: int = 64
    num_heads: int = 4
    link_ratio_pct: float = 20.0
    # Ablation switches (paper Sec 5.4.3)
    use_graph_transform: bool = True
    local_encoder_type: str = "gru"
    feature_mode: str = "full"
    pooling_type: str = "attention"
    directed_scene_graph: bool = False
    # Training (paper Sec 4.3 / 5.3)
    extreme_s: int = 20
    margin_lambda: float = 0.2
    lr: float = 0.001
    weight_decay: float = 0.005
    max_epochs: int = 100
    patience: int = 10
    batch_size: int = 64
    seed: int = 42
    # Evaluation (paper Sec 5.3)
    stage1_top_m: int = 100
    relevance_threshold: float = 0.5
    eval_ks: list[int] = field(default_factory=lambda: [5, 10, 20, 30, 40, 50])
    gallery_scope: str = "test"
    # Groq VLM pool
    groq_model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    max_image_side: int = 768
    jpeg_quality: int = 85
    groq_concurrency: int = 6
    groq_max_attempts: int = 2
    # Pretrained backbones
    blip2_model_id: str = "Salesforce/blip2-itm-vit-g"
    sentence_model_id: str = "sentence-transformers/all-mpnet-base-v2"

    def __post_init__(self) -> None:
        for name, allowed in _VALID_CHOICES.items():
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"{name}={value!r} is invalid; expected one of {sorted(allowed)}")
        if self.gat_hidden_dim % self.num_heads or self.gat_out_dim % self.num_heads:
            raise ValueError("gat_hidden_dim and gat_out_dim must be divisible by num_heads")
        if not 0.0 < self.link_ratio_pct <= 100.0:
            raise ValueError("link_ratio_pct must be in (0, 100]")

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base: "VTGTConfig | None" = None) -> "VTGTConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        merged = dataclasses.asdict(base) if base is not None else {}
        merged.update(data)
        return cls(**merged)

    @classmethod
    def from_yaml(cls, path: Path, base: "VTGTConfig | None" = None) -> "VTGTConfig":
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data, base=base)

    @classmethod
    def from_yamls(cls, paths: list[Path]) -> "VTGTConfig":
        """Overlay several YAML files in order (e.g. default + ablation preset)."""
        cfg = cls()
        for p in paths:
            cfg = cls.from_yaml(Path(p), base=cfg)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, **overrides: Any) -> "VTGTConfig":
        return dataclasses.replace(self, **overrides)

    # ------------------------------------------------------------- groq keys
    @staticmethod
    def resolve_groq_api_keys(env: Mapping[str, str] | None = None) -> list[str]:
        """Collect up to 3 Groq keys from GROQ_API_KEY_1..3, else GROQ_API_KEYS (comma-separated).

        Empty entries are dropped and duplicates removed while preserving order.
        """
        env = os.environ if env is None else env
        keys = [env.get(f"GROQ_API_KEY_{i}", "") or "" for i in (1, 2, 3)]
        keys = [k.strip() for k in keys if k and k.strip()]
        if not keys:
            keys = [k.strip() for k in (env.get("GROQ_API_KEYS", "") or "").split(",") if k.strip()]
        if not keys and (env.get("GROQ_API_KEY", "") or "").strip():
            keys = [env["GROQ_API_KEY"].strip()]
        deduped: list[str] = []
        for k in keys:
            if k not in deduped:
                deduped.append(k)
        return deduped


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader (KEY=VALUE lines); existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and not os.environ.get(key):
            os.environ[key] = value
