"""Model loading helpers with strict mock/real separation."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Tuple

import torch

from .alphabet import Alphabet
from .path_utils import resolve_allowed_directory, resolve_allowed_path


_MODEL_CACHE: dict[tuple[str, str, str], tuple[Any, Any]] = {}
_REPO_PATH: Path | None = None
_MODEL_DIMS = {"giga-v1": 1280, "mega-v1": 640, "micro-v1": 480}
_TASK_CHECKPOINT_ENV = {
    "ncrna": "RINALMO_NCRNA_CHECKPOINT",
    "splice_site": "RINALMO_SPLICE_CHECKPOINT",
    "expression": "RINALMO_EXPRESSION_CHECKPOINT",
    "ribosome_loading": "RINALMO_RIBOSOME_LOADING_CHECKPOINT",
    "secondary_structure": "RINALMO_SS_CHECKPOINT",
}


def get_repo_path() -> Path:
    """Return the configured/relative official RiNALMo checkout."""
    global _REPO_PATH
    if _REPO_PATH is None:
        script_dir = Path(__file__).resolve().parent.parent.parent
        repo_path = script_dir / "repo" / "RiNALMo"
        if not repo_path.exists():
            raise FileNotFoundError(f"RiNALMo repo not found at: {repo_path}")
        _REPO_PATH = resolve_allowed_path(repo_path, must_exist=True)
    return _REPO_PATH


def lazy_import_rinalmo():
    """Lazily import the official pretrained-model loader."""
    repo_path = get_repo_path()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    try:
        from rinalmo.data.alphabet import Alphabet as RepoAlphabet
        from rinalmo.pretrained import get_pretrained_model

        return get_pretrained_model, RepoAlphabet
    except ImportError as exc:
        raise ImportError(f"Failed to import RiNALMo: {exc}") from exc


def _mock_seed() -> int:
    try:
        return int(os.environ.get("RINALMO_MOCK_SEED", "7"))
    except ValueError as exc:
        raise ValueError("RINALMO_MOCK_SEED must be an integer") from exc


def _randn(shape: tuple[int, ...], device: str) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_mock_seed())
    return torch.randn(shape, generator=generator).to(device)


class _MockModel:
    def __init__(self, embedding_dim: int, device: str):
        self.embedding_dim = embedding_dim
        self.device = device
        self.is_mock = True

    def __call__(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        if not isinstance(batch, torch.Tensor) or batch.ndim != 2:
            raise ValueError("Mock RiNALMo model expects a 2-D token tensor")
        representation = _randn(
            (batch.shape[0], batch.shape[1], self.embedding_dim), self.device
        )
        return {
            "representation": representation,
            "last_hidden_states": representation,
        }

    def to(self, device: str):
        self.device = device
        return self

    def eval(self):
        return self


def get_rinalmo_model(
    model_name: str = "giga-v1",
    device: str | None = None,
    force_reload: bool = False,
    use_mock: bool = False,
) -> Tuple[Any, Any]:
    """Load a real or deterministic mock model without cache collisions."""
    if device is None or device == "auto":
        device = "cpu" if use_mock else ("cuda:0" if torch.cuda.is_available() else "cpu")
    mode = "mock" if use_mock else "real"
    cache_key = (mode, model_name, device)
    if not force_reload and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    if use_mock:
        embedding_dim = _MODEL_DIMS.get(model_name)
        if embedding_dim is None:
            raise ValueError(f"Unsupported mock model: {model_name}")
        result = (_MockModel(embedding_dim=embedding_dim, device=device), Alphabet())
        _MODEL_CACHE[cache_key] = result
        return result

    configured_cache = os.environ.get("RINALMO_MODEL_CACHE_DIR")
    if configured_cache:
        cache_dir = resolve_allowed_directory(configured_cache, create=True)
    else:
        cache_dir = resolve_allowed_directory(
            Path.home() / ".cache" / "rinalmo_pretrained", create=True
        )

    get_pretrained_model, _ = lazy_import_rinalmo()
    if getattr(get_pretrained_model, "__module__", "").startswith("rinalmo"):
        import importlib

        pretrained = importlib.import_module("rinalmo.pretrained")
        if configured_cache:
            pretrained.DEFAULT_CACHE_DIR = cache_dir
    model, alphabet = get_pretrained_model(model_name=model_name)
    model = model.to(device=device)
    model.eval()
    result = (model, alphabet)
    _MODEL_CACHE[cache_key] = result
    return result


def _task_checkpoint_path(task: str) -> Path:
    env_name = _TASK_CHECKPOINT_ENV.get(task)
    if env_name is None:
        raise ValueError(f"Unknown task checkpoint: {task}")
    value = os.environ.get(env_name)
    if not value:
        raise FileNotFoundError(
            f"No fine-tuned checkpoint configured for {task}; set {env_name}"
        )
    return resolve_allowed_path(value, must_exist=True)


def resolve_device(config: Any, use_mock: bool = False) -> str:
    """Resolve device, keeping mock work off the shared GPU by default."""
    device = _config_value(config, "model", "device", "auto")
    if device in (None, "", "auto"):
        return "cpu" if use_mock else ("cuda:0" if torch.cuda.is_available() else "cpu")
    return str(device)


def _config_value(config: Any, section: str, key: str, default: Any) -> Any:
    if config is None:
        return default
    try:
        return config[section].get(key, default)
    except (KeyError, TypeError, AttributeError):
        try:
            return config.get(key, default)
        except AttributeError:
            return default


def _model_dims(model_config: Any) -> tuple[int, int]:
    embed_dim = int(_config_value(model_config, "model.transformer", "embed_dim", 1280))
    num_blocks = int(_config_value(model_config, "model.transformer", "num_blocks", 33))
    return embed_dim, num_blocks


class _MockPredictionHead:
    def __init__(
        self,
        head_type: str,
        *,
        num_classes: int = 5,
        embed_dim: int = 1280,
    ):
        self.head_type = head_type
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.device = "cpu"
        self.is_mock = True

    def __call__(
        self, embeddings: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if embeddings.ndim == 2:
            batch = embeddings.shape[0]
            seq_len = 1
        else:
            batch, seq_len, _ = embeddings.shape
        if self.head_type == "SecStructPredictionHead":
            return _randn((batch, seq_len, seq_len), self.device)
        if self.head_type == "ncRNAClassificationHead":
            return _randn((batch, self.num_classes), self.device)
        if self.head_type == "SpliceSitePredictionHead":
            return _randn((batch, 1), self.device)
        if self.head_type == "RibosomeLoadingPredictionHead":
            return _randn((batch,), self.device)
        raise ValueError(f"Unknown mock head type: {self.head_type}")

    def to(self, device: str):
        self.device = device
        return self

    def eval(self):
        return self


def _checkpoint_state(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint is not a state dictionary: {checkpoint_path}")
    stripped: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if "pred_head." in key:
            stripped[key.split("pred_head.", 1)[1]] = value
    return stripped or state


def _build_real_head(
    head_type: str,
    *,
    embed_dim: int,
    state: dict[str, torch.Tensor],
    num_classes: int,
) -> Any:
    from rinalmo.model.downstream import (
        RibosomeLoadingPredictionHead,
        SecStructPredictionHead,
        SpliceSitePredictionHead,
        ncRNAClassificationHead,
    )

    if head_type == "SecStructPredictionHead":
        linear = state.get("linear_in.weight")
        conv_dim = int(linear.shape[0]) if linear is not None else 64
        blocks = sum(
            1
            for key in state
            if key.startswith("resnet.blocks.") and key.endswith(".conv_net.0.weight")
        )
        head = SecStructPredictionHead(
            embed_dim=embed_dim, num_blocks=blocks or 2, conv_dim=conv_dim
        )
    elif head_type == "ncRNAClassificationHead":
        final = state.get("classifier.2.weight")
        if final is not None:
            num_classes = int(final.shape[0])
        first = state.get("classifier.0.weight")
        head_dim = int(first.shape[0]) if first is not None else 256
        head = ncRNAClassificationHead(
            c_in=embed_dim, embed_dim=head_dim, n_classes=num_classes
        )
    elif head_type == "SpliceSitePredictionHead":
        first = state.get("classifier.0.weight")
        head_dim = int(first.shape[0]) if first is not None else 128
        head = SpliceSitePredictionHead(c_in=embed_dim, embed_dim=head_dim)
    elif head_type == "RibosomeLoadingPredictionHead":
        first = state.get("linear_in.weight")
        head_dim = int(first.shape[0]) if first is not None else 32
        blocks = sum(
            1
            for key in state
            if key.startswith("resnet.blocks.") and key.endswith(".conv_net.0.weight")
        )
        head = RibosomeLoadingPredictionHead(
            c_in=embed_dim, embed_dim=head_dim, num_blocks=blocks or 6
        )
    else:
        raise ValueError(f"Unknown head type: {head_type}")
    return head


def load_task_head(
    task: str,
    head_type: str,
    *,
    model_config: Any = None,
    use_mock: bool = False,
    device: str | None = None,
    num_classes: int = 5,
) -> Any:
    """Load a task head from an explicit checkpoint, or a mock head."""
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    embed_dim, _ = _model_dims(model_config)
    if use_mock:
        return _MockPredictionHead(
            head_type, num_classes=num_classes, embed_dim=embed_dim
        ).to(device)

    checkpoint = _task_checkpoint_path(task)
    repo_path = get_repo_path()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    state = _checkpoint_state(checkpoint)
    head = _build_real_head(
        head_type,
        embed_dim=embed_dim,
        state=state,
        num_classes=num_classes,
    )
    try:
        head.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Checkpoint does not match {head_type}: {checkpoint}") from exc
    return head.to(device).eval()


def lazy_load_downstream_head(
    head_type: str,
    model_config: Any = None,
    use_mock: bool = False,
    *,
    task: str | None = None,
) -> Any:
    """Compatibility wrapper; real mode always requires a task checkpoint."""
    if use_mock:
        embed_dim, _ = _model_dims(model_config)
        return _MockPredictionHead(head_type, embed_dim=embed_dim)
    if task is None:
        raise ValueError("A task name is required to load a fine-tuned head")
    return load_task_head(task, head_type, model_config=model_config)


def load_secondary_structure_utils():
    repo_path = get_repo_path()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    try:
        from rinalmo.utils.sec_struct import (
            prob_mat_to_sec_struct,
            ss_f1,
            ss_precision,
            ss_recall,
        )

        return prob_mat_to_sec_struct, ss_precision, ss_recall, ss_f1
    except ImportError as exc:
        raise ImportError(f"Failed to import secondary structure utils: {exc}") from exc


def get_default_model_config() -> dict[str, Any]:
    return {
        "embed_dim": 1280,
        "num_blocks": 33,
        "alphabet": {
            "standard_tkns": [
                "A",
                "C",
                "G",
                "T",
                "I",
                "R",
                "Y",
                "K",
                "M",
                "S",
                "W",
                "B",
                "D",
                "H",
                "V",
                "N",
                "-",
            ],
            "special_tkns": ["<cls>", "<pad>", "<eos>", "<unk>", "<mask>"],
        },
    }
