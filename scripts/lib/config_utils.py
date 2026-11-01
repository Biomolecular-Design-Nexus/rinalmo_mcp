"""Configuration loading and precedence for the RiNALMo MCP scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .path_utils import resolve_allowed_path


ENV_KEYS = {
    "RINALMO_MODEL_NAME": ("model_name", str),
    "RINALMO_DEVICE": ("device", str),
    "RINALMO_BATCH_SIZE": ("batch_size", int),
    "RINALMO_USE_AMP": ("use_amp", lambda value: value.lower() in {"1", "true", "yes"}),
    "RINALMO_OUTPUT_FORMAT": ("output_format", str),
    "RINALMO_USE_MOCK": ("use_mock", lambda value: value.lower() in {"1", "true", "yes"}),
    "RINALMO_CHECKPOINT": ("checkpoint_path", str),
    "RINALMO_SPLICE_SITE_TYPE": ("splice_site_type", str),
    "RINALMO_CLASS_MAP_FILE": ("class_map_file", str),
}

IGNORED_METADATA_KEYS = {"_description", "_source"}


def _flatten(raw: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    flat: dict[str, Any] = {}
    ignored: list[str] = []

    model = raw.get("model")
    if isinstance(model, Mapping):
        if "name" in model:
            flat["model_name"] = model["name"]
        if "device" in model:
            flat["device"] = model["device"]
        if "use_mock" in model:
            flat["use_mock"] = model["use_mock"]
        ignored.extend(f"model.{key}" for key in model if key not in {"name", "device", "use_mock"})

    processing = raw.get("processing")
    if isinstance(processing, Mapping):
        if "batch_size" in processing:
            flat["batch_size"] = processing["batch_size"]
        if "use_amp" in processing:
            flat["use_amp"] = processing["use_amp"]
        if "max_sequences_per_file" in processing:
            flat["max_sequences_per_file"] = processing["max_sequences_per_file"]
        ignored.extend(
            f"processing.{key}"
            for key in processing
            if key not in {"batch_size", "use_amp", "max_sequences_per_file"}
        )

    analysis = raw.get("analysis")
    if isinstance(analysis, Mapping):
        if "similarity_analysis" in analysis:
            flat["similarity_analysis"] = analysis["similarity_analysis"]
        ignored.extend(
            f"analysis.{key}"
            for key in analysis
            if key != "similarity_analysis"
        )

    tasks = raw.get("tasks")
    if isinstance(tasks, Mapping):
        enabled = [name for name, value in tasks.items() if value is True]
        if enabled:
            flat["tasks"] = enabled
        if any(not isinstance(value, bool) for value in tasks.values()):
            ignored.extend(f"tasks.{key}" for key in tasks)

    output = raw.get("output")
    if isinstance(output, Mapping):
        if "format" in output:
            flat["output_format"] = output["format"]
        ignored.extend(f"output.{key}" for key in output if key != "format")

    prediction = raw.get("prediction")
    if isinstance(prediction, Mapping):
        if "thresholds" in prediction:
            flat["thresholds"] = prediction["thresholds"]
        if "include_contact_maps" in prediction:
            flat["include_contact_maps"] = prediction["include_contact_maps"]
        ignored.extend(
            f"prediction.{key}"
            for key in prediction
            if key not in {"thresholds", "include_contact_maps"}
        )

    # Legacy flat keys remain accepted for compatibility with existing custom files.
    for key in (
        "model_name",
        "device",
        "batch_size",
        "use_amp",
        "output_format",
        "thresholds",
        "include_contact_maps",
        "use_mock",
        "tasks",
        "similarity_analysis",
        "max_sequences_per_file",
        "checkpoint_path",
        "splice_site_type",
        "class_map_file",
    ):
        if key in raw and not (key == "tasks" and isinstance(raw[key], Mapping)):
            flat[key] = raw[key]

    for key in raw:
        if key in IGNORED_METADATA_KEYS or key in {
            "model",
            "processing",
            "output",
            "prediction",
            "tasks",
            "analysis",
            "performance",
            "evaluation",
            "file_handling",
            "debug",
        }:
            continue
        if key not in flat:
            ignored.append(key)

    ignored.extend(
        f"{section}.{key}"
        for section in ("performance", "evaluation", "file_handling", "debug")
        if isinstance(raw.get(section), Mapping)
        for key in raw[section]
    )
    return flat, sorted(set(ignored))


def load_config(path: str | Path | None) -> dict[str, Any]:
    """Load a nested config template and return its effective flat keys."""
    if path is None:
        return {}
    config_path = resolve_allowed_path(path, must_exist=True)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config file must contain a JSON object")
    flat, ignored = _flatten(raw)
    if ignored:
        flat["_ignored_config_keys"] = ignored
    return flat


def _env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for name, (key, parser) in ENV_KEYS.items():
        value = env.get(name)
        if value is None or value == "":
            continue
        try:
            overrides[key] = parser(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid environment value for {name}: {value!r}") from exc
    return overrides


def build_config(
    config_file: str | Path | None = None,
    *,
    defaults: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    explicit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge defaults < JSON config < environment < explicit arguments."""
    merged = dict(defaults or {})
    merged.update(load_config(config_file))
    merged.update(_env_overrides(os.environ if env is None else env))
    merged.update({key: value for key, value in (explicit or {}).items() if value is not None})
    return merged
