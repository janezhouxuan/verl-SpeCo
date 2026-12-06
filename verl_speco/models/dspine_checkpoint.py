# Copyright 2026 The verl-SpeCo contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Load DSpine training checkpoints and export a BF16 draft for serving."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .dflash.configuration_dflash import is_dspine_config

# The rollout target supplies the vocabulary embedding and the output head. Only
# the embedding is registered on the SpeCo draft model itself.
_TARGET_EMBEDDING = "embed_tokens.weight"
_VERSIONS = (
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
)
_TERMINAL_WEIGHT = "selected_prefix_bridge.out.weight"


def _validate_control_tensors(state: dict[str, torch.Tensor]) -> None:
    for name in _VERSIONS:
        value = state.get(name)
        if (
            value is None
            or value.dtype != torch.int64
            or value.shape != ()
            or value.item() != 1
        ):
            raise ValueError(f"DSpine requires scalar int64 {name}=1")
    terminal = state.get(_TERMINAL_WEIGHT)
    if terminal is None or torch.count_nonzero(terminal).item() != 0:
        raise ValueError(
            f"DSpine terminal-disabled checkpoints require a zero {_TERMINAL_WEIGHT}"
        )


def _validate_shapes(
    state: dict[str, torch.Tensor], expected: dict[str, torch.Size]
) -> None:
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(
            f"DSpine checkpoint key mismatch: missing={missing}, unexpected={unexpected}"
        )
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or expected[name] != tensor.shape:
            raise ValueError(
                f"DSpine checkpoint shape mismatch for {name}, expected {tuple(expected[name])}"
            )
        if name not in _VERSIONS and not tensor.is_floating_point():
            raise ValueError(
                f"DSpine checkpoint weight {name} must be floating point, got {tensor.dtype}"
            )


def dspine_runtime_state(
    draft_state: dict[str, torch.Tensor],
    expected_shapes: dict[str, torch.Size] | None = None,
) -> dict[str, torch.Tensor]:
    """Project the unwrapped training draft state onto the full runtime checkpoint."""
    state = {
        name: value for name, value in draft_state.items() if name != _TARGET_EMBEDDING
    }
    if expected_shapes is not None:
        _validate_shapes(state, expected_shapes)
    _validate_control_tensors(state)
    return state


def _load_shard(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


def _read_checkpoint(directory: Path) -> dict[str, torch.Tensor]:
    formats = ("model.safetensors", "pytorch_model.bin")
    entries = [
        path
        for filename in formats
        for path in (directory / filename, directory / f"{filename}.index.json")
        if path.is_file()
    ]
    if not entries:
        raise FileNotFoundError(f"No Hugging Face weights found in {directory}")
    if len(entries) != 1:
        raise ValueError(f"Ambiguous DSpine weight files in {directory}: {entries}")
    entry = entries[0]
    if entry.suffix != ".json":
        return _load_shard(entry)
    weight_map = json.loads(entry.read_text())["weight_map"]
    by_file: dict[str, set[str]] = {}
    for name, filename in weight_map.items():
        by_file.setdefault(filename, set()).add(name)
    state = {}
    for filename, expected in by_file.items():
        shard = _load_shard(directory / filename)
        if set(shard) != expected:
            raise ValueError(
                f"DSpine index and shard disagree for {filename}: {sorted(set(shard) ^ expected)}"
            )
        state.update(shard)
    return state


def load_dspine_checkpoint(
    draft_model: torch.nn.Module, model_path: str | Path, *, assign: bool = False
) -> None:
    """Load only a complete DSpine checkpoint, with no aliasing or partial-key fallback.

    ``assign=True`` allows CPU validation on a meta model backed by safetensors
    memory maps. Training uses normal in-place loading into the model's dtype.
    """
    directory = Path(model_path)
    config = json.loads((directory / "config.json").read_text())
    if not is_dspine_config(config) or config.get("model_type") != "qwen3":
        raise ValueError(f"Expected a Qwen3 DSpineDraftModel checkpoint in {directory}")
    state = _read_checkpoint(directory)
    expected = dict(draft_model.state_dict())
    embedding = expected.pop(_TARGET_EMBEDDING)
    shapes = {name: tensor.shape for name, tensor in expected.items()}
    _validate_shapes(state, shapes)
    _validate_control_tensors(state)
    # Satisfy strict loading with the existing target-owned embedding. A plain
    # DFlash checkpoint can never get here even if its backbone is identical.
    state[_TARGET_EMBEDDING] = embedding
    draft_model.load_state_dict(state, strict=True, assign=assign)
    # Persist only the small shape manifest as a Python attribute. It is still
    # available after sharding, without a second all-gather at publish time.
    draft_model.dspine_runtime_shapes = shapes


def export_dspine_checkpoint(source: Path, destination: Path) -> None:
    """Write one BF16 safetensors file while preserving the full-precision resume checkpoint."""
    from .dspine import DSpineConfig, DSpineDraftModel

    if destination.exists():
        raise FileExistsError(f"Choose a new directory for the serving export: {destination}")
    metadata = source / "metadata.json"
    if metadata.is_file() and json.loads(metadata.read_text()).get("complete") is not True:
        raise ValueError(f"Incomplete training checkpoint: {source}")
    config = DSpineConfig.from_pretrained(source)
    # The target owns the embedding. A meta model validates draft shapes without
    # allocating a target-sized embedding or an additional copy of the backbone.
    with torch.device("meta"):
        model = DSpineDraftModel(config)
    load_dspine_checkpoint(model, source, assign=True)
    state = dspine_runtime_state(model.state_dict(), model.dspine_runtime_shapes)
    weights = {
        name: tensor.bfloat16().contiguous() if tensor.is_floating_point() else tensor
        for name, tensor in state.items()
    }
    raw_config = json.loads((source / "config.json").read_text())
    raw_config["architectures"] = config.architectures
    raw_config["torch_dtype"] = "bfloat16"
    if "dtype" in raw_config:
        raw_config["dtype"] = "bfloat16"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "draft"
        stage.mkdir()
        save_file(weights, stage / "model.safetensors", metadata={"format": "pt"})
        (stage / "config.json").write_text(json.dumps(raw_config, indent=2) + "\n")
        stage.rename(destination)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=export_dspine_checkpoint.__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_dspine_checkpoint(args.source, args.destination)
