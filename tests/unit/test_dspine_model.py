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
"""Regression tests for DSpine's block boundaries, exact writes and gradients."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from verl_speco.models.dspine import DSpineConfig, DSpineDraftModel


@pytest.fixture
def model():
    torch.manual_seed(305)
    config = DSpineConfig(
        hidden_size=12,
        num_hidden_layers=2,
        num_target_layers=5,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=20,
        vocab_size=24,
        max_position_embeddings=32,
        block_size=4,
        dflash_config={
            "draft_block_causal": True,
            "selected_prefix_feature_writes": True,
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_terminal": False,
            "selected_prefix_feature_layers": [1, 2],
            "selected_prefix_code_bridge": {"code_size": 6, "rank": 4, "eps": 1e-6},
            "selected_prefix_last_write_refine": {
                "kind": "exact_sender",
                "head_topk": 4,
            },
            "target_layer_ids": [1, 3],
            "mask_token_id": 23,
        },
    )
    model = DSpineDraftModel(config)
    with torch.no_grad():
        # A trained checkpoint has a unit-vector token codebook and nonzero writes.
        b = model.selected_prefix_bridge
        b.codebook.copy_(
            torch.nn.functional.normalize(torch.randn_like(b.codebook), dim=-1)
        )
        b.feature_write_weights.normal_(std=0.2)
    model.freeze_embedding()
    return model


def test_forward_is_causal_and_blocks_are_independent(model):
    ids = torch.tensor([[2, 23, 23, 23, 8, 23, 23, 23]])
    positions = torch.tensor([[1, 2, 3, 4, 4, 5, 6, 7]])
    ctx_pos = torch.arange(5)[None]
    ctx = torch.randn(1, 5, 12)
    original = model(ids, ctx, positions, ctx_pos)
    # Change the final slot in block one and the entire anchor of block two.
    changed_ids = ids.clone()
    changed_ids[0, [3, 4]] = torch.tensor([7, 14])
    changed = model(changed_ids, ctx, positions, ctx_pos)
    torch.testing.assert_close(original[:, :3], changed[:, :3], rtol=0, atol=0)
    # Context tokens at or after the first anchor must be invisible to block one.
    ctx[:, 1:] += 2
    changed = model(ids, ctx, positions, ctx_pos)
    torch.testing.assert_close(original[:, :4], changed[:, :4], rtol=0, atol=0)
    assert not torch.allclose(original[:, 4:], changed[:, 4:])


def test_exact_sender_reconstructs_teacher_forced_last_write_and_backpropagates(model):
    ids = torch.tensor([[5, 23, 23, 23, 11, 23, 23, 23]])
    labels = torch.tensor([[[5, 3, 0, 8], [11, 7, 8, 4]]])
    predecessors = torch.cat([labels[..., :1], labels[..., :-1]], dim=-1)
    mask = torch.ones((1, 2), dtype=torch.bool)
    positions = torch.tensor([[0, 1, 2, 3, 2, 3, 4, 5]])
    ctx_pos = torch.arange(3)[None]
    ctx = model.extract_context_feature([torch.randn(1, 3, 12) for _ in range(2)])
    output = model(
        ids,
        ctx,
        positions,
        ctx_pos,
        block_token_ids=labels,
        replace_masks={2: mask},
        return_dspine_output=True,
        refine_predecessor_ids=predecessors.flatten(1),
    )
    assert output.layer_features.shape == (2, 1, 8, 6)
    exact = output.refined_hidden.view(1, 2, 4, 12)[..., 1:, :]
    hidden = output.hidden_states.view(1, 2, 4, 12)
    torch.testing.assert_close(exact, hidden[..., 1:, :])
    anchors = model.norm(output.pre_injection[:, ::4])
    torch.testing.assert_close(hidden[:, :, 0], anchors)
    teacher = torch.randn_like(output.hidden_states)
    loss = (output.refined_hidden * teacher).sum() + output.layer_features.sum()
    loss.backward()
    bridge = model.selected_prefix_bridge
    for p in [
        model.fc.weight,
        model.layers[0].self_attn.q_proj.weight,
        bridge.read_weight,
        bridge.early_read_weights,
        bridge.feature_write_weights,
        bridge.gate.weight,
        bridge.gate.bias,
        bridge.prev.weight,
        bridge.predecessor_gate.weight,
    ]:
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    assert model.embed_tokens.weight.grad is None and bridge.codebook.grad is None


def test_qwen3_serving_config_round_trip(model, tmp_path):
    model.save_pretrained(tmp_path)
    loaded = DSpineConfig.from_pretrained(tmp_path)
    assert loaded.architectures == ["DSpineDraftModel"]
    assert loaded.model_type == "qwen3"
    assert loaded.dflash_config == model.config.dflash_config
    assert loaded.target_hidden_size == 12 and loaded.target_layer_ids == [1, 3]


def test_serving_export_keeps_resume_weights_and_int64_markers(model, tmp_path):
    import json

    from safetensors.torch import load_file

    from verl_speco.models.dspine_checkpoint import (
        dspine_runtime_state,
        export_dspine_checkpoint,
        load_dspine_checkpoint,
    )

    source = tmp_path / "draft_step_4"
    output = tmp_path / "serving"
    state = dspine_runtime_state(model.state_dict())
    model.save_pretrained(source, state_dict=dict(state), max_shard_size="1KB")
    metadata = source / "metadata.json"
    metadata.write_text('{"complete": false}')
    with pytest.raises(ValueError, match="Incomplete training checkpoint"):
        export_dspine_checkpoint(source, output)
    assert not output.exists()
    metadata.write_text('{"complete": true}')
    export_dspine_checkpoint(source, output)
    assert {path.name for path in output.iterdir()} == {"config.json", "model.safetensors"}
    assert json.loads((output / "config.json").read_text())["torch_dtype"] == "bfloat16"
    saved = load_file(output / "model.safetensors")
    assert saved.keys() == state.keys()
    for name, value in state.items():
        reference = value.bfloat16() if value.is_floating_point() else value
        torch.testing.assert_close(saved[name], reference, atol=0, rtol=0)
    resumed = type(model)(model.config)
    load_dspine_checkpoint(resumed, source)
    torch.testing.assert_close(resumed.fc.weight, model.fc.weight, atol=0, rtol=0)
    with pytest.raises(FileExistsError):
        export_dspine_checkpoint(source, output)


def test_mixed_batch_normalizer_matches_separate_rank_batches(model):
    from verl_speco.backends.dspine_training_model import DSpineTrainingModel

    config = model.config.dflash_config
    config["selected_prefix_feature_teacher_schedule"] = {"kind": "block_bernoulli"}
    config["selected_prefix_feature_teacher_layers"] = []
    config["selected_prefix_feature_gt_training"] = False
    config["selected_prefix_last_write_refine"]["weight"] = 1.0
    trainer = DSpineTrainingModel(model, {"dflash_num_anchors": 8}).eval()
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    mask = torch.tensor([[1, 1, 1], [0, 1, 0]])
    hidden = torch.randn(2, 3, 24)
    last = torch.randn(2, 3, 12)
    head = torch.randn(24, 12)

    def loss(rows):
        with torch.no_grad():
            return trainer(
                ids[rows], ids[rows], mask[rows], torch.ones_like(ids[rows]),
                hidden[rows], last[rows], head, 0,
            )

    both = loss(slice(None))
    first, empty = loss(slice(0, 1)), loss(slice(1, 2))
    for key in ("total_local_ploss", "local_num_tokens"):
        torch.testing.assert_close(both[key], first[key] + empty[key])
    assert both["local_num_tokens"] == 1 and empty["local_num_tokens"] == 0


def test_trained_checkpoint_roundtrip_and_sharded_import(model, tmp_path):
    from verl_speco.models.dspine_checkpoint import (
        dspine_runtime_state,
        load_dspine_checkpoint,
    )

    bridge = model.selected_prefix_bridge
    before = bridge.feature_write_weights.detach().clone()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-3
    )
    hidden = torch.randn(1, 3, model.config.hidden_size)
    exact_sender = torch.tensor([[1, 8, 3]])
    # Differentiate through the actual final independent write, then check the
    # updated parameter survives sharding, strict import and runtime export.
    y = model.refine(hidden, exact_sender)
    torch.nn.functional.mse_loss(y, torch.randn_like(y)).backward()
    optimizer.step()
    assert not torch.equal(before, bridge.feature_write_weights)
    source_dir = tmp_path / "trained"
    source = dspine_runtime_state(model.state_dict())
    model.save_pretrained(source_dir, state_dict=dict(source), max_shard_size="1KB")
    assert (source_dir / "model.safetensors.index.json").exists()
    restored = type(model)(model.config)
    embedding = restored.embed_tokens.weight.detach().clone()
    load_dspine_checkpoint(restored, source_dir)
    torch.testing.assert_close(restored.embed_tokens.weight, embedding, rtol=0, atol=0)
    torch.testing.assert_close(
        restored.refine(hidden, exact_sender),
        model.refine(hidden, exact_sender),
        rtol=0,
        atol=0,
    )
    for key, tensor in dspine_runtime_state(restored.state_dict()).items():
        torch.testing.assert_close(tensor, source[key], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("corruption", "error"),
    [
        ("missing_bridge", "missing="),
        ("bad_shape", "shape mismatch"),
        ("extra_key", "unexpected="),
        ("bad_version", "scalar int64"),
        ("nonzero_terminal", "terminal-disabled"),
        ("wrong_arch", "DSpineDraftModel checkpoint"),
    ],
)
def test_strict_dspine_checkpoint_rejects_corruption_before_copy(
    model, tmp_path, corruption, error
):
    import json

    from safetensors.torch import save_file

    from verl_speco.models.dspine_checkpoint import (
        dspine_runtime_state,
        load_dspine_checkpoint,
    )

    model.config.save_pretrained(tmp_path)
    state = dspine_runtime_state(model.state_dict())
    if corruption == "missing_bridge":
        del state["selected_prefix_bridge.gate.bias"]
    elif corruption == "bad_shape":
        state["fc.weight"] = state["fc.weight"][:1].clone()
    elif corruption == "extra_key":
        state["lm_head.weight"] = torch.ones(2, 3)
    elif corruption == "bad_version":
        state["last_write_refine_version"] = torch.tensor(1.0)
    elif corruption == "nonzero_terminal":
        state["selected_prefix_bridge.out.weight"] = torch.ones_like(
            state["selected_prefix_bridge.out.weight"]
        )
    elif corruption == "wrong_arch":
        config_path = tmp_path / "config.json"
        config = json.loads(config_path.read_text())
        config["architectures"] = ["DFlashDraftModel"]
        config["dflash_config"].pop("selected_prefix_code_bridge")
        config_path.write_text(json.dumps(config))
    before = model.norm.weight.detach().clone()
    state["norm.weight"] = before + 10
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=error):
        load_dspine_checkpoint(model, tmp_path)
    assert torch.equal(model.norm.weight, before)


def test_dflash_config_refuses_dspine_checkpoint(model, tmp_path):
    from verl_speco.models.dflash import DFlashConfig

    model.config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="speculative_algorithm=DSPINE"):
        DFlashConfig.from_dflash_pretrained(tmp_path)


def test_original_qwen3_dspine_architecture_loads_and_exports(model, tmp_path):
    import json

    from safetensors.torch import save_file

    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.dflash import DFlashConfig
    from verl_speco.models.dspine.scratch import create_scratch_init
    from verl_speco.models.dspine_checkpoint import (
        dspine_runtime_state,
        load_dspine_checkpoint,
    )

    released = tmp_path / "released"
    model.config.save_pretrained(released)
    config_file = released / "config.json"
    raw = json.loads(config_file.read_bytes())
    raw["architectures"] = ["DFlashDraftModel"]  # Original Tencent b16 release.
    config_file.write_text(json.dumps(raw))
    assert isinstance(AutoDraftModelConfig.from_file(config_file), DSpineConfig)
    with pytest.raises(ValueError, match="speculative_algorithm=DSPINE"):
        DFlashConfig.from_dflash_pretrained(released)
    state = dspine_runtime_state(model.state_dict())
    save_file(state, released / "model.safetensors")
    load_dspine_checkpoint(model, released)

    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3",
            "hidden_size": 12,
            "vocab_size": 24,
            "num_hidden_layers": 5,
        })
    )
    save_file({"lm_head.weight": torch.randn(24, 12)}, target / "model.safetensors")
    output = tmp_path / "scratch"
    for _ in range(2):
        initialized = create_scratch_init(target=target, draft_config=config_file, output=output)
        assert initialized == output
    runtime_config = json.loads((output / "config.json").read_bytes())
    assert runtime_config["architectures"] == ["DSpineDraftModel"]
    load_dspine_checkpoint(model, output)

    raw["dflash_config"] = {"mask_token_id": 23, "target_layer_ids": [1, 3]}
    config_file.write_text(json.dumps(raw))
    assert type(AutoDraftModelConfig.from_file(config_file)) is DFlashConfig
