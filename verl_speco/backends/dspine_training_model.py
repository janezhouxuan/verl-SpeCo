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
"""Train Tencent's Qwen3 DSpine drafter on target hidden-state captures."""

import os

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from verl_speco.backends.dspine_objective import (
    causal_block_visibility,
    dspine_loss,
    prepare_blocks,
    replacement_probability,
)


class DSpineTrainingModel(nn.Module):
    def __init__(self, draft_model, training):
        super().__init__()
        self.draft_model = draft_model
        config = draft_model.config
        spec = config.dflash_config
        self.block_size = int(config.block_size)
        self.num_anchors = int(training.get("dflash_num_anchors", 512))

        self.anchor_chunk = int(os.environ.get("DSPINE_ANCHOR_CHUNK", "0"))
        if self.anchor_chunk < 0:
            raise ValueError("DSPINE_ANCHOR_CHUNK must be zero or a positive integer")
        self._logged_chunked_forward = False
        if self.anchor_chunk:
            print(
                f"DSPINE_ANCHOR_CONFIG sampled_cap={self.num_anchors} "
                f"physical_chunk={self.anchor_chunk} block_size={self.block_size}",
                flush=True,
            )
        self.gamma = float(training.get("dflash_loss_decay_gamma", 7.0))
        self.chunk_size = int(training.get("dspine_projection_chunk_size", 32))
        horizon = training.get("dspine_schedule_steps")
        self.schedule_steps = int(
            training.get("lr_decay_steps", 100) if horizon is None else horizon
        )
        self.warmup_steps = int(training.get("lr_warmup_steps", 0) or 0)
        if (
            min(self.num_anchors, self.chunk_size, self.schedule_steps) < 1
            or self.gamma <= 0
            or self.warmup_steps < 0
        ):
            raise ValueError(
                "Invalid DSpine anchor count, chunk size, decay, or schedule"
            )
        self.schedule = spec["selected_prefix_feature_teacher_schedule"]
        self.teacher_layers = spec["selected_prefix_feature_teacher_layers"]
        if self.schedule["kind"] != "block_bernoulli" or not set(
            self.teacher_layers
        ).issubset(spec["selected_prefix_feature_layers"]):
            raise ValueError(
                "DSpine requires block-Bernoulli replacement in valid feature layers"
            )
        self.use_teacher_codes = bool(spec["selected_prefix_feature_gt_training"])
        self.top_k = int(spec["selected_prefix_last_write_refine"]["head_topk"])
        self.refinement_weight = float(
            spec["selected_prefix_last_write_refine"]["weight"]
        )
        if self.top_k > config.vocab_size:
            raise ValueError("DSpine head_topk exceeds checkpoint vocabulary")

    def forward(
        self,
        input_ids,
        label_ids,
        label_mask,
        attention_mask,
        hidden_states,
        target_last_hidden_states,
        lm_head_weight,
        optimizer_step,
    ):
        model = self.draft_model
        bsz, ctx_len = input_ids.shape
        width = model.config.target_hidden_size
        if hidden_states.shape != (bsz, ctx_len, width * model.num_context_layers):
            raise ValueError(
                "DSpine requires all configured auxiliary layers in checkpoint order"
            )
        if target_last_hidden_states is None or target_last_hidden_states.shape != (
            bsz,
            ctx_len,
            width,
        ):
            raise ValueError(
                "DSpine requires normalized, aligned target_last_hidden_states"
            )
        if tuple(lm_head_weight.shape) != (model.config.vocab_size, model.hidden_size):
            raise ValueError("DSpine requires the full target vocabulary head")
        blocks = prepare_blocks(
            label_ids,
            label_mask,
            attention_mask,
            self.num_anchors,
            self.block_size,
            model.mask_token_id,
        )
        positions = blocks.positions.flatten(1)
        qlen = positions.shape[1]
        device = input_ids.device
        nblocks = blocks.anchors.shape[1]
        p = (
            replacement_probability(optimizer_step, self.schedule_steps, self.schedule)
            if self.training and self.use_teacher_codes
            else 0.0
        )
        # All logical anchors and teacher replacements are chosen once per update.
        selected = None
        if p > 0:
            selected = (torch.rand(blocks.keep.shape, device=device) < p) & blocks.keep

        context_feature = model.extract_context_feature(
            list(hidden_states.detach().split(width, dim=-1))
        )
        context_positions = torch.arange(ctx_len, device=device).expand(bsz, -1)
        context_valid = attention_mask.bool()

        def forward_blocks(context, start, stop):
            # Anchors share target context but never attend to another anchor's draft.
            # Build the mask inside the checkpoint to avoid saving any dense masks.
            group = slice(start, stop)
            group_positions = blocks.positions[:, group].flatten(1)
            group_len = group_positions.size(1)
            visible = causal_block_visibility(
                blocks.anchors[:, group], blocks.keep[:, group], context_valid, self.block_size
            )
            block_mask = dense = None
            if input_ids.is_cuda:
                from verl_speco.models.dflash.flex_attention import compile_friendly_create_block_mask

                block_mask = compile_friendly_create_block_mask(
                    visible, bsz, None, group_len, ctx_len + group_len, device
                )
            else:
                row = torch.arange(bsz, device=device)[:, None, None]
                query = torch.arange(group_len, device=device)[None, :, None]
                key = torch.arange(ctx_len + group_len, device=device)[None, None, :]
                dense = visible(row, None, query, key)[:, None]
            replace_masks = (
                {} if selected is None
                else {layer: selected[:, group] for layer in self.teacher_layers}
            )
            noisy_ids = blocks.noisy_ids[:, group].flatten(1)
            result = model(
                noisy_ids,
                context,
                group_positions,
                context_positions,
                block_mask=block_mask,
                dense_attention_mask=dense,
                block_token_ids=blocks.target_ids[:, group],
                replace_masks=replace_masks,
                return_dspine_output=True,
                refine_predecessor_ids=blocks.predecessors[:, group].flatten(1),
            )
            return result.hidden_states, result.refined_hidden, result.layer_features

        if self.anchor_chunk and nblocks > self.anchor_chunk:
            if not self._logged_chunked_forward:
                print(
                    f"DSPINE_ANCHOR_CHUNK_ACTIVE sampled_shape={nblocks} "
                    f"chunk={self.anchor_chunk} logical_step={optimizer_step}", flush=True,
                )
                self._logged_chunked_forward = True
            pieces = []
            for start in range(0, nblocks, self.anchor_chunk):
                stop = min(start + self.anchor_chunk, nblocks)
                if torch.is_grad_enabled():
                    # Explicit bounds survive backward recomputation. This attention path
                    # has no dropout and all random choices were made outside this closure.
                    piece = checkpoint(
                        forward_blocks, context_feature, start, stop,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    piece = forward_blocks(context_feature, start, stop)
                pieces.append(piece)
            hidden, refined, features = zip(*pieces)
            draft_hidden = torch.cat(hidden, dim=1)
            draft_refined = torch.cat(refined, dim=1)
            layer_features = torch.cat(features, dim=2)
        else:
            draft_hidden, draft_refined, layer_features = forward_blocks(context_feature, 0, nblocks)
        # Keep the original global refinement denominators and detached CE alignment
        # scale by evaluating a single loss over all the anchors in the sampled order.
        active_rows = blocks.scored.reshape(-1).nonzero(as_tuple=True)[0]
        # All ranks traverse the same model graph, even if the current rank's
        # batch contains no valid adjacent pair and contributes zero gradient.
        if active_rows.numel() == 0:
            active_rows = input_ids.new_zeros(1)
        row_batch = active_rows // qlen
        teacher_pos = (positions.reshape(-1)[active_rows] - 1).clamp(0, ctx_len - 1)
        targets = blocks.target_ids.reshape(-1)[active_rows]
        beta = (
            min(optimizer_step / self.warmup_steps, 1.0) if self.warmup_steps else 1.0
        )
        total, stats = dspine_loss(
            draft_hidden.flatten(0, 1)[active_rows],
            draft_refined.flatten(0, 1)[active_rows],
            layer_features.flatten(1, 2).index_select(1, active_rows),
            model.token_codes(targets),
            target_last_hidden_states[row_batch, teacher_pos],
            targets,
            active_rows % self.block_size,
            blocks.scored.reshape(-1)[active_rows],
            lm_head_weight,
            block_size=self.block_size,
            top_k=self.top_k,
            chunk_size=self.chunk_size,
            gamma=self.gamma,
            alignment_beta=beta,
            refinement_weight=self.refinement_weight,
            sequence_ids=row_batch if bsz > 1 else None,
            num_sequences=bsz,
        )
        # SpecForge reduces the summed objective per input sequence. Position
        # diagnostics remain normalized by the actual number of scored tokens.
        count = stats["count_per_position"]
        return {
            "total_local_ploss": total,
            "total_local_vloss": total.new_zeros(()),
            "local_num_tokens": blocks.keep.any(dim=1).sum(dtype=torch.float32),
            "p_weight": 1.0,
            "v_weight": 0.0,
            "accuracy": stats["correct_count"] / stats["eval_token_count"].clamp_min(1),
            "loss_per_position": stats["loss_sum_per_position"] / count.clamp_min(1),
            "acc_per_position": stats["correct_per_position"] / count.clamp_min(1),
            "count_per_position": count,
            "diagnostics": stats,
        }
