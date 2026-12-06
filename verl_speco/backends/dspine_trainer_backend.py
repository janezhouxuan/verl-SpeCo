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
"""SpeCo DSpine backend for target hidden-state supervision."""

from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.dspine_training_model import DSpineTrainingModel
from verl_speco.models.dspine import DSpineConfig, DSpineDraftModel
from verl_speco.models.dspine_checkpoint import load_dspine_checkpoint


class DSpineTrainerBackend(DFlashTrainerBackend):
    @property
    def model_type(self):
        return "dspine"

    def build_model(self):
        spec_path = self.config.rollout.drafter.model_path
        target_path = self.config.model.path
        training = self.config.rollout.drafter.training
        if training.get("mode", "offline") != "offline":
            raise ValueError("DSpine supports standalone offline training")
        config = DSpineConfig.from_pretrained(spec_path)
        self.mask_token_id = config.mask_token_id
        target_config = self._get_target_hf_config()
        text = getattr(target_config, "text_config", target_config)
        dimensions = (text.hidden_size, text.vocab_size, text.num_hidden_layers)
        if dimensions != (
            config.target_hidden_size,
            config.vocab_size,
            config.num_target_layers,
        ):
            raise ValueError(
                f"DSpine checkpoint dimensions disagree with target (hidden, vocab, layers)={dimensions}"
            )
        if training.get("use_logits", False) or training.get("packing", {}).get(
            "enable", False
        ):
            raise ValueError("DSpine requires unpacked target hidden-state supervision")
        if (
            int(training.get("dflash_block_size", config.block_size))
            != config.block_size
        ):
            raise ValueError("DSpine block size must match the draft checkpoint")

        draft_model = DSpineDraftModel(config)
        load_dspine_checkpoint(draft_model, spec_path)
        draft_model.load_embedding(target_path)
        draft_model.freeze_embedding()
        self.target_lm_head = self._build_target_lm_head(target_path, target_config)
        return DSpineTrainingModel(draft_model, training), config

    def preprocess_individual_items(self, items, device, model_config):
        for item in items:
            if item.get("hidden_states_layout") != "dflash_aux_plus_last":
                raise ValueError(
                    "DSpine requires dflash_aux_plus_last with normalized final target hidden states"
                )
            if item.get("last_hidden_state_norm") != "target_final_norm":
                raise ValueError(
                    "DSpine requires normalized final target hidden states"
                )
            layer_ids = item.get("target_layer_ids")
            if layer_ids is None or list(layer_ids) != list(
                model_config.target_layer_ids
            ):
                raise ValueError(
                    f"DSpine capture layer IDs {layer_ids} disagree with checkpoint {model_config.target_layer_ids}"
                )
        return super().preprocess_individual_items(items, device, model_config)

    def compute_loss(self, model, batch, _current_pad_size):
        if getattr(self, "use_ulysses_sp", False):
            raise NotImplementedError(
                "DSpine training does not support Ulysses sequence parallelism"
            )
        if batch.get("document_ids") is not None or batch.get(
            "last_hidden_state_norm"
        ) not in (None, "target_final_norm"):
            raise ValueError(
                "DSpine expects unpacked sequences with normalized final target hidden states"
            )
        if self.target_lm_head is None:
            raise ValueError("DSpine requires the frozen target lm_head")
        labels = batch.get("label_ids", batch["input_ids"])
        return model(
            input_ids=batch["input_ids"],
            label_ids=labels,
            label_mask=batch.get("label_mask", batch["loss_mask"]),
            attention_mask=batch["attention_mask"],
            hidden_states=batch["hidden_states"],
            target_last_hidden_states=batch.get("target_last_hidden_states"),
            lm_head_weight=self.target_lm_head.fc.weight,
            optimizer_step=batch["optimizer_step"],
        )
