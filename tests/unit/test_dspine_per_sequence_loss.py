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

"""Check physical batches against individual rows of different lengths."""

import torch

from verl_speco.backends.dspine_objective import dspine_loss, prepare_blocks


def test_segmented_loss_matches_independent_sequences():
    rng = torch.Generator().manual_seed(508)
    n, dim, vocab = 13, 8, 17
    hidden = torch.randn(n, dim, generator=rng, requires_grad=True)
    refined = torch.randn(n, dim, generator=rng, requires_grad=True)
    features = torch.randn(2, n, 5, generator=rng, requires_grad=True)
    teacher = torch.randn(n, dim, generator=rng)
    codes = torch.randn(n, 5, generator=rng)
    head = torch.randn(vocab, dim, generator=rng)
    # Mixture of in-shortlist and out-of-shortlist positions, with unequal
    # row lengths and a third sequence containing no supervised token pairs.
    targets = (hidden.detach() @ head.T).argmax(-1)
    targets[::3] = (hidden.detach() @ head.T).argmin(-1)[::3]
    slots = 1 + torch.arange(n) % 3
    active = torch.ones(n, dtype=torch.bool)
    active[[2, 11, 12]] = False
    sequence_ids = torch.tensor([0] * 4 + [1] * 7 + [2] * 2)

    def loss(index, **grouping):
        return dspine_loss(
            hidden[index], refined[index], features[:, index], codes[index],
            teacher[index], targets[index], slots[index], active[index], head,
            block_size=4, top_k=3, chunk_size=4, gamma=2.0, alignment_beta=0.7,
            refinement_weight=1.0, **grouping,
        )

    grouped, diagnostics = loss(slice(None), sequence_ids=sequence_ids, num_sequences=3)
    separate = [loss(sequence_ids == i) for i in range(3)]
    serial = sum(total for total, _ in separate)
    torch.testing.assert_close(grouped, serial)
    for key, value in diagnostics.items():
        torch.testing.assert_close(value, sum(stats[key] for _, stats in separate))
    inputs = (hidden, refined, features)
    for actual, expected in zip(torch.autograd.grad(grouped, inputs), torch.autograd.grad(serial, inputs)):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_ragged_anchor_sampling_matches_unpadded_with_full_coverage():
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [8, 7, 6, 0, 0, 0]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    label_mask = attention.clone()
    label_mask[:, 0] = 0
    batch = prepare_blocks(ids, label_mask, attention, 8, 4, 12)
    for i, length in enumerate([6, 3]):
        row = (slice(i, i + 1), slice(None, length))
        single = prepare_blocks(ids[row], label_mask[row], attention[row], 8, 4, 12)
        keep = batch.keep[i]
        torch.testing.assert_close(batch.anchors[i, keep], single.anchors[0])
        torch.testing.assert_close(batch.scored[i, keep], single.scored[0])
        assert not batch.scored[i, ~keep].any()
        selected = batch.scored[i]
        torch.testing.assert_close(batch.target_ids[i, selected], single.target_ids[single.scored])
