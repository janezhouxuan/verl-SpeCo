# Train a Qwen3-8B DSpine drafter on four Ascend 910Bs

Last updated: 12/06/2026

Use a frozen Qwen3-8B to capture features on one NPU, release that device, then train the drafter with four DDP ranks. The RFC integration check saves after one optimizer update, resumes for one more update, exports BF16 serving weights and cold-loads the export. The two updates exercise the training pipeline. Use a fully trained checkpoint for quality or throughput comparisons. [RFC #175](https://github.com/verl-project/verl-SpeCo/issues/175)

## Set up

Run the commands from the SpeCo repository root. Set the following absolute paths in **both** terminals. Use a fresh work directory for each independent run and a filesystem visible to all four ranks.

```bash
export ENTRY="$PWD/examples/run_qwen3-8b_drafter_dspine_separate_training.sh"
export TARGET=/models/Qwen3-8B
export DRAFT=/models/Qwen3-8B-DSpine-b16
export DATA=/data/train.tokens.jsonl
export WORK=/data/dspine-standalone-01
export FEATURES="$WORK/features" HIDDEN_DIR="$WORK/transfer" RUN="$WORK/training"
export MAX_LEN=1024 SEED=42 PORT=8000
mkdir -p "$WORK"
```

Use a training environment with SpeCo, verl, Transformers, Safetensors and a working PyTorch/torch-npu/HCCL stack. The capture process needs vLLM-Ascend with `extract_hidden_states` and `ExampleHiddenStatesConnector`. The replay client uses the OpenAI Python SDK. The four-card 910B reference deployment used verl 0.8.0, PyTorch/torch-npu 2.10.0, and vLLM / vLLM-Ascend source revisions `dc68bd8c` / `8214d19f`. Its DSpine **generation** support came from a separate runtime adapter. Training, capture and serving can use different environments with access to the same files.

Use the frozen target's tokenizer to prepare JSONL rows with equal-length `input_ids` and `loss_mask`. Give prompt tokens mask 0 and assistant response tokens mask 1. The capture window starts at the front of each row in this example. Include at least 32 rows with a pair of consecutive supervised tokens inside that window.

## Capture and check features

In terminal A, start the target on one allocated device.

```bash
CAPTURE_DEVICES=0 bash "$ENTRY" capture-server
```

In terminal B, wait until the health request succeeds, then replay the sequences.

```bash
curl --fail --silent --show-error "http://127.0.0.1:$PORT/v1/models"
LIMIT=32 EXTRACT_BATCH=2 bash "$ENTRY" extract
wc -l "$FEATURES/manifest.jsonl"
```

Expect 32 records for the input above. For a full dataset, run capture and extraction with a fresh feature directory and `LIMIT=0`, and set the same `MAX_LEN` in both terminals. Size the persistent store first. Six BF16 vectors of width 4,096 use about 48 KiB per retained token before file overhead. `HIDDEN_DIR` holds the connector's temporary tensors. `FEATURES` holds the complete training store, including token IDs and supervision masks. Keep this directory through resume. A retry of extraction needs a fresh `FEATURES` path.

For the released b16 configuration the extractor captures five intermediate layers in draft-config order. Decoder layer `i` is capture output `i + 1`. It also takes the target's last residual and applies the target final norm once. The training objective uses the saved feature at token position `t` to supervise the token at `t + 1`. The input masks use the original token positions.

In terminal A, stop the server with Ctrl+C and release NPU 0. In terminal B, check the first two records against the frozen target before training.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=. python examples/dspine/check_features.py \
  --target "$TARGET" --draft "$DRAFT" --features "$FEATURES" \
  --data "$DATA" --device npu:0 --samples 2
```

## Train, save, and resume

The example below starts from the released draft. To initialize from scratch instead, run the following optional commands **before the first training step**. `scratch` uses the draft architecture and initializes the frozen token codebook from the target LM head on CPU. The new directory becomes the training input.

```bash
export INIT_DIR="$WORK/scratch-init"
bash "$ENTRY" scratch
export DRAFT="$INIT_DIR"
```

Run the following in terminal B. Each optimizer step uses one sequence per rank, four in total. Use the same feature store, target, device order, seed, batch size and schedule on restart.

```bash
export TRAIN_DEVICES=0,1,2,3 BATCH_PER_RANK=1 ANCHORS=2
export SCHEDULE_STEPS=100 SAVE_EVERY=1
STEPS=1 bash "$ENTRY" train
DRAFT="$RUN/offline/draft_step_1" STEPS=2 bash "$ENTRY" train
```

`STEPS` is the **total** number of optimizer updates. The second command should restore step 1 and finish at step 2. Each complete training checkpoint contains draft weights, optimizer state and the standalone data cursor. The target supplies the embeddings and output head. Keep the original checkpoint directory for each resume.

The original four-card standalone job used a teacher on device 0 and three training ranks on devices 1–3. Here, capture finishes before DDP reads the saved store, so all four devices can train. For a longer run, set `STEPS`, `SCHEDULE_STEPS`, `LR`, `ANCHORS`, `MAX_LEN` and `BATCH_PER_RANK` for the chosen budget before starting. With three training devices `TRAIN_DEVICES=1,2,3` starts three ranks. For example, a physical batch of 16 per rank then gives 48 sequences per update. Use `DSPINE_ANCHOR_CHUNK` to process the sampled anchors in smaller forward passes when the attention mask exceeds device memory. For example, the production recipe allowed up to 512 anchors and used chunks of 8. `SCHEDULE_STEPS` sets the horizon for teacher-code replacement. Configure the learning-rate schedule separately through the shared trainer overrides.

## Export and cold-load on Ascend

Export to a new directory in the training environment.

```bash
export EXPORT_DIR="$WORK/export-bf16"
DRAFT="$RUN/offline/draft_step_2" bash "$ENTRY" export
```

The serving directory contains the Qwen3 DSpine configuration and drafter-owned tensors in the runtime layout, including the codebook and integer format markers. Use this export with the **same target** in a fresh serving process.

On the four-card deployment, the DSpine-capable vLLM-Ascend adapter dispatches `method=dflash` plus `architectures=["DSpineDraftModel"]` to `AscendDSpineProposer`. With that adapter installed in the serving environment, the following starts a one-NPU smoke server. If the deployment stages the adapter per process, prefix the `vllm serve` command with `python "$OVERLAY" run --`, where `OVERLAY` points to that deployment’s `examples/dspine/ascend_910b/overlay.py`. The KV-cache page size is 128 for this attention backend. The b16 draft block contains one anchor and up to 15 proposed tokens.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0 VLLM_USE_V2_MODEL_RUNNER=0
SPEC=$(python -c 'import json, os; print(json.dumps({"method":"dflash","model":os.environ["EXPORT_DIR"],"num_speculative_tokens":15,"draft_sample_method":"greedy"}))')
vllm serve "$TARGET" --served-model-name target --host 127.0.0.1 --port 8001 \
  --tensor-parallel-size 1 --dtype bfloat16 --enforce-eager --block-size 128 \
  --max-model-len 512 --max-num-seqs 1 --gpu-memory-utilization 0.65 \
  --no-enable-prefix-caching --no-enable-chunked-prefill --speculative-config "$SPEC"
```

From a second terminal, check a generation after the server is ready.

```bash
curl --fail --silent --show-error http://127.0.0.1:8001/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"target","prompt":"Explain why the Moon has phases.","temperature":0,"max_tokens":64}'
```

For a comparison, start a fresh target-only server with the same arguments, omitting `--speculative-config "$SPEC"`. Use identical prompts, sampling settings, warm-up and concurrency. On the DSpine server, confirm the worker selected the DSpine proposer and collect deltas in verification rounds, proposed draft tokens and accepted draft tokens across the measured requests. Report **mean acceptance length** as `1 + accepted / rounds`, **draft acceptance rate** as `accepted / proposed`, and **output throughput** as generated tokens divided by elapsed generation time. For a greedy parity check, compare token IDs per prompt and report the first differing position if present.
