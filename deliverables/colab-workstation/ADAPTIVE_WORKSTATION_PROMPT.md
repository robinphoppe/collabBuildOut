# Adaptive Colab workstation audit and implementation brief

Use one notebook for the pinned GPT-OSS 120B inference workload on compatible Colab hardware. Detect every assignment. Below the full A100 80 GB floor, display the measured GPU and the reason for stopping. The operator retains runtime disconnect and model shutdown. [Operator workflow](../../AGENTS.md)

## Baseline audit

| Area | What the existing artifacts establish |
| --- | --- |
| GPU-specific assumptions | The working notebook requires a G4 with 95,000–100,000 MiB and compute capability 12.0. The A100 cold-start notebook checks separate name, VRAM and compute-capability values. All four baseline notebooks embed identical package locks and model manifests. The working notebook and G4 16,384 notebook have identical source in 16 of 18 cells. [Working notebook](GeminiColab_Workstation.ipynb) · [A100 trial](GeminiColab_Workstation_A100_16384_Cold_Start.ipynb) |
| Memory and context | The pinned MXFP4 snapshot occupies approximately 60.8 GiB on disk before engine workspace and KV cache. The working profile serves one request at a time at 8,192 total tokens with 1,024 reserved for the completion. Both 16,384 and G4 32,768 have separate trial configurations. The runbooks report a G4 minimum of 2 MiB without phase timing, a G4 warm repeat at 5,146 MiB, and an A100 minimum of 19 MiB across 37 samples. Warm memory and KV capacity give limited evidence about cold-start headroom. [API contract](VLLM_API_INTEGRATION.md) · [G4 cold-start runbook](ORCHESTRATION_PROMPT_G4_16384_COLD_START.md) · [A100 retry prompt](RETRY_PROMPT_A100_16384_COLD_START.md) |
| Recovery | The working notebook saves schema-1 Drive snapshots with completed step labels and source and output IDs. Restore requires an exact checkpoint ID. The verified G4 closeout and same-session reconciliation covered saved outputs. The existing fresh-runtime acceptance gate, WS-14, remains `NOT_RUN`. The cold trials write receipts under `/content` for private export. [Daily operator guide](DAILY_OPERATOR_GUIDE.md) · [Startup evidence](STARTUP_PROMPT.md#evidence-index-for-this-prompt) |
| Workload | The notebooks run inference and scoped document work. The pinned weights are a reusable model artifact. Recovery concerns assignment stages, verified outputs, request settings and unresolved tool operations. [Workstation gameplan](../../GeminiColab_V2_Workstation_Gameplan.md) |

## Revised implementation prompt

### Verify the assignment and select a serving profile

Preserve the baseline notebooks and build a separate, standalone Colab notebook. Verify the exact notebook and assigned GPU before setup. Report the model, architecture, total and free VRAM, precision capabilities and driver. On eligible hardware, also report system RAM, local disk, Python, PyTorch and the required CUDA build. Verify the installed wheel and kernels before loading weights. Estimate weights, KV cache and engine workspace separately, then measure startup free memory and verify effective cache capacity. [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus) · [vLLM 0.32.0 engine arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/)

| Assignment | Initial behavior |
| --- | --- |
| Full G4 RTX PRO 6000 Blackwell | Carry forward the 8,192-token baseline. Treat 16,384 and 32,768 as validation candidates for the adaptive notebook. |
| Full A100 80 GB | Evaluate the 8,192 and 16,384 candidates using measured VRAM and live inference checks. |
| Full H100 80 GB class | Evaluate the 8,192 candidate using measured VRAM and live inference checks. |
| L4, T4, A100 40 GB, partitioned, or unidentified | Stop with a specific hardware or compatibility reason. |

Keep each assignment's pinned model revision, quantization, token budget and generation settings fixed across resume. Adapt engine utilization and internal prefill chunking. Candidate settings require an authorized validation run, effective backend evidence, a plain response, a named native tool round trip and a tokenizer-counted boundary check. Try the memory-only retry variant only after ownership and fit checks pass. The workload remains paused if that variant cannot meet the original contract. [OpenAI model notes](https://openai.com/index/introducing-gpt-oss/) · [vLLM reproducibility guidance](https://docs.vllm.ai/en/v0.32.0/usage/reproducibility/)

### Save and restore assignment progress

Use the broker's scoped Drive `05_memory` folder and a private, stable assignment root ID. Publish versioned journal generations with checksums, read-back and a single reserved successor ID. Record intent before an external write. Record completion after independent verification of output IDs, revisions and contents. Provide manual checkpoints and automatic checkpoints around each work unit. Keep GPU and launch evidence outside the workload fingerprint so compatible devices can restore the same assignment. [Drive authorization scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth) · [Drive pre-generated file IDs](https://developers.google.com/workspace/drive/api/guides/create-file#generate_ids_to_use_with_your_files)

On resume, verify the chain, original workload and completed artifacts before advancing pending work. Reconcile interrupted writes through read-only evidence. If a generation is corrupt, expose the last valid state and pause side effects until the later outcome is understood. Keep legacy snapshots accessible through the baseline reader. Record reproducibility at the work-unit level using the workload digest and per-attempt execution settings.

### Verify and release

Regenerate the notebook with `python adaptive/build.py` from this directory. Check the build with `python adaptive/build.py --check` and run `python adaptive/test_adaptive.py`. Test profile selection, lower-tier blocks, incompatible inputs, insufficient VRAM, memory-only retry, corruption, concurrent claims, and recovery from a lost response. Verify actual Colab startup and cross-GPU Drive recovery on separately authorized eligible assignments. For the cross-GPU test, create progress on one device, use the same root and workload on a fresh compatible device, and demonstrate that completed work is skipped while its outputs still verify.

The build and its local simulations are available now. Live startup and fresh cross-GPU recovery for this notebook are pending. [Adaptive notebook](GeminiColab_Workstation_Adaptive.ipynb) · [Local tests](adaptive/test_adaptive.py)
