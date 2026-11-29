# Repeat the A100 80 GB 16,384-token cold start

Start with an active A100 Colab runtime on the approved trial notebook and an idle GPU and serving port. The reviewed notebook launches vLLM after memory sampling begins. An already-running vLLM service blocks the cold-start measurement. [A100 cold-start runbook](ORCHESTRATION_PROMPT_A100_16384_COLD_START.md)

## Operator steps

1. Use the saved private A100 16,384-token trial notebook in the approved Chrome profile. Use its private link to identify the notebook in the handoff. Codex matches the saved cells and active session against the reviewed copy and measures the live GPU. [Reviewed A100 notebook](GeminiColab_Workstation_A100_16384_Cold_Start.ipynb)
2. Choose the handoff that describes the active assignment. For the same runtime after an operator-confirmed stop, include the stopped-owner archival authorization if intended. Point Codex to the earlier run if it needs the prior private receipt. For a replacement runtime, identify the fresh assignment. Its package lock and model cache need independent verification, and missing prerequisites require the setup authorization below.
3. Paste the run request with the applicable handoff and any separate setup authorization. Include `MIN_FREE_MIB` only if you have an accepted positive minimum in MiB. Codex performs the read-only verification, runs one measured launch when eligible, and preserves the receipt privately.

## Paste-ready run request

```text
Follow AGENTS.md. Use Computer Use in my approved Chrome profile to execute deliverables/colab-workstation/ORCHESTRATION_PROMPT_A100_16384_COLD_START.md. The approved private Colab link is [private link to the A100 16,384 trial notebook]. Use the reviewed GeminiColab_Workstation_A100_16384_Cold_Start.ipynb cells in order, transiently. I authorize one fresh vLLM launch and the runbook's synthetic tests on the verified assignment. Model shutdown and runtime lifecycle remain under my control.

Refresh Manage sessions and independently match the saved notebook revision, cell order, IDs, types, source and outputs to the reviewed artifact. Make the first runtime action a read-only hardware and fingerprint probe. Require one full A100 80 GB with 80,000–83,000 MiB total, compute capability 8.0, driver at least 575.51.3 and Python 3.13. Bind the live runtime fingerprint to the verified notebook revision in the private handoff.

Verify an idle GPU, free port 8000 and absence of a pending launch. Reconcile any prior owner record against the exact runtime and private evidence. Verify the pinned package lock, CUDA 12.9, Triton attention, Marlin and the cached checkpoint. Report any blocker before launching. Perform setup or stopped-owner archival only under the corresponding authorization included with this request.

Run the 16,384-token profile with one concurrent request, a 1,024-token reply reserve and 0.94 GPU memory utilization. Apply the runbook's execution overrides only in the transient process. Use MIN_FREE_MIB = None unless I supply an accepted positive threshold. Retain the timestamped memory series and owned startup markers. Run the plain and native arithmetic checks, 8,500- and 15,360-token fact checks, long native tool round trip, request guards and post-run ownership check.

Read back and preserve the private trial receipt. Report the per-phase minima, sampling gaps, startup and inference results, and any recurrence of the prior A100 dip to 19 MiB across 37 consecutive samples spanning 8.04 seconds. Mark margin acceptance unassessed if I supply no threshold. Give separate verdicts for functional success, measurement coverage and whether to consider a separately authorized 32,768-token trial. Hold the higher-context recommendation if startup headroom remains unresolved or the run fails the accepted margin.
```

## Handoff text to include with the request

**Same runtime after a confirmed stop**

> I confirm I stopped the previous vLLM service for this exact A100 trial notebook. Use the prior receipt from the approved private evidence handoff. I authorize the notebook's guarded archival of the matching stopped-owner record on the same verified runtime boot after you independently confirm process-group exit, idle GPU, free port 8000 and the record hash. Pass that hash privately through `GEMINICOLAB_STOPPED_OWNER_SHA256`. Preserve the prior record and its server log.

**Fresh A100 Colab runtime**

> I have supplied a fresh A100 Colab runtime for this exact notebook. Verify its live hardware, fingerprint and idle state before setup or launch. Use evidence from this assignment for ownership checks.

**Setup authorization when intended**

> If the verified A100 runtime is missing prerequisites, I authorize installing the exact pinned package lock and downloading the pinned 22-file `openai/gpt-oss-120b` checkpoint totaling 65,276,839,171 bytes into that runtime's local cache. Verify both before starting the measured launch.
