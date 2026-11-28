# A100 80 GB 16,384-token cold-start orchestration prompt

Paste the instructions below into a `colabBuildOut` chat when the approved private trial notebook is already connected to an A100 80 GB. If the runtime lacks the pinned dependencies or model files, specify whether setup is authorized.

---

Follow [AGENTS.md](../../AGENTS.md). I authorize one fresh launch and the synthetic checks in the [A100 80 GB trial notebook](GeminiColab_Workstation_A100_16384_Cold_Start.ipynb). Execute its reviewed cells transiently on the exact matched, already-connected A100 80 GB. Preserve the G4 notebooks, the original working notebook, the approved Drive pilot, and the prior evidence. I control model shutdown and the Colab runtime. Allocation, reconnects, package installs, model downloads, Drive writes, and higher context settings require separate authority. Keep inference and tool execution inside the runtime.

## 1. Verify the exact target

1. In the approved browser profile, refresh **Runtime → Manage sessions** and match the active runtime to the approved private notebook identity. Independently read the saved notebook revision, cell IDs, types, sources and outputs. Compare the staged code with the linked local A100 artifact. Use the approved private handoff to bind the runtime's fingerprint to that notebook revision. A disconnected notebook or an uncertain match blocks execution.
2. Make the hardware and runtime identity probe the first runtime action. Require one full NVIDIA A100 80 GB (SXM4 or PCIe), 80,000–83,000 MiB total, compute capability 8.0, driver at least 575.51.3, and Python 3.13. Compute the fingerprint as SHA-256 of the hostname, a newline, and the stripped Linux boot ID. Stop on a substituted GPU, including a 40 GB A100 or a GPU partition. Keep the fingerprint and exact notebook identity private.
3. Verify the embedded package lock, CUDA 12.9, Triton attention, Marlin, and the pinned `openai/gpt-oss-120b` snapshot. The checkpoint manifest has 22 files and 65,276,839,171 bytes. Complete any separately authorized setup before the measured launch. This test measures a fresh model process loading weights from an existing disk cache on an idle GPU.
4. Verify the GPU and port 8000 are idle, with no unresolved launch. An active service blocks a cold-start measurement. If a known, stopped owner from this exact A100 trial profile left a record, the notebook can archive it under the startup lock after validating an independently attested record hash supplied through `GEMINICOLAB_STOPPED_OWNER_SHA256`. Use this only with separate authorization for archival and confirmed process exit. Preserve the original record and server log. Report unknown ownership or a mismatched or pending record as a blocker.

## 2. Launch and measure

Supply `GEMINICOLAB_RUNTIME_SHA256` and a new per-run `GEMINICOLAB_LOOPBACK_BEARER` in the transient process. After executing the settings cell, set `STARTUP_MODE = "prepare"` and `RUN_TRIAL = True` there only. Keep `TOTAL_CONTEXT = 16384`, `MAX_OUTPUT_TOKENS = 1024`, `MAX_CONCURRENT_REQUESTS = 1`, and `GPU_MEMORY_UTILIZATION = 0.94`. Set `MIN_FREE_MIB` only if I supplied a positive margin in MiB. Run the remaining reviewed cells in order using the verified cache.

The runner samples GPU memory before model launch and continues at roughly 200 ms intervals plus check boundaries. It records UTC and monotonic timestamps, total, used and free GPU memory, and markers from the newly owned server log. Retain the raw readings. For each phase, report the sample count and minimum free memory with its timestamp:

- Idle GPU and engine initialization.
- Model weight loading.
- Memory profiling, then cache allocation and warm-up. Split these phases only where the log supports it.
- Verified readiness, inference, and the final service check.

Report missing phase coverage, largest sampling gap, sampling errors, and the nearest log events and adjacent readings for any notable dip. Observed log timestamps can lag actual events. Account for that when attributing a dip to a phase. Sampled memory can miss short spikes, and the engine's reported cache capacity is a separate measurement.

Verify one owned loopback listener, one engine, GPU worker ownership, the pinned backend and model revision, `/health`, `/v1/models`, and the effective 16,384-token context. The notebook runs plain and named native arithmetic checks for `42`, fact checks at 8,500 and 15,360 input tokens, and a long native tool round trip. It also confirms that an exact 15,361-token input with the 1,024-token reply reserve, an unavailable count, and a non-loopback destination are rejected before the mock inference transport. Verify the same service and workers after the tests. On failure, timeout or uncertain launch, preserve the receipt and report the exact stage. Reconcile ownership before any further attempt.

## 3. Report the result

Read back the private `/content/geminicolab-v2/workstation/trial-a100-16384-*.json` receipt. Preserve the receipt before the session ends through the approved private evidence handoff. Report the observed A100 hardware and backend, startup and inference outcomes, cache capacity, the lowest sampled free memory overall and by phase, and the comparison with any operator-supplied margin. Keep identifiers, the bearer, process arguments and raw logs out of chat and shared reports.

The [earlier A100 baseline](../../GeminiColab_V2_Workstation_Gameplan.md) established that the pinned model could load on an A100 80 GB. Its original native final response failed, so require the named terminal result in this run. The earlier G4 run recorded a 2 MiB minimum without a timestamp and the G4 warm repeat recorded 5,146 MiB in all 90 samples. Compare the new A100 minimum with those values as observations on different hardware. The A100 result cannot locate or resolve the original G4 dip. Use the [G4 cold-start prompt](ORCHESTRATION_PROMPT_G4_16384_COLD_START.md) for that separate question and its evidence pointers.

Give separate verdicts for functional success, measurement coverage, and readiness to consider a higher A100 context. Hold the higher-context recommendation if there is an out-of-memory error, unresolved near-exhaustion, incomplete startup coverage, or a minimum below the accepted margin. If I supplied no margin, mark margin acceptance unassessed. The trial establishes results for the synthetic workload and measured A100 configuration. Higher A100 context capacity stays unproven until tested separately.
