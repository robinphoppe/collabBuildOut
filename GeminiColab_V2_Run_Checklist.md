# GeminiColab V2 run checklist

This is the record of the first A100 run. Copy the [G4-first run checklist](GeminiColab_V2_Preflight_Checklist.md) for future runs.

## November 25, 2026 · First A100 run

- [x] Verify the intended Colab Pro+ account and open the project notebook saved in Drive with **Restricted** sharing.
- [x] Agree on scope. Request **A100 GPU**, target **80 GB VRAM**, use vLLM with **GPT-OSS-120B MXFP4**, and verify the hardware before any model download. Release any allocation that fails the gate. Retry or switch targets within the approved scope and the original deadline.
- [x] Record explicit approval. **55 minutes** from the connection request, time-only budget, with **5 minutes** for export and deletion. Delete this notebook's runtime after export or at the approved deadline.
- [x] Recheck the disconnected status and compute-unit display. Record the available balance and any rate.
- [x] Set the notebook timer fields, choose the approved accelerator, and record the connection-request time and deadline.
- [x] Run cell 1 and cell 2 with the approved target selected. Record the GPU, VRAM, compute capability, driver, system RAM, and disk. Release early if the gate fails.
- [x] Run cell 3. Verify dependencies installed. If a restart is required, keep the original connection-request time and recheck the allocation.
- [x] Prepare the exact pinned checkpoint manifest. For this run, the operator chose the direct download path and omitted the separate GPU diagnostic.
- [x] Run cell 5 only when at least **37 minutes** remain. Verify the expected checkpoint files and revision.
- [x] Run cell 6. Verify CUDA placement, Triton attention, and Marlin MXFP4 experts.
- [x] Run cell 7. Verify the complete final answer equals `42`.
- [x] Run the follow-up chat turn and verify the final answer equals `43`.
- [x] Export the result or recorded blocker with cell 9. Verify the JSON opens from the local download.
- [x] Release the matching runtime after the operator authorizes it. Verify release and record the final displayed balance.

## Run evidence

- Intended checkpoint `openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a`
- Pre-connection Colab reading: **1,000 CU available**, **0 active sessions**, and displayed idle rate approximately **0 CU/hour**. A100 appeared as a generic accelerator option, with VRAM to be verified after allocation.
- Requested A100 connection at `2026-11-25T08:22:06Z`. Begin cleanup by `2026-11-25T09:12:06Z`. Runtime deletion deadline `2026-11-25T09:17:06Z`. The first request returned **Failed to assign a backend** with **No backend with GPU available** by `2026-11-25T08:23:41Z`. Declined the CPU offer.
- Second A100 request began at `2026-11-25T08:23:59Z`. The operator authorized up to **five total allocation attempts** within the same 55-minute cap, subject to Colab availability.
- The second request returned the same GPU availability failure by `2026-11-25T08:25:34Z`. Declined CPU.
- Third A100 request began at `2026-11-25T08:25:43Z`. Colab reported the requested GPU was unavailable and connected a **T4** automatically by `2026-11-25T08:27:09Z`. Deleted that runtime. At `2026-11-25T08:27:32Z`, Colab showed **0 sessions** and **1,000 CU available**. Cell execution remained pending.
- Fourth A100 request began at `2026-11-25T08:28:11Z`. Colab assigned an **L4** by `2026-11-25T08:29:06Z` and showed **22.5 GB** of GPU RAM and approximately **2.33 CU/hour**. Deleted without executing cells and verified **0 sessions** and **1,000 CU available**.
- The operator authorized up to **five H100 requests** after the A100 attempts, within the original deadline. Keep the pinned vLLM checkpoint. Check for the expected H100 before proceeding.
- The notebook runtime settings offered no automatic GPU fallback toggle. After an automatic substitution, restore the intended accelerator and verify the system RAM setting before another request.
- Fifth A100 request began at `2026-11-25T08:31:24Z`. Colab reported no GPU backend by `2026-11-25T08:33:06Z`. CPU declined. **A100 requests exhausted**.
- Added the H100 80 GB gate to the reusable notebook and selected H100 in the Drive copy for this run. Local mock checks passed for both 80 GB targets and rejected mismatches. Live CUDA and kernel checks are pending.
- First H100 request began at `2026-11-25T08:33:57Z`. Colab required its High-RAM system-memory profile and displayed no accelerator rate while disconnected.
- Offline model-fit review in the **GeminiColab L4 and T4 model fit** project chat ruled out the pinned 120B weights on either GPU. A 20B checkpoint with vLLM on L4 or llama.cpp on T4 is a separate candidate, with no live validation in this run. The enabled 96 GB G4 menu option is a 120B candidate pending allocation and kernel verification.
- The first H100 request remained pending for over eight minutes. After reloading the saved notebook, Colab showed **No active sessions**. The operator switched the next request to **G4**, so further H100 requests were not issued.
- Added a G4 96 GB Blackwell gate, including the reviewed R580 driver floor. The Drive notebook selects G4 for the current run. The reusable local file defaults to A100 and checks each approved target separately.
- G4 request began at `2026-11-25T08:44:11Z`. Colab validated the G4 accelerator selection and required High-RAM. Before request, the display showed **1,000 CU** and **0 active sessions**. The time remaining allows hardware preflight only under the notebook’s fresh-download gate.
- G4 did not allocate the requested accelerator. Colab automatically assigned the original approved **A100 SXM4 80 GB**. The terminal confirmed **81,920 MiB**. Resources showed **167.1 GB system RAM**, **235.7 GB runtime disk**, and approximately **10.99 CU/hour**.
- The operator explicitly approved an amended **90-minute total** time-only cap from the original request for setup, smoke test, a chat turn, and export. Begin cleanup by `2026-11-25T09:47:06Z`. Updated runtime deadline `2026-11-25T09:52:06Z`. Confirm with the operator before deletion.
- Notebook hardware gate **passed** on NVIDIA A100-SXM4-80GB, driver **580.82.07**, compute capability **8.0**, **81,920 MiB** total and **81,153 MiB** free. Ubuntu 24.04.4, Python 3.13.16, glibc 2.39, **164.28 GiB** available system RAM, **235.58 GiB** free cache disk. PyTorch confirmed CUDA availability. The pinned package set also resolved for Linux x86-64 and Python 3.13 in a local check.
- The notebook installed **vLLM 0.32.0+cu129** and flagged a kernel restart because NumPy was loaded. The operator chose to omit the separate diagnostic and use the reviewed file manifest.
- Restarted the Python kernel with the same A100; the notebook confirmed **PyTorch 2.13.0+cu129** and **CUDA 12.9**. The saved direct path uses the reviewed 22-file checkpoint manifest.
- Download completed and verified all **22 files** at the pinned revision. Hugging Face reported **3 minutes 12 seconds** for file fetching.
- Model initialized on **CUDA device 0** with **Marlin MXFP4 experts**, **Triton attention**, and **BF16 activations**. vLLM reported approximately **66.14 GiB** for model loading and **7.75 GiB** available for KV cache.
- Smoke test passed with final answer `42`, normal Harmony termination, 16 generated tokens, and 4.324 s batch elapsed.
- Follow-up chat passed. The model used the previous answer and returned `43` with normal Harmony termination, 17 generated tokens, and 1.157 s batch elapsed. No batch inference was requested in this run.
- Opened and validated the notebook’s JSON export. The project copy is [GeminiColab_V2_A100_Run_2026-11-25.json](GeminiColab_V2_A100_Run_2026-11-25.json). The export contains both passing answers, runtime measurements, kernel selection, and stage timings.
- The operator requested one further prompt without web tools. GPT-OSS-120B completed the turn and self-reported **June 2024**. The saved run export covers the two synthetic verification turns.
- The operator authorized release of this run's GPU. Colab verified **No active sessions** at approximately `2026-11-25T09:23:55Z`, about **62 minutes** after the first allocation request. The released runtime was the verified **A100 SXM4 80 GB**. The account displayed **994.12 compute units** after release, a **5.88 CU** decrease from the displayed starting balance. The local JSON export was rechecked before release.

The verified configuration for this run is A100 80 GB with vLLM 0.32.0, CUDA 12.9, and the pinned 120B checkpoint. H100 and G4 remain untested.
