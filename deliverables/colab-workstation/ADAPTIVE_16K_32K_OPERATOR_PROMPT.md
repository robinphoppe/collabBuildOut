# Operator prompt for 16K and 32K Colab context testing

Use the [adaptive context trial notebook](GeminiColab_Workstation_Adaptive_Context_Trial.ipynb). Paste the section below into your agent chat in `colabBuildOut` and point it to the private notebook handoff. The default is the next open **G4** window. Use **A100 16K** only for an intentional A100 repeat.

## Paste into the agent chat

I have already proved the workstation steps. Carry those results forward. Scope this run to qualifying **16,384** and **32,768** total context tokens with the standalone `deliverables/colab-workstation/GeminiColab_Workstation_Adaptive_Context_Trial.ipynb`. Follow `AGENTS.md`. Own the execution and verification in this chat.

- **Private target** — [Exact saved trial notebook or approved transient staging handoff, browser profile, and private evidence location.] Open `g4-context-trial-handoff.json` in that private evidence folder for the designated 16K receipt.
- **Window** — [Next G4 window (default) / G4 16,384 / G4 32,768 / A100 16,384.]
- **Sampled free VRAM floor** — Use at least **2 GiB (2,048 MiB)** for either G4 window. [Specify a higher floor in MiB if needed. For an A100 repeat, specify an optional floor.]
- **Optional authority** — [Include any applicable authorization below for missing prerequisites or a matched stopped owner.]

I authorize one cold launch for the selected window after the prerequisites pass, its synthetic loopback tests, and the runtime-local trial receipt with private export and read-back. Use the exact approved notebook and an already assigned GPU. Keep setup within the authority supplied above. I control model shutdown and the Colab runtime lifecycle. Use the existing private evidence path for receipts and preserve previous evidence.

### Select the next open window

1. On **November 29, 2026**, the updated notebook passed all seven checks on both G4 cold trials with expandable segments enabled and complete device and PyTorch sampling. The longest inputs were **15,360 tokens at 16K** and **31,744 tokens at 32K**, each with **1,024 tokens reserved for the reply**. Both runs bottomed out at **5,238 MiB free** during the longest input, **3,190 MiB above the 2 GiB floor**. The 32K run used the verified 16K receipt from this pair.
2. For **Next G4 window**, use the private handoff to verify the existing results. Both windows are already qualified for the tested single-request profile. Run again when I request a repeat or a window still needs qualifying evidence for the requested profile. Run **G4 16K** first when the required 16K receipt is missing or fails verification. Use a **full G4** for 32K. The A100 path ends at 16K.
3. For **G4 32K**, read the 16K receipt designated in the private handoff and recompute its byte count and SHA-256. Stage its exact bytes and verified hash privately through `GEMINICOLAB_G4_16K_RECEIPT_PATH` and `GEMINICOLAB_G4_16K_RECEIPT_SHA256`. Require the matching model, dependency lock, serving and allocator settings, all functional checks including the exact 15,360-token input boundary, sufficient KV cache, unchanged ownership, complete device and PyTorch measurements, and a passing free-memory floor. Keep 32K pending if any check fails. Measure 32K against the same floor or a higher operator-approved floor.

### Verify the exact GPU and prepare one cold launch

1. Refresh **Runtime → Manage sessions** in the approved profile. Match the exact private Drive notebook identity and saved revision to the handoff. Verify the execution cells against the reviewed trial artifact in order, including when using an approved transient staging target. A same-title notebook is a different target until verified. Bind the hostname and boot-ID fingerprint to the saved revision in the private handoff. Make the read-only identity and GPU probes the first runtime actions. Check one full unpartitioned GPU, model, total and free VRAM, compute capability, driver, and the reviewed Python 3.13 version. Accept the reviewed G4 Blackwell profile or full A100 80 GB profile only for the selected window. On an ineligible substitution, stop runtime work after notebook and hardware confirmation and report the measured blocker.
2. A cold start needs an idle GPU, port 8000 free, no unresolved launch, and a verified cached snapshot. Reconcile the exact owner record and process group, including any other chat's activity. Use the notebook's guarded archival only for an explicitly authorized, independently verified stopped owner, with the matched boot, private record hash and preserved log. Live workers, ambiguous ownership and unresolved launches block a new launch. Report that blocker and the remaining window.
3. Run the reviewed notebook in a transient process. After its settings cell set `TOTAL_CONTEXT` to the selected window, `ALLOWED_GPU_PROFILES` to `("G4",)` or `("A100",)` as authorized, `STARTUP_MODE = "prepare"`, and `RUN_TRIAL = True`. On G4, the notebook passes `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to vLLM and applies the **2,048 MiB** floor. Set `MIN_FREE_MIB` to raise that floor or set an optional A100 floor. Supply `GEMINICOLAB_RUNTIME_SHA256` and a per-run `GEMINICOLAB_LOOPBACK_BEARER` privately. Verify the dependency lock, CUDA 12.9 kernels and the pinned 22-file `openai/gpt-oss-120b` snapshot. Enable `ALLOW_PACKAGE_INSTALL` or `ALLOW_CHECKPOINT_DOWNLOAD` only with the corresponding authority. The reviewed run uses vLLM `0.32.0+cu129`, CUDA/BF16/Triton/Marlin, the `openai` parser, 0.94 memory utilization, a 1,024-token output reserve and one request at a time.

### Run the context checks and close out

1. Collect timestamped free, used and total device VRAM from before launch through inference and the postcheck. On G4, verify expandable segments were active while rearranging the weights. Record both PyTorch memory actively in use and its total reserved memory, which includes the memory in use. Keep the worker samples, phase markers, per-phase minima, maximum device sampling gap and any errors in the private receipt. Require one owned loopback listener, one logical engine, healthy model listing, verified GPU workers, the selected context and enough measured KV capacity for one full request.
2. Require the plain and native arithmetic sentinels to return `42`. For **16K**, require exact 8,500- and **15,360-token** fact prompts and a native round trip with both turns above 8,192 input tokens. For **32K**, require exact 17,000- and **31,744-token** fact prompts and a native round trip with both turns above 16,384 input tokens. Use the serving tokenizer and log the actual guard count and served usage for every turn. Require exact agreement at the fact boundaries, all three facts, a complete reply, and the native reply's original tool-call ID and named `final_answer`. Keep inference on loopback with synthetic inputs and tools.
3. Require an exact one-token overflow, an unavailable token count and a non-loopback destination to be rejected before inference dispatch. Recheck the same service and workers after the tests. On failure, timeout or uncertain launch, preserve the attempt and reconcile the recorded state before any further attempt.
4. Independently read back and export the exact private receipt with its SHA-256. Keep receipt paths, checksums, runtime identifiers and raw samples in the approved private evidence location. Summarize the functional result, device and PyTorch sampling coverage, lowest free VRAM and its phase, PyTorch used and reserved memory near that point, and the floor verdict. A launch qualifies only when the checks, measurements and floor all pass. The floor is evaluated from the samples. When the next window requires a later eligible idle assignment, stop at the verified handoff and state which test remains.

## Optional authorizations to append when intended

**Missing pins or cache**

> On the verified eligible trial runtime, I authorize installing the exact notebook package lock and downloading the pinned public 22-file GPT-OSS 120B snapshot into its local cache if missing. Verify available disk, the idle GPU and port, and the completed setup before sampling or launch.

**Matched stopped owner**

> I authorize the notebook's guarded archival of the matching stopped owner. Verify the prior record and log against the private handoff, the same boot, the exited process group, the idle GPU and the free port. Pass the verified record hash privately via `GEMINICOLAB_STOPPED_OWNER_SHA256`.
