# G4 16,384-token cold-start orchestration prompt

Paste the instructions below into a `colabBuildOut` Codex chat after starting a G4 session for the private trial notebook. If the runtime needs the pinned packages or model files, add explicit permission for that setup to your message.

---

Follow [AGENTS.md](../../AGENTS.md). I authorize one fresh launch of the reviewed 16,384-token vLLM profile and the synthetic checks below on my already-connected G4. Use the [16,384-token trial notebook](GeminiColab_Workstation_G4_16384_Trial.ipynb) as the source for transient execution. Keep the saved notebooks and previous receipts intact. Runtime allocation, reconnects, package installs, model downloads, Drive writes and any 32,768-token launch are outside this run unless I separately authorize the specific action. I retain control of model shutdown and the Colab runtime.

## 1. Establish the starting point

- In the approved browser profile, refresh **Runtime → Manage sessions**. Match the active assignment to the exact private saved notebook I approved. Verify the saved identity and revision, ordered cell IDs, types and sources against the local trial artifact before staging. Run the read-only hardware probe first and bind the verified GPU and runtime fingerprint to that notebook revision in the private handoff. Require the notebook's measured G4 hardware and Python checks. If the session is disconnected or the target is ambiguous, report the blocker.
- Verify the pinned package lock, CUDA 12.9, Triton attention and Marlin, and the cached `openai/gpt-oss-120b` checkpoint using the trial notebook. Complete any separately authorized setup before the measured launch. Here, **cold start** means a new model process loading weights from the verified disk cache on an idle GPU. Record the setup and kernel-check phase separately if it overlaps the sampler.
- Confirm no live model process or GPU worker, no listener on port 8000, and no unresolved launch marker. If a prior owner record remains after a confirmed stop, reconcile it against the same runtime boot, known prior owner and preserved log. Use an authorized guarded archival path if available, preserving the prior record and log. Unknown ownership, a live worker, or an unresolved record blocks launch. Keep the notebook's ownership and duplicate-start checks active.
- Keep the same model revision, dependencies and serving flags as the previous 16,384 run. Check `TOTAL_CONTEXT = 16384`, `MAX_OUTPUT_TOKENS = 1024`, `MAX_CONCURRENT_REQUESTS = 1` and `GPU_MEMORY_UTILIZATION = 0.94`. Use `STARTUP_MODE = "prepare"` only in the transient process and keep downloads disabled during the measured run. Stage the runtime fingerprint and a new per-run loopback bearer privately. Keep private identifiers, credentials, process arguments and raw logs out of chat and shared output. Use the [16,384-token startup prompt](STARTUP_PROMPT_G4_16384_TRIAL.md) for the underlying hardware, dependency and ownership checks.

## 2. Measure one cold start

1. Start a runtime-local sampler **before launching vLLM** and confirm it returns valid readings from the matched GPU. Aim for one sample every 100–200 ms using `nvidia-smi` or an equivalent read-only GPU query. Record actual UTC timestamps, elapsed time from a monotonic clock, and total, used and free device memory in MiB. Capture a prelaunch baseline and sample through readiness, the synthetic checks and the final idle reading. Keep the raw series, sample count, measured gaps and any sampling errors.
2. Launch one owned server with the notebook's normal checks. Use timestamps from the new owned server log and the sampler's observation time to align these phases on the same runtime clock:

   | Phase | Evidence to capture |
   | --- | --- |
   | Before launch and engine startup | Idle readings, launch time, engine initialization event |
   | Model weight loading | Load start and completion events, when available |
   | Memory profiling and cache initialization | End of weight loading, available key/value (KV) cache budget, cache size report, and completion of engine initialization or warm-up |
   | Ready and serving | Application readiness, verified health and model listing, smoke tests, near-limit inference and final idle reading |

3. Keep profiling, cache allocation and warm-up separate where the observed markers support it. If the log groups them or a minimum falls close to a delayed or coarse marker, report the nearest observed events and the attribution uncertainty. Mark missing coverage explicitly. Report the smallest **sampled** free-memory value in each phase, its timestamp, and the surrounding readings and recovery time for any notable dip. Cache capacity and free device memory are separate measurements.
4. Require the verified worker group, one loopback listener, `/health`, `/v1/models`, and the effective 16,384-token server limit before inference. Run the existing plain and native startup smoke checks and require both to return `42`. Then repeat a tokenizer-counted synthetic request with **15,300–15,360 input tokens** and a **1,024-token reply reserve**. Verify the beginning, middle and end facts, record actual input count and latency, and recheck health and ownership. Use the guarded client over loopback. On startup failure, out-of-memory error, timeout or uncertain launch outcome, preserve the evidence and reconcile the existing process state without restarting or changing the profile.

## 3. Compare the evidence and make the decision

Use these two points of comparison from the earlier trials. The first run recorded **2 MiB free** at its lowest reading, without a sample timestamp or phase. The repeat on the already-loaded model recorded **5,146 MiB free in all 90 readings**. The first run's startup log can bracket startup events, but the old minimum cannot be assigned to a phase from the retained receipt. Use the [trial chat](codex://threads/01a21880-852d-7b51-a906-e51e9b591f07) and its private evidence handoff for the original records.

Report whether this cold start reproduced a dip to 2 MiB or lower. If it did, report the phase or time interval supported by the new evidence, the duration if measurable, and when memory recovered. A reproduced dip identifies what happened in this run and can support a hypothesis about the earlier run. If it did not recur, report the new minimum and sampling gaps. A short peak between samples remains possible.

Give separate verdicts for **functional startup**, **startup memory coverage**, and **readiness to consider 32,768**. Hold the larger trial recommendation if the server fails, a relevant phase is missing, there is unresolved near-exhaustion, or the measured minimum is below an operator-supplied margin. If no margin has been supplied, report the observed free memory and mark margin acceptance **unassessed**. Recommend a separate 32,768 trial only when the cold-start evidence and the prior functional results support it. Leave its actual capacity and performance **unproven** until tested separately.

Save a private receipt for this run with the raw samples, phase markers, relevant redacted log events, hardware and configuration, results and blockers. Read the receipt back before handing over. Summarize the phase minima and timestamps, the 2 MiB comparison, and the readiness recommendation, with the private receipt location.
