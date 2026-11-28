# Orchestration prompt for the G4 32,768-token trial

Paste the instructions below into a Codex chat for `colabBuildOut` when the G4 is already connected and you want the trial to run.

---

Work in `colabBuildOut` and follow [AGENTS.md](../../AGENTS.md). Run the synthetic cold-start trial in [GeminiColab_Workstation_G4_32768_Trial.ipynb](GeminiColab_Workstation_G4_32768_Trial.ipynb). I authorize the reviewed cells to run transiently in the exact matched, already-connected private G4 session. You may start one owned stock vLLM server using the installed pinned stack and verified local model cache. This scope covers read-only notebook verification and the trial's private runtime receipt. Keep the approved Drive pilot, the working notebook, and the previous trial's sources and receipts intact. Leave model shutdown and runtime lifecycle controls to me. Work within the existing allocation and cache. Before any package install, model download, allocation, reconnect, or Drive write, obtain separate authorization for that action.

## 1. Check the 16,384-token cold-start evidence

Read the latest [Synthesize Colab operator guides3](codex://threads/01a21880-852d-7b51-a906-e51e9b591f07) turns and their private receipts. The 16,384-token warm repeat passed and reported 5,146 MiB free in all 90 samples. The first run recorded a 2 MiB minimum without a phase timestamp. Use the follow-up cold-start receipt to check the free memory during model loading, key/value (KV) cache setup, and a near-limit request. Compare the GPU profile, model revision, package pins and serving flags. Check for startup failures, missing sample phases and any known minimum free-memory requirement. The warm repeat and reported 16,384-token cache capacity alone cannot establish cold-start headroom for the larger profile.

Use the latest evidence-backed readiness decision. If the cold-start evidence is missing, incomplete, or below the accepted margin, report the specific result and wait for my explicit decision to proceed before launching 32,768. Keep the observed minimum and the phase labeled separately from any conclusion about acceptable headroom. Apply an approved positive MiB threshold to `MIN_FREE_MIB` when one was supplied. Otherwise leave it at `None` and report the margin as unassessed if the samples are complete. Keep timing judgments tied to any workload requirement I supplied.

## 2. Match the assigned G4 and stage the reviewed cells

1. Refresh **Runtime → Manage sessions** in the approved browser profile. Match the already-active runtime to the exact private notebook identity from the handoff. If a related chat is still running the 16,384-token check, wait for its evidence and reconcile ownership before taking action. A selected accelerator or reconnect button carries no verification credit. Stop on ambiguous identity, pending allocation, or a disconnected assignment.
2. Run the read-only identity and hardware probe first. Require one NVIDIA RTX PRO 6000 Blackwell GPU, 95,000–100,000 MiB of measured total memory, compute capability 12.0, driver at least 575.51.3, and Python 3.13. Verify the runtime fingerprint from SHA-256 of the hostname, a newline, and the stripped Linux boot ID. Keep the notebook identity, saved revision, runtime fingerprint, and authorized execution mode in the private handoff.
3. Independently read back the saved notebook identity and revision, ordered cell IDs, source, and saved outputs before staging. Record hashes for the local working and 16,384-token notebooks. Verify that the staged source matches the new local 32,768-token notebook in cell order, type, and content. Check its review defaults, `TOTAL_CONTEXT = 32768`, `MAX_OUTPUT_TOKENS = 1024`, `MAX_CONCURRENT_REQUESTS = 1`, `GPU_MEMORY_UTILIZATION = 0.94`, and the cached-checkpoint-only policy. Recheck the saved notebook and local hashes after execution. The sensitive handoff values and execution overrides belong in the transient process.
4. Prove the GPU and port 8000 are idle and check for unresolved launch or ownership records. If the previous model is still active, report that the active service blocks a cold start. After my independently confirmed stop, a record for the earlier 16,384-token trial may be archived by the notebook's guarded path. Verify the record and its hash against the private evidence for that exact owner, then supply the hash only through `GEMINICOLAB_STOPPED_OWNER_SHA256`. The notebook checks the boot and recorded process group, existing log, free GPU and port, and startup lock before archiving the record. Preserve all logs. An unmatched owner, listener, GPU process, or pending launch is a blocker.
5. Verify availability of the installed package lock and cached checkpoint. The runner verifies the exact lock, CUDA 12.9, Triton attention and Marlin kernels, and the 22-file manifest for `openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. Report any setup gap precisely.

## 3. Run the cold-start trial

Supply `GEMINICOLAB_RUNTIME_SHA256` and a new private per-run `GEMINICOLAB_LOOPBACK_BEARER` in the transient process environment. Execute the reviewed cells in order. In that process only, apply `STARTUP_MODE = "prepare"` and `RUN_TRIAL = True` immediately after the settings cell. Leave the cached-checkpoint policy in place. Keep private identifiers, credentials, process argv, and raw logs out of chat and shared outputs.

The notebook samples GPU memory before launch and at roughly 200 ms intervals plus request boundaries. It records when it sees log markers for engine startup, weight loading, profiling, cache setup and readiness. Keep timings and minimum sampled memory by phase. A short peak between samples or a delayed log marker can make attribution incomplete. Keep the original timestamps and any missing phases in the evidence.

Before inference, require one owned IPv4 loopback listener, one logical engine and the verified GPU workers, plus healthy `/health` and `/v1/models`. The command and owned vLLM engine log must confirm the 32,768-token context, one configured concurrent request, pinned profile, and measured KV cache capacity for at least one full-length request. The 1,024-token reply reserve is enforced by the local request guard.

The notebook runs the following once over loopback:

- A plain arithmetic smoke and the native `add(17,25)` round trip. Both must return a caller-visible `42`. The native case verifies exactly one arithmetic execution, the same tool-call ID in its reply, and a validated named `final_answer`.
- A 17,000-input-token request and a request at exactly **31,744 input + 1,024 reserved reply = 32,768 total tokens**. Require all three known synthetic facts from the beginning, middle and end, a complete reply, and agreement between the guarded count and the server's reported input usage.
- A long native tool round trip with each turn above 16,384 input tokens. Count the actual formatted messages and advertised tool schemas on every turn, including the executor reply. Preserve the call ID and verify that both guarded and server-reported usage fit the round-trip budget.
- An exact 31,745-input-token overflow case counted by the serving tokenizer. Confirm overflow, an unavailable count, and a non-loopback destination are blocked before the mock inference transport receives anything. Use the guarded client for all completions and confine tool execution to the synthetic local addition.
- A post-run health and ownership check for the same server and GPU workers.

On a refusal, out-of-memory or cache failure, failed test, timeout or uncertain launch outcome, stop and reconcile against the receipt and current ownership. Leave the profile and process state intact for inspection. Keep the receipt even when a trial fails.

## 4. Read back the result

Independently read the private `/content/geminicolab-v2/workstation/trial-32768-*.json` receipt for this attempt and preserve it in private evidence before the session goes away. Report the exact notebook revision, verified GPU and serving profile, 16,384-token cold-start basis, startup outcome and observed KV capacity, per-stage memory minima and gaps, each check's measured counts and timings, and post-run ownership. Give separate conclusions for functional success on these synthetic inputs and measured headroom for the intended workload. A functional PASS covers this single-request profile. Record any unresolved general document-quality, capacity, or performance claim as unproven. Keep WS-14 `NOT_RUN`. Close only your own non-model clients.

For baseline setup and handoff references, use [the original startup prompt](STARTUP_PROMPT.md), [the earlier trial prompt](STARTUP_PROMPT_G4_16384_TRIAL.md), and [the API guide](VLLM_API_INTEGRATION.md). The dedicated 32,768-token settings in this prompt govern this trial. The meaning of the server's model-length flag is documented in [vLLM's engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/).
