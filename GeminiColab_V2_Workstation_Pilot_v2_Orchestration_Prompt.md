# Colab orchestration prompt — workstation pilot revision 2

Use this prompt in the chat that owns the Google Colab run. The operator's accompanying instruction supplies the live run scope. Follow the project's [operator workflow](AGENTS.md).

## Objective

Run [GeminiColab_V2_Workstation_Pilot_v2.ipynb](GeminiColab_V2_Workstation_Pilot_v2.ipynb) on one verified A100 80 GB. Determine whether a native tool result reaches the caller through a native `final_answer`. Also measure rejection of invalid requests and failure of the local client when its endpoint is unreachable. Deliver the read-back receipt and an outcome for each check.

Use the November 25 WS-00–08 passes as historical evidence. The historical A100 WS-09 failed at the plain-text final response. The later G4 comparison completed, its WS-09 attempt was blocked, and native acceptance did not run there. Revision 2 has its own result. WS-10–14 retain their recorded dispositions. Use the [RCA](GeminiColab_V2_Workstation_Pilot_RCA.md) for background.

## Match the notebook and run scope

1. Act as the single owner of live actions. Use the authorized Google account and browser or a Colab interface that independently matches the exact notebook and runtime. Handle permitted uploads, checks, cell execution and evidence export yourself. Ask for operator-only consent or access only when it blocks the run.
2. Use a **separate restricted Drive file** in the approved `00_config` folder, with the exact revision-2 filename. If authorized to stage it, upload the local revision-2 notebook as its own file, reopen it from Drive and download the actual saved copy. If an existing candidate matches, reuse it. Preserve the original pilot, inference notebook and prior receipts. Resolve duplicate names by exact file identity.
3. Compare the downloaded copy with this release. The reviewed file SHA-256 is `8058e0264cbcb85ae52cdcd30a061df898607e83c4fb84946b5628938445e14e`. The ordered cell-source SHA-256 is `99c8b10628e1283519d6cb6fde619a211bf146074974071a1e9d16ae0bce8151` across 15 cells. A settings-only save may change the first digest. In that case compare every cell ID, type and source in order and check the saved notebook for outputs, unexpected code or sensitive metadata. The distributed notebook has zero saved outputs. The following digest is computed on the actual downloaded file, using Python's UTF-8 encoding.

   ```python
   import hashlib, json
   from pathlib import Path

   notebook = json.loads(Path("GeminiColab_V2_Workstation_Pilot_v2.ipynb").read_bytes())
   rows = [[c["id"], c["cell_type"], "".join(c["source"])] for c in notebook["cells"]]
   encoded = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
   print(hashlib.sha256(encoded).hexdigest())
   ```

4. Match this exact private Drive item to the active Colab tab and current session. An A100 serving a different notebook is a different target. A menu preference does not establish hardware. Use the run authorization already supplied. **Reuse mode** requires the pilot's owned, ready, pinned stock server. **Prepare mode** allows the notebook's clean bootstrap, pinned install, checkpoint download and a single loopback server if that work is authorized. If a fresh allocation is authorized, request and verify the A100 80 GB for this pilot. If only reuse was authorized and the service is unavailable, record the access block. The G4 exception applied to its previous diagnostic. Leave all runtime disconnects and shutdown decisions with the operator.

## Stage the handoff

On the matched runtime, stage the independently downloaded notebook bytes at `/content/geminicolab-v2/pilot-v2/saved-pilot.ipynb`. Write the following six fields to `handoff.json` in the same directory. Use the approved transfer route. A Colab runtime file upload/terminal is sufficient; this synthetic trial needs no Google API broker credential. The source digest comes from the reviewed copy above. Independently compare it with the saved Drive item and verify that tab is open before creating the handoff.

| JSON field | Value |
| --- | --- |
| `notebook_name` | `GeminiColab_V2_Workstation_Pilot_v2.ipynb` |
| `mode` | `reuse` or `prepare`, as authorized |
| `compute_approved` | JSON boolean `true` once that mode is authorized for the matched target |
| `drive_id_sha256` | SHA-256 of the exact private file ID encoded as UTF-8 |
| `source_sha256` | Verified ordered source digest above |
| `runtime_sha256` | On the matched runtime, compute `hashlib.sha256((socket.gethostname() + "\n" + Path("/proc/sys/kernel/random/boot_id").read_text().strip()).encode()).hexdigest()` after importing `socket`, `hashlib` and `Path` |

Keep the raw file ID and host identity private. The browser/handoff establishes the association with the open notebook. The kernel compares the staged sources and current runtime against that handoff. A newly created Drive file gets its own identity.

## Execute and collect

1. Run the notebook in order. The hardware and dependency cells verify the live target. In prepare mode, if a package change requires a Python-session restart, restart only the Python session within the authorized setup, rematch the target and rerun the configuration through the dependency check. An unknown GPU owner, different service configuration, pin mismatch in reuse mode, or unverifiable handoff blocks the live checks. Preserve the observed reason.
2. Run the final `run-v2` cell once per recorded attempt. Its server preflight verifies the checkpoint manifest, worker, loopback listener, package fingerprint and effective backend. The cell rechecks service identity between probes. One failed model answer does not skip the other eligible probes.

   | Receipt check | Passing evidence |
   | --- | --- |
   | `legacy_plain_control` | Original real agent selects native `add(17,25)`, returns `42` under the matching ID, and receives visible plain `42` with a normal stop. Report this control independently. |
   | `terminal_add` | Real executor returns 42 under the matching ID. On turn two, only `final_answer` is advertised with `tool_choice="auto"`. One native terminal call returns the executor value as a string and the agent returns it to the caller. |
   | `terminal_challenge` | A disposable tool generates a fresh value at execution. The original call ID, returned value, terminal call and caller-visible result all match. Report equality flags only. |
   | `native_rejections` | The stock server rejects the malformed named choice and unadvertised tool with the expected HTTP 400 responses. This tests the model server's request validation. WS-10's Google policy broker is a separate claim. |
   | `loopback_refusal` | One real connection attempt to the unused local test port is refused. The client fails locally and records zero hosted model requests. The owned model listener stays available. |

3. Revision 2 passes only when both revised terminal trials, native rejections and loopback refusal pass on the same verified service. A failed legacy control remains visible alongside a revised pass. For a failed trial, report the last verified substep and sanitized wire fields. An HTTP 200, a nonzero completion count or a `stop` reason alone cannot demonstrate a caller-visible answer. The receipt contains no raw reasoning or random challenge value.
4. Read back the exact runtime-local receipt printed by the final cell under `/content/geminicolab-v2/pilot-v2/receipts/`. Export it to the approved operator-accessible destination, reopen the exported copy, compare its SHA-256 to the runtime copy, and confirm the attempt ID, notebook digest, hardware, aggregate status and all five check rows. If setup stops before the final cell, create a separate redacted setup receipt with the observed blocker and the five probes marked `NOT_RUN`. If interrupted during a probe, preserve the partial receipt and identify the unfinished check. If Drive delivery is uncertain, inspect the destination before resending. A verified laptop download is an accessible fallback. Report runtime-local evidence and external persistence separately.
5. Report the actual GPU, mode, notebook source digest, control result, revision-2 result, all five subchecks and the verified receipt location. State the remaining decision only if a blocker or a product-contract change requires it. Leave the existing server and runtime under operator control.
