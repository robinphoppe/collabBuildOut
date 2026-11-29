# Authorize one A100 request to finish subtract

Paste into “Complete Colab subtract stage.”

## Paste into Codex

Continue from the private resume receipt you just saved. Follow `AGENTS.md` and the existing stage-two resume prompt at `deliverables/colab-workstation/RESUME_ADAPTIVE_STAGE_TWO_PROMPT.md`.

In the approved Chrome profile, reuse the verified `drive.file` grant if it is still valid. Recheck the original journal root and its latest Drive records. Carry forward `add = 42`. If `subtract = 43` is already durably verified, report completion. If the grant needs renewal, use the same OAuth client and scope.

If `subtract` is still pending and fresh **Runtime → Manage sessions** evidence confirms the original adaptive notebook has no active or pending assignment, I authorize **one A100 80 GB allocation request** on that notebook. Match the notebook's private Drive identity and approved revision before taking any action that could allocate. Leave the other notebook with the same title alone. Count any automatically sent request against the one-request limit, reconcile an uncertain outcome and stop on a provider block or ineligible assignment. I retain control of disconnect and shutdown.

First measure the live GPU on the original notebook. Require a full, unpartitioned A100 80 GB with at least 80,000 MiB and the reviewed hardware profile before setup. Then use the existing authority for pinned setup if needed and at most one owned vLLM launch at 8,192 total tokens, 1,024 reserved for output and one concurrent request. Verify service ownership and pass the plain, native tool-call and 7,168-token boundary checks.

Resume the same root and run only `subtract`. Verify the live answer `43`, then independently read back its intent and completion in Drive and confirm there are no pending stages. Save and verify the private receipt. Report the result or the precise blocker and keep WS-14 pending.
