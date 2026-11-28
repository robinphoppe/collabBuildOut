# Google Colab GPU connection prompt

Use **Part 1** on its own to establish and verify a GPU connection. Add **Part 2** when you want the agent to run a workload on that GPU. You can supply the workload in the same request or after reviewing the hardware handoff. Use private references for notebook and runtime identifiers.

## Part 1 — Connect to Colab and verify the GPU

### Connection instructions

- **Notebook and preflight** — [Exact notebook title and private reference, expected revision or SHA-256, connection prerequisites, and any notebooks or runtimes to exclude.]
- **Access and owner** — [Authorized account/profile and browser or computer-use path, one chat that owns live actions, and any helper already observing the run.]
- **Runtime authority** — Reuse an eligible runtime or request one for the exact approved notebook when none is active or pending. Disconnect a newly attached, verified ineligible GPU immediately as described below. [Enter any narrower authority for this run.]
- **Hardware** — Accept H100, G4 (NVIDIA RTX PRO 6000 Blackwell), or A100 80 GB. A100 80 GB is the minimum hardware tier. Confirm measured GPU memory consistent with at least an 80 GB class device.
- **Retries** — Up to five H100 requests, then five G4 requests, then five A100 requests. After all 15 fail, return to H100 and repeat under the same run authorization, subject to Colab limits and any operator-specified cap.
- **Hardware handoff** — [Approved private location for the connection receipt, if specified.]

If a field is missing, use the current operator instructions and confirmed handoff. Continue authorized read-only preparation where possible. Ask only for a missing decision or permission that blocks the next action. The retry cycle and the narrow disconnect exception here apply to this run on the exact approved notebook.

### Verify the target

1. Follow the workspace’s `AGENTS.md`. Use the approved browser profile and exact notebook. Via an approved read path, confirm the file identity, revision, and any required privacy or integrity checks. If a Drive upload or settings save matters, independently read back the saved revision or bytes and verify the intended change. A filename, timestamp, or a reported upload by itself is insufficient. Keep prerequisites unresolved if the evidence falls short.
2. Assign one chat to GPU requests, retries, and live verification. Coordinate with any observer before borrowing a tab or running terminal or kernel commands.
3. Use fresh browser state in **Runtime → Manage sessions** and match any active session to the exact notebook. Treat menu selections, reconnect labels, saved cell output, and unmatched sessions as insufficient. In the matched live runtime, measure the hardware with `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` or an equivalent approved probe.

### Connect and verify

1. Reuse a verified eligible runtime when authorized. If the notebook already has an ineligible runtime that this agent did not connect to, report it as a blocker. When no session is active or pending, request one GPU at a time on the exact notebook. A settings save, reconnect, or cell run can trigger allocation. Check the remaining attempts before taking any such action and count every observed request, including automatic ones. Reconcile any pending or uncertain outcome before another request.
2. As soon as Colab connects, match the runtime to the exact notebook and run the hardware probe. This is the first runtime action, before package installs, model downloads, or workload cells. Record the requested and actual GPU separately. Stop requesting on the first verified eligible assignment, including an eligible substitution.
3. If the agent just connected to a verified GPU outside the allowlist or below the memory floor, disconnect that exact session immediately using a verified disconnect-only action. Count the request as unsuccessful and verify that the notebook has no active or pending allocation before retrying. This is the operator’s narrow exception to the disconnect rule in `AGENTS.md`. If session identity or hardware is unclear, resolve it before acting. If the only available control would delete or reset the runtime, report the blocker. The operator handles all other disconnects and shutdowns.
4. Advance from H100 to G4 after five confirmed unsuccessful H100 requests, then to A100 after five confirmed unsuccessful G4 requests. After five confirmed unsuccessful A100 requests, start the next cycle at H100 and keep cumulative counts. Stop requests at any operator-specified cap or when Colab blocks, rate-limits, or restricts further requests. Respect provider limits and use no idle keepalives or quota workarounds. [Google Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)

### Report the connection result

Report the verified notebook revision, requested and actual GPU, measured memory and driver, request counts by type, verification time, and any blocker. Put the runtime fingerprint, exact notebook identity, and responsible chat in the approved private handoff. Read back any saved receipt and report its verified location.

The connection task is complete when eligible hardware is verified on the exact notebook. If the operator asked for connection only, stop at the hardware handoff and leave the eligible runtime running. Continue to Part 2 when the operator has specified and authorized a workload.

### Operator workflow

These rules apply to both parts.

- Perform authorized setup, verification, retries, and checks yourself. Pause for operator-only sign-in, multifactor authentication, secret entry, or consent and resume from a fresh view. If an approved tool cannot perform a necessary step and the operator opts in to manual help, give one precise action and the expected result, then independently verify it where possible.
- Use operational timeouts for hung calls. Apply any run-wide time or Compute Unit limits only if the operator specifies them. Keep updates focused on decisions, results, and blockers. Mention runtime status only when asked or when it blocks the job.
- Keep raw private IDs, credential values, private inputs, and hidden reasoning out of shared reports.

## Part 2 — Run an authorized workload on the verified GPU

Start from the measured hardware and private handoff in Part 1. If you are resuming later or taking over from another chat, match and recheck the attached runtime before acting. If the runtime cannot be verified, report the blocker and follow Part 1 only if allocation is authorized.

### Workload instructions

- **Tasks** — [List the tasks to run on the verified GPU. Select the pinned GPT-OSS-120B inference test below when applicable.]
- **Prerequisites and acceptance** — [Name the workload checklist, hardware or software requirements, permitted changes, and expected results.]
- **Evidence** — [Specify which results to save and where to verify them.]

### Optional workload — Pinned GPT-OSS-120B inference

1. Use `openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` and the approved vLLM package pins. Verify storage, the pinned environment, measured GPU compatibility, and server ownership. Load the pinned checkpoint in one loopback `vllm serve` instance, or verify and reuse an already-owned instance with the same revision and pins. If the pinned stack cannot run on the measured GPU, report the compatibility blocker.
2. Verify server readiness and submit a live loopback inference such as `What is 6 times 7? Reply with the number only.` Require a successful HTTP response, the visible answer `42`, and a normal stop. Record the actual GPU, model revision, vLLM version, and result.

### Report the workload result

- Honor workload prerequisites and keep diagnostic results and acceptance status explicit. Record evidence before an assertion can discard it. If the operator authorizes a waiver or deferral, retain the observed result and its evidence. Continue independent work within scope and stop dependent work at the applicable failed or blocked prerequisite.
- Report the tasks completed, acceptance results, evidence references, and any blocker. Save and read back the agreed receipts in the approved persistent location. If persistence is blocked, report what you could verify and whether an incomplete receipt was successfully saved in an approved operator-accessible location.
- At closeout, stop starting new work and close only your own non-model clients. Leave the eligible runtime and model running under operator control.
