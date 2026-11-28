# Using the Colab workstation

## Start your day

Paste the [startup prompt](STARTUP_PROMPT.md) into a Codex chat for `colabBuildOut`. Say whether Codex may reuse the matched runtime and whether you authorize a fresh GPU request or setup if needed. Reuse authority is enough when the verified service is already healthy. Ask for Google access in the same message only if your assignment needs it. Codex checks the approved notebook, the running service and a small synthetic tool call. A successful startup reports both a plain `42` and a `42` delivered through the native tool loop.

The [working notebook](GeminiColab_Workstation.ipynb) is the runnable copy. Codex can stage its reviewed cells, or use a separate restricted copy with permission. Opening it is a way to read it. Run individual cells after Codex verifies the target and authorization.

## Give Codex an assignment

Name the exact inputs you approve, the outcome you want, the allowed destination, and how to verify it. Refer to Google Drive files privately through the approved handoff. Say whether Codex can create copies, make a specific write, or use a specific public source. For uncertain or partial results, ask it to reconcile any existing files before creating more.

The model suggests a tool call. The local broker checks whether the tool, arguments, file and operation are allowed, then does the work and sends the result back. A model saying “I saved it” is only a claim. For a completed write, look for broker execution and an independent read-back of the intended file. A Google prompt or web page cannot grant the model new authority.

### Paste-ready sample assignment

> On the verified workstation, run the working notebook’s `SMOKE = "local"` sample. Generate the disposable stationery inventory fixture with paper 7, paper 2 and ink 3. Verify page 2 of the synthetic PDF, retrieve the matching citation, and return the category totals and overall total. Create the summary PDF and an annotated copy in the notebook’s temporary work folder. Reopen both and verify that the original is unchanged. Keep the work local to Colab. Use no Google Drive writes or public web requests. Report the verified outputs, their exact Colab folder, and what I would need to authorize to keep them after the session ends.

A good response reports **paper 9, ink 3, total 12**, with the source citation on page 2. It names the printed `/content/workstation-inventory-…` folder and identifies `inventory-input.pdf`, `inventory-summary.pdf` and `inventory-annotated.pdf`. The generated and annotated PDFs reopen with two pages. The annotation is only on the copy. Those files are in the Colab runtime’s file browser. Ask for an approved private transfer if you want durable copies.

## Approve a scoped action when needed

When Codex asks to create or change a Google file, verify the operation, destination, file or exact folder and the current revision if an existing file will change. Disposable output goes in `GeminiColab_Agent_Workspace/04_outputs` when you authorize it. Approving Google’s consent lets the app access the files it uses. Approval of an individual write also depends on your assignment and the local broker’s policy.

If Google actually opens the consent screen, use the approved browser profile and select the pilot account. Confirm the **GeminiColab Workstation** app and the permission for Drive files used with the app. Approve only if they match. Wait for “The pilot’s scoped authorization was verified,” then return browser control. Codex checks the actual grant, account and target before continuing. Keep access tokens, codes and file identifiers out of chat messages and saved notebook cells.

## Find and verify outputs

| Location | What to check |
| --- | --- |
| Colab file browser under `/content` | Local sample files and temporary work. Reopen the PDF and check its page count and source page. These files depend on the current session. |
| Drive `04_outputs` | Confirm the exact Markdown and PDF plus the native Doc and Sheet if requested. Reopen each item. Check the citations, the Doc text, the Sheet cells and the totals. |
| Drive `05_memory` | Find the verified checkpoint for the assignment. Its output references should point to the files you just reopened. |
| Drive `06_logs` | Find a redacted receipt for the applicable run. The prior full G4 closeout is `ws13-section9-g4-20261126.json`. Find current results by the current run’s receipt and verified output references. |

If a response is empty, a partial tool run can still have created files. Ask for the last verified step, and check the exact destination and returned IDs privately. A new Doc in the right folder may exist but still be empty. For Sheets, check the actual cells. If all outputs exist, ask for a read-only completion check. If a write is uncertain, approve further writes only after Codex reconciles what actually exists. The G4 pilot completed a Doc and Sheet this way without replaying their writes, and separately resumed a four-format assignment after a stale revision stop.

## Recognize a stalled run and recover

- **Stale session.** Manage sessions lists another notebook, no matching runtime, or a different runtime fingerprint. Have Codex rematch the exact pilot. Older receipts prove earlier results and do not identify a current session.
- **Missing consent.** The runtime responds but Google access is pending, expired or denied. Local work can continue if authorized. Use the consent flow when Google presents it for the affected Google action.
- **Empty final answer.** No usable text or valid named `final_answer` reached the caller. Ask Codex to inspect the last tool receipt, then retry completion alone if the tool results are already verified.
- **Incomplete output.** One format is missing, a file will not reopen, or its cells, citations or revision differ. Treat the job as incomplete until the missing read-backs pass. An interrupted upload is still uncertain until the exact destination has been checked.

For a healthy same-session reuse, repeat the target and ownership checks and a small smoke. Carry forward the historical acceptance evidence and the outputs you have already verified. After a disconnect, use the startup prompt again for the target and current authorization. Continue from the last verified durable checkpoint if the work needs it. Save new changes under the current run’s approved scope.

Fresh-session recovery is optional until you independently supply a fresh runtime and choose to test it. The recovery test starts with empty fresh-runtime storage, verifies the scoped grant, restores the Drive checkpoint and reopens all four saved outputs by their recorded IDs. A clean process and empty folder on the existing runtime can rehearse those steps. WS-14 remains `NOT_RUN`.

For an app running in the same Colab runtime, use the [vLLM API integration guide](VLLM_API_INTEGRATION.md).
