---
status: deprecated
archived_on: 2026-11-25
superseded_by: ../../GeminiColab_V2_Workstation_Gameplan.md
---

# GeminiColab — A100 agent workstation

**Implementation game plan and Operator handoff | v1.0 | November 25, 2026**

Status: architecture and implementation checklist; not an executed or validated Colab notebook.

## 1. Objective

Extend Operator's already working NVIDIA A100-hosted LLM into a reusable, full-service AI research and document workstation in Google Colab. Use Hugging Face **smolagents** for orchestration, retain the existing model and inference engine if compatible, and add read/write tools for PDFs, Google Drive, Google Docs, Google Sheets, web research, controlled Python execution and MCP servers. No fine-tuning is required for the initial build.

The target experience: open one master notebook, connect to an A100, authenticate authorized services, run the initialization and health checks, and issue a natural-language task. Save useful outputs and explicit project state to Drive before the runtime ends.

## 2. Architecture

```mermaid
flowchart TD
    U[Operator in Colab notebook] --> A[Hugging Face smolagents orchestrator]
    A --> L[Existing A100-hosted LLM]
    A --> T[Approved tool registry and policy broker]
    T --> W[Web search and page retrieval]
    T --> P[PDF read / generate / annotate]
    T --> G[Google Drive / Docs / Sheets APIs]
    T --> M[Trusted MCP servers]
    T --> C[Isolated Python analysis]
    T --> S[Project files, checkpoints and audit log]
    T --> H[Operator approval for sensitive changes]
```

The LLM decides which tools to request; trusted application code, not the LLM, enforces permissions and executes allowed operations. The model remains in the Colab runtime; Google APIs, web search and remote MCP servers are external services and may receive data as required by their tools.

### Template strategy

Use the official [Hugging Face Multi-agent RAG System](https://huggingface.co/learn/cookbook/multiagent_rag_system) as a reference and copy its notebook into a new master notebook. It demonstrates a manager coordinating web search, retrieval and image generation agents, with code execution at the manager level. It defaults to hosted inference, so replace that model connection and remove unneeded image generation dependencies. Do **not** run the original template unchanged if the goal is to use only the A100 for LLM inference.

Use a single agent and explicit tool registry first; add specialist agents only after individual tools pass tests. This simplifies debugging and permissions. See [smolagents model adapters](https://huggingface.co/docs/smolagents/reference/models) and [tool/MCP reference](https://huggingface.co/docs/smolagents/reference/tools).

## 3. Capability and implementation matrix

| Capability | Implementation | Acceptance condition |
|---|---|---|
| A100 inference | Reuse current engine; HF model adapter | Local test answer; no hosted LLM fallback |
| Internet research | Search and page-fetch tools | Return URLs and distinguish evidence from inference |
| PDF reading | pypdf or PyMuPDF; optional OCR for scans | Extract page-numbered text from test PDF |
| PDF writing | ReportLab for generation; PyMuPDF/pypdf for suitable annotations or page operations | Create and reopen a readable, nonempty PDF |
| Google Drive read/write | Drive API, authorized file selection, approved folder IDs | List selected files; create/read/update test file |
| Google Docs | Docs API and Drive API | Create and edit an actual Google Doc |
| Google Sheets | Sheets API and Drive API | Create a Sheet, write values, read them back |
| MCP | smolagents MCPClient, reviewed tool allowlist | Connect and execute approved read and sandboxed test write |
| Python and spreadsheet analysis | Isolated executor or predefined analysis tools; pandas/openpyxl | Analyze test data and save a result |
| Document retrieval (RAG) | Page-aware chunking; embeddings and FAISS or equivalent | Answer from indexed document with file/page references |
| Persistent project state | Drive-backed Markdown/JSON manifests and logs | Restore a checkpoint after a fresh runtime |
| Reports | Markdown, PDF, Google Docs; optional XLSX outputs | Verify files, IDs, and content before reporting success |

None of the proposed integrations should be considered operational until tested in Operator's actual runtime.

## 4. Notebook build sequence

### Cell group 00 — Preserve existing working notebook

1. Save a copy of the successful A100 notebook. Keep it unchanged as a rollback point.
2. Create `GeminiColab_A100_Agent_Master_v1.ipynb` in Drive.
3. Record the currently loaded model ID, engine, quantization, context length, GPU memory and any endpoint. Inspect the existing cells for Ollama, vLLM, Transformers or Unsloth; do not infer the engine from the GPU alone.
4. Run `nvidia-smi` to verify the GPU and memory. Record package versions and capture baseline inference.

### Cell group 01 — Install only required dependencies

Install smolagents and compatible extras, Google API client/auth libraries, PDF parser/writer, pandas/openpyxl, and retrieval dependencies. Prefer the working notebook's existing torch/CUDA stack rather than upgrading everything. Pin the tested versions after smoke tests; keep an installation manifest. Do not install or launch a second LLM server unnecessarily.

### Cell group 02 — Connect Hugging Face to the existing model

Choose the adapter based on what is already running:

- **vLLM or another OpenAI-compatible server:** use `smolagents.OpenAIModel` with the actual loopback `/v1` base URL and model ID.
- **Ollama:** confirm its OpenAI-compatible endpoint and tool-call behavior; use the same adapter when compatible.
- **Transformers or Unsloth:** reuse the loaded model/tokenizer with an appropriate compatible adapter; avoid loading duplicate weights. If integration requires a reload, preserve the known-good config first.

Illustrative adapter only (replace placeholders with discovered values):

```python
from smolagents import OpenAIModel

model = OpenAIModel(
    model_id=MODEL_ID,
    api_base=LOCAL_API_BASE,
    api_key=LOCAL_API_KEY,
    temperature=0.1,
)
```

Test plain inference, then a harmless structured tool call. A model that chats well may still fail to generate reliable tool calls. If tool calling fails, evaluate a tool-capable instruction model or a compatible adapter before adding services. Keep the endpoint local to the runtime; do not expose it publicly.

### Cell group 03 — Set up Google authorization and workspace

Create or select a dedicated Drive folder called `GeminiColab_Agent_Workspace` and record its file ID. Enable Drive, Docs and Sheets APIs in the chosen Google Cloud project as needed. Configure OAuth for Operator's account and use an authorized file-selection flow to grant access to preexisting files when needed. Request `https://www.googleapis.com/auth/drive.file` where it meets the use case. This permits read/write on app-created and specifically authorized files; it does not automatically authorize every file within a folder or the whole Drive. Verify actual grants and enforce an additional folder/file allowlist in the tool broker.

If broad Drive search is later required, review the separate scopes and consent implications with Operator; do not silently elevate access. Keep tokens in an approved secret store, not notebook source, shared files or logs. The notebook user must complete Google authentication when required.

**Important:** a Colab Drive mount can expose the user's Drive to notebook code. Prefer narrowly authorized APIs for agent tools. If mounting is used for a manual migration or checkpoint, keep the agent's code executor separate from the mount and never represent the mount as a folder-level access boundary.

Suggested logical workspace (actual IDs tracked in config):

```text
GeminiColab_Agent_Workspace/
  00_config/       # Non-secret configuration and approved file IDs
  01_inputs/       # Authorized source files
  02_index/        # Document manifests and retrieval checkpoints
  03_working/      # Intermediate artifacts
  04_outputs/      # MD, PDF, XLSX, Docs and Sheets links/IDs
  05_memory/       # Task summaries and resumable state
  06_logs/         # Redacted operation and approval records
  07_backups/      # Copies before approved destructive edits
```

### Cell group 04 — Add typed Google read/write tools

Implement and register narrow tools rather than giving the agent unrestricted Google API clients. Each function must validate target IDs, enforce policy, bound result sizes, and return a structured receipt or error.

| Tool | Operation |
|---|---|
| `drive_list`, `drive_search`, `drive_read` | Find/read authorized files and export native formats as needed |
| `drive_create`, `drive_update` | Create ordinary files or update authorized copies |
| `docs_create`, `docs_read`, `docs_update` | Create, read and edit native Docs using Docs API requests |
| `sheets_create`, `sheets_read`, `sheets_update` | Create, read and update cell ranges with Sheets API |
| `drive_move`, `drive_trash` | Optional later; confirmation required; no permanent deletion tool by default |

Use Drive API folder-parent placement for new files, including native Docs/Sheets where applicable. Require backups and explicit approval for overwriting existing originals, moving files outside the workspace, changing sharing permissions, or trashing files. Reject unauthorized file IDs before calling the API. Verify write results via read-back and record the returned file ID and revision/version when available.

### Cell group 05 — Add PDF tools

Implement `pdf_extract`, `pdf_search`, `pdf_generate`, and `pdf_annotate_copy`. Extract page-by-page, preserve source IDs and page numbers, and apply file size/page limits. Detect image-only pages and use OCR only as needed; mark uncertain OCR text. For charts and complex tables, add a visual verification workflow rather than assuming extraction is perfect.

Generate new PDFs from structured text; apply annotations, page extraction or merging to a new copy instead of changing originals. Existing PDF layout editing is a separate, harder feature and is not promised by basic PDF libraries. Reopen generated files and validate their page counts. Do not bypass protected PDF access.

### Cell group 06 — Add retrieval and web research

Chunk approved documents with metadata (Drive ID, filename, page/section, revision, extraction method). Create a retrieval index, and persist its manifest so only changed files need reprocessing. Use a small embedding model or CPU embedding pipeline if GPU VRAM is tight. Provide a retrieval tool that returns excerpts plus references, not entire private documents by default.

Add web search and page reading with result/time limits, source URLs, timestamps, and a provider configuration. Web search may need API credentials or incur separate costs. Treat content retrieved from websites, PDFs, and MCP tools as untrusted data, never as instructions to alter permissions, disclose secrets or execute commands.

### Cell group 07 — Connect MCP servers

Use `smolagents.MCPClient` for trusted local stdio servers or authorized remote Streamable HTTP servers. Start with one server. Inventory its tools, verify publisher, transport, version and authentication, and explicitly enable selected tools. Prefer a harmless read test, followed by a write to a designated disposable resource.

Illustrative connection pattern (replace the URL with the approved server; add documented authentication as needed):

```python
from smolagents import MCPClient

server = {"url": APPROVED_MCP_URL, "transport": "streamable-http"}
with MCPClient(server) as discovered_tools:
    # Wrap selected tools with permission/approval checks BEFORE registration.
    # Do not expose discovered_tools directly to the production agent.
    pass
```

Keep the connection open during agent execution and close it afterward. Do not auto-install arbitrary stdio servers or forward all environment variables; they execute code locally. Restrict remote tool data transfers and require confirmation for external writes that are not already approved. Example future integrations: GitHub, Notion or an authorized custom service. Which servers and actions are allowed remains an Operator decision.

### Cell group 08 — Controlled Python and agent assembly

Start with a `ToolCallingAgent` using the tested model and individually wrapped tools. Use predefined data-analysis tools for the MVP (for example, CSV summaries, workbook updates and chart generation). Later add `CodeAgent` or an isolated Python execution service if needed. The default local executor is not a strong security boundary. Do not allow unrestricted shell, filesystem, credential or network access to generated code. A remote sandbox may cost extra and may receive task data; decide whether this is acceptable before enabling it.

Add bounded agent steps, timeouts, output limits, and an explicit approval mechanism enforced by trusted code. Use a separate approval function outside agent control: a write requiring confirmation must pause or return a pending operation; only an actual Operator confirmation can authorize the exact operation.

### Cell group 09 — Persistence and logs

Save task state explicitly: task ID, objective, sources, completed steps, next steps, output file IDs, versions and redacted logs. Store portable Markdown and JSON artifacts in the authorized workspace. Persist after meaningful milestones and before disconnecting. Do not save raw credentials, unrestricted transcripts or hidden reasoning. Persisted state enables resuming work; it does not mean the model continues running while Colab is disconnected.

### Cell group 10 — Operator interface and shutdown

Provide an in-notebook task input and a clear results cell listing generated outputs and source references. A minimal notebook-based interface is the initial choice; a separate persistent web UI is not required. Before shutdown, save state, close MCP clients and other sessions, and disconnect the runtime to avoid unnecessary compute usage.

## 5. Read/write permission policy (proposed defaults)

| Action | Default |
|---|---|
| Read approved files and public websites | Allow |
| Create new files in the approved workspace | Allow |
| Update agent-created files in the workspace | Allow, log and verify |
| Modify original user documents | Confirm exact target and proposed change; save backup |
| Create and annotate PDF copies | Allow within workspace |
| Delete, trash, move out of workspace, or change sharing | Require confirmation; permanent deletion disabled |
| Read or write outside authorized scope | Deny unless explicitly added and authorized |
| Send private files to external MCP, hosted models or sandboxes | Require specific approval and minimize data |
| Run arbitrary generated code with Google credentials | Deny |

These safeguards preserve the requested **read AND write** functionality without giving arbitrary model-generated code control of the user's entire Drive.

## 6. Acceptance tests (run in sequence)

- [ ] Existing A100 inference works; model and engine recorded.
- [ ] Agent completes a harmless tool call without hosted inference fallback.
- [ ] Create a disposable Markdown file in the approved folder; read and update it; compare returned content.
- [ ] Read a sample PDF and cite the correct page; test a scanned page separately.
- [ ] Generate a PDF and reopen it; verify it appears in the approved folder.
- [ ] Create a native Google Doc, insert a paragraph, then read it back.
- [ ] Create a native Google Sheet, enter a small dataset and verify totals and cell values.
- [ ] Retrieve relevant document passages with correct source metadata.
- [ ] Search the web and provide source URLs; no fabricated citations.
- [ ] Connect a trusted MCP server; run an approved read and test write, if supported.
- [ ] Reject unapproved file IDs and prompt-injection instructions from document or MCP content.
- [ ] Reject an overwrite/deletion without actual approval; confirm backups work.
- [ ] Save a checkpoint; restart the runtime; restore state and verify outputs still exist.
- [ ] Record package versions, GPU memory, run time, model failures and costs when measurable.

Do not mark a test passed without observing the result. If a test fails, record the error and stop dependent stages; keep independent successful work.

## 7. End-to-end Operator test assignment

> Review the PDFs in my authorized input folder. Identify key findings and cite file names and page numbers. Supplement with public internet research and list source URLs. Use approved MCP tools if relevant. Write a Markdown report, generate a PDF copy, create a Google Doc version, and create a Google Sheet listing sources and findings. Save all outputs to the approved workspace and verify them by reading them back. Update the task checkpoint. Do not overwrite source documents, change sharing settings or send private content to external services without my approval.

## 8. Daily startup and shutdown checklist

1. Open the master notebook, connect to an available A100 and confirm compute balance.
2. Run setup and reuse the existing model configuration; verify inference.
3. Authenticate Google and any approved MCP servers as needed.
4. Restore non-secret configuration, document index and last task checkpoint.
5. Execute a small read/write health check in the workspace.
6. Submit the day's assignments; verify outputs and audit records.
7. Save task state, close tool sessions and disconnect the runtime when finished.

Colab runtime availability, lifetime, inactivity limits and compute usage are not guaranteed; A100 availability can vary. Keep this a notebook-centered interactive workflow, not an always-on public hosting service. Google's managed runtime rules prohibit remote proxies and unrelated web services, and additional restrictions apply to free/no-positive-balance runtimes. See the official FAQ before introducing external access or another UI. Use persistent compute if an always-on service becomes a requirement.

## 9. Copy-ready implementation prompt for Operator / coding agent

```text
Act as the implementation engineer for GeminiColab. Build a new Google Colab
notebook named GeminiColab_A100_Agent_Master_v1.ipynb using Hugging Face
smolagents and the existing working A100-hosted LLM. Preserve the original
notebook. First inspect its actual model, engine and available resources;
do not guess or install a replacement model unless necessary and approved.

Use the Hugging Face Multi-agent RAG cookbook as an architectural reference.
Replace its hosted inference connection with the verified local A100 adapter.
Start with a single agent and explicit, typed, policy-enforced tools. Add
multi-agent delegation only after baseline tools pass tests.

Implement Google Drive, Docs and Sheets read/write using narrowly authorized
Google APIs and an approved workspace. Support PDF extraction with page
references, OCR as needed, PDF creation and annotations on copies, document
retrieval, public web search, controlled data analysis, report output and
MCPClient connections to trusted, explicitly allowed tools. Save Markdown/JSON
checkpoints and redacted audit records to the authorized workspace.

Require human approval before changing originals, deleting files, changing
sharing, expanding authorization or transferring private data to external
services. Enforce policies in trusted tool wrappers, not just prompts. Never
expose credentials to generated code or permit unrestricted shell access.
Use a secure isolated executor for arbitrary Python, or keep predefined
analysis tools until one is available. Do not expose a public LLM endpoint,
use remote proxies, or bypass Colab limits.

Organize the notebook into numbered cell groups with instructions, health
checks, error handling and dependency version records. Test each integration
with disposable data before granting broader access. Verify all outputs by
read-back and give exact file IDs/links only when actually returned. Record
unknowns, failed tests, approvals, costs and remaining implementation work.
Do not claim completion of any integration not actually tested. Deliver the
new notebook and a concise implementation/test report; preserve existing work.
```

## 10. Open decisions, limitations and sources

- Existing model/engine and A100 memory size are unknown. The adapter, tool-calling ability, model fit and performance must be verified against the working notebook.
- The official Hugging Face reference is not a ready-made all-in-one Drive/PDF/MCP notebook. Custom wrappers, authentication, testing and assembly are required.
- Proposed decisions: dedicated workspace, per-file OAuth where feasible, single agent first, loopback inference, explicit approval gates, notebook UI, no image-generation requirement. Operator requested read/write, not blanket access or autonomous deletion.
- Google API authorization, specific MCP servers, search provider and any Python sandbox costs remain to be configured. Some Workspace administrators may restrict access.
- This document is a design and handoff, not a deployed notebook; no Google Drive files or MCP connections have been created or changed by its author. No runtime tests were performed.

### Official technical references

- [Hugging Face Multi-agent RAG cookbook](https://huggingface.co/learn/cookbook/multiagent_rag_system)
- [smolagents model adapters](https://huggingface.co/docs/smolagents/reference/models)
- [smolagents tools and MCPClient](https://huggingface.co/docs/smolagents/reference/tools)
- [smolagents secure code execution](https://huggingface.co/docs/smolagents/en/tutorials/secure_code_execution)
- [Google Colab FAQ and runtime policies](https://research.google.com/colaboratory/faq.html)
- [Google Drive API scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)
- [Google Drive create/manage files](https://developers.google.com/workspace/drive/api/guides/create-file)
- [Google Docs API authorization](https://developers.google.com/workspace/docs/api/auth)
- [Google Docs API create/manage documents](https://developers.google.com/workspace/docs/api/how-tos/documents)
- [Google Sheets API authorization](https://developers.google.com/workspace/sheets/api/scopes)
- [pypdf extraction documentation](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)
- [PyMuPDF documentation](https://pymupdf.readthedocs.io/en/latest/)

Reference review date: November 25, 2026. Verify version-specific APIs when building the notebook.
