---
status: deprecated
archived_on: 2026-11-25
superseded_by: ../../GeminiColab_V2_Workstation_Checklist.md
---

# GeminiColab V2 checklist and A100 workstation integration review

**November 25, 2026**

Use the four-step G4-first checklist for inference startup. Add a single handoff after result export for sessions that need agent tools. Prepare those tools in a separate notebook copy and use the proven A100 80 GB configuration for the initial pilot if available. The previous G4 request received an A100, so G4 inference still needs its own live pass. [G4-first checklist](../../GeminiColab_V2_Preflight_Checklist.md) · [A100 run record](../../GeminiColab_V2_Run_Checklist.md)

## What the gameplan adds

| Gameplan finding | Where it belongs |
| --- | --- |
| Preserve a rollback copy, record package versions, and verify inference before adding tools (§§4, 6). | Keep the saved inference notebook as the baseline and develop the agent workstation in a copy. The existing hardware check, dependency pins, smoke test, and JSON export already cover routine startup evidence. [Notebook](../../GeminiColab_V2_vLLM_Inference.ipynb) · [Dependency manifest](../../vLLM_Dependency_Manifest.txt) |
| Use one `ToolCallingAgent` with typed, explicitly enabled tools (§§2, 4). | Make one structured tool call the workstation's first acceptance test. Use a deterministic local utility and verify the tool name, arguments, result, and final answer before adding credentials, external services, or specialist agents. [Gameplan](GeminiColab_A100_Agent_Workstation_Gameplan_v1.md) |
| Add authorized Drive, Docs, Sheets, PDF, web, retrieval, MCP, and data-analysis capabilities (§§3–6). | Enable capabilities per assignment after inference passes. Start with one disposable workspace file. Then test each required integration independently and verify its output by reading it back. [Gameplan](GeminiColab_A100_Agent_Workstation_Gameplan_v1.md) |
| Persist task state and test recovery (§§4, 6, 8). | Keep section 9 for the inference result. In workstation runs, also save a redacted Markdown or JSON checkpoint in the authorized workspace. Include task status, source references, output IDs, and the next step. Verify restoration in a fresh runtime as a separate acceptance test. [Gameplan](GeminiColab_A100_Agent_Workstation_Gameplan_v1.md) |

## Resolve the model connection first

The gameplan lists the engine, model, and A100 memory as open questions. The saved receipt establishes **A100 SXM4 80 GB, vLLM 0.32.0 + CUDA 12.9, and pinned GPT-OSS-120B MXFP4**. The run passed the text smoke test (`42`) and the same-conversation follow-up (`43`). The local notebook instantiates `vllm.LLM` in the Python kernel and calls `llm.generate` with Harmony-formatted prompts. A structured tool-call round trip and an HTTP serving path remain untested. [A100 receipt](../../GeminiColab_V2_A100_Run_2026-11-25.json) · [Notebook sections 6–8](../../GeminiColab_V2_vLLM_Inference.ipynb)

Try an in-kernel `smolagents` model adapter first so the pilot can reuse the loaded engine. Have the adapter pass tool schemas to the model, return structured calls to the agent, and carry the tool result back into the next model turn. If an HTTP adapter is needed, evaluate one notebook-local vLLM server bound to loopback. In that copy, use the server as the sole model load and run the baseline smoke test through it. `OpenAIModel` requires an OpenAI-compatible endpoint, and vLLM documents a GPT-OSS tool parser for its serving path. Verify that path against the pinned model and Colab runtime before using it. The Hugging Face RAG cookbook uses hosted inference by default. Use its architecture as a reference and verify that model calls stay local in the pilot. [smolagents adapters](https://huggingface.co/docs/smolagents/reference/models) · [vLLM tool calling](https://docs.vllm.ai/en/v0.32.0/features/tool_calling/) · [Hugging Face cookbook](https://huggingface.co/learn/cookbook/multiagent_rag_system) · [Colab runtime rules](https://research.google.com/colaboratory/faq.html#resource-limits)

## Proposed checklist addition

Add this line after step 4 of the preflight when adopting the workstation workflow.

> **Optional workstation startup.** After the inference smoke test passes and the result is saved, confirm that the run covers the extra time and selected services. Complete the [workstation checks](GeminiColab_V2_Checklist_Workstation_Integration_Review.md#proposed-checklist-addition) before submitting a tool-assisted task.

- [ ] **Prove local tool calling.** In the workstation copy, run a deterministic, typed local tool through the agent and verify that the model uses its returned result. Keep one model load and record the adapter and package versions. Prepare dependency checks and test fixtures before requesting paid GPU time. The existing 37-minute cold-fetch gate covers inference startup and closeout. Budget any tool testing separately within the approved run scope. [G4-first checklist](../../GeminiColab_V2_Preflight_Checklist.md)
- [ ] **Enable only the tools the assignment needs.** For Google tools, use per-file OAuth where it suffices and verify authorization for the exact input and output IDs, including files inside the selected folder. Use trusted wrappers to enforce file and tool allowlists, bounded execution, and the gameplan's approvals for sensitive changes or private transfers. For MCP, enable specific tools from a reviewed server. Use predefined Python analysis tools until an isolated executor has been validated. [Drive scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth) · [smolagents MCP tools](https://huggingface.co/docs/smolagents/reference/tools) · [Secure code execution](https://huggingface.co/docs/smolagents/en/tutorials/secure_code_execution)
- [ ] **Verify a disposable read/write task.** Create a test Markdown file in the authorized workspace, update it, and read it back. Verify that the tool wrapper rejects an out-of-scope file ID and treats instructions in retrieved content as data. Add checks for the selected capability, such as page references for PDFs, expected cells for Sheets, source URLs for web research, or an approved MCP read. Record each result before enabling real inputs. [Gameplan acceptance tests](GeminiColab_A100_Agent_Workstation_Gameplan_v1.md#6-acceptance-tests-run-in-sequence)
- [ ] **Save outputs and state.** Read back the requested outputs, save the checkpoint and redacted operation records, and close the workstation's tool clients. The operator decides when to disconnect from Colab and handles it directly. Test that a fresh runtime can restore the saved task state and artifacts. Initialize inference again when resuming model work. [Operator workflow](../../AGENTS.md) · [Gameplan persistence](GeminiColab_A100_Agent_Workstation_Gameplan_v1.md#cell-group-09--persistence-and-logs)

Use the gameplan's multi-format assignment as the final integration test after the required tools pass on their own. Read back the native Doc and Sheet, reopen the generated PDF, and verify the report's page and web citations against the sources. For the next G4-only validation, run the existing four steps and record the actual Blackwell allocation, kernels, and smoke result. Run the workstation checks on G4 after its inference baseline passes. [Gameplan end-to-end assignment](GeminiColab_A100_Agent_Workstation_Gameplan_v1.md#7-end-to-end-operator-test-assignment)
