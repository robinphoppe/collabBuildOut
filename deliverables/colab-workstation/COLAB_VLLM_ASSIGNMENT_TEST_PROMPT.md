# Run one assignment on the Colab vLLM workstation

Work in `colabBuildOut` and follow [AGENTS.md](../../AGENTS.md). Own the authorized run and its verification. Use [GeminiColab_Workstation_Adaptive.ipynb](GeminiColab_Workstation_Adaptive.ipynb) as the reviewed source and run one document assignment through `run_adaptive_assignment`. Use the real input and acceptance checks below. Skip synthetic smoke, suites, capacity trials, and WS-01 through WS-14.

## Operator-supplied run details

- **Private handoff** — [Approved saved adaptive notebook and revision, browser profile, allowed GPU tier and serving profile, and private evidence location.]
- **Mode** — [Start / Resume with the original private assignment location.]
- **Input and goal** — [One approved short PDF, Markdown, UTF-8 text file, or Google Doc. Supply its exact revision and approved read scope in the private handoff. Describe the requested result.]
- **Output and success checks** — [One new Markdown report in the exact approved `04_outputs` parent. Supply its title and what the report must contain. Choose one known fact and an identifiable source citation to check on read-back.]
- **Live authority** — [Confirm authorized reuse of the matched service and, if required, transient staging of the reviewed cells. Approve the exact output write and separately approve checkpoint writes to the exact `05_memory` folder. Identify the approved route for checking the final upload payload and destination.]

## Match the notebook and reuse the service

1. Keep one agent responsible for live actions. Match the saved notebook identity and revision, the ordered sources to execute, and the active runtime binding. Make the read-only identity and hardware probe the first runtime action. Measure GPU model and total memory. Require one full A100 80 GB-class GPU or higher tier allowed for this run. Stop at identity and hardware confirmation if the assigned GPU is below the floor.
2. Apply the notebook identity, GPU, and owned-service checks in [POST_CONNECTION_PROMPT.md](POST_CONNECTION_PROMPT.md). Use `STARTUP_MODE = "reuse"` and the existing private bearer. Verify the exact owner, one loopback vLLM service, effective backend, pinned model revision, and approved serving profile. Leave allocation, installs, downloads, launches, saved notebook changes, and lifecycle controls outside this run. Keep credentials and private identifiers in the approved handoff.

## Run and verify the assignment

1. Open the existing scoped Google workspace. Verify the intended account, actual `drive.file` grant, selected input revision, exact allowed operation and output parent, and separate checkpoint permission. Use the notebook’s **Run a document assignment** section to stage only the needed definitions. Call `run_adaptive_assignment` using the real objective and success checks, and set `required_text` for any literal acceptance checks. [Entry point source](adaptive/assignment.py)
2. In Start, save and independently read back the reserved journal root and output ID through the approved private handoff before the job advances. Use the existing exact transfer grant or the approved `authorize_upload` check for the final payload and destination. Ask only for a missing decision that blocks the run. On interruption or an uncertain write, reconcile the same journal and exact reserved output first. Use Resume with the unchanged assignment and original location. Pause writes if the result stays uncertain.
3. Independently reopen the exact Markdown file in Drive. Verify its parent, revision, stated fact, and citation against the approved source revision. Confirm the journal records a completed stage pointing to that verified artifact and that the caller received the native `final_answer`. Keep the full artifact and checkpoint references private. Report the verified result and where I can find it. If blocked, give the exact reason, last verified checkpoint, and remaining work.
