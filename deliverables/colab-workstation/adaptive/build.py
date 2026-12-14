"""Bundle the adaptive cells and unchanged workstation helpers into a standalone notebook."""

import argparse
import json
from pathlib import Path
from textwrap import dedent


SOURCE = Path(__file__).resolve().parent
DELIVERABLE = SOURCE.parent
BASELINE = DELIVERABLE / "GeminiColab_Workstation.ipynb"
COLD_TRIAL = DELIVERABLE / "GeminiColab_Workstation_A100_16384_Cold_Start.ipynb"
LOCK_HASHES = DELIVERABLE.parent.parent / "GeminiColab_V2_Workstation_requirements.hashes.txt"
UV_BOOTSTRAP = "uv==0.13.10 --hash=sha256:7cc9c41b43d583e34c781fd3446405b06e9c5fa2db468ce2a534d353db6429e5"
OUTPUT = DELIVERABLE / "GeminiColab_Workstation_Adaptive.ipynb"


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"The reviewed baseline changed near {before[:100]!r}")
    return source.replace(before, after, 1)


def source_of(cell):
    return "".join(cell["source"])


def set_source(cell, source):
    cell["source"] = source.strip("\n").splitlines(keepends=True)
    cell["source"][-1] = cell["source"][-1].removesuffix("\n")


def cell(kind, ident, source):
    result = {"cell_type": kind, "id": ident, "metadata": {}}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    set_source(result, dedent(source))
    return result


INTRO = """
# GeminiColab Workstation Adaptive

Use this notebook for the pinned GPT-OSS 120B MXFP4 inference workstation. The default contract allows 8,192 total tokens, reserves 1,024 for output, and serves one request at a time. The public checkpoint is shared across assignments. Drive stores assignment progress and output references.

1. Match this saved notebook and its actual Colab assignment. Supply `GEMINICOLAB_RUNTIME_SHA256` through the approved private handoff. `review` displays preflight. `reuse` verifies an existing matching server. `prepare` may launch one owned server after preflight and any authorized setup.
2. Read the detected hardware, selected plan, and estimated memory before setup. Lower-tier assignments stop at the hardware check. The operator controls model shutdown and runtime disconnect.
3. Supply `GEMINICOLAB_LOOPBACK_BEARER` privately for live serving. Use the current server's value for reuse. Use a reviewed serving profile with current hardware and backend evidence.
4. Follow **Run a document assignment** for the new entry point. It uses the scoped broker and the Drive journal. Keep the notebook and model lifecycle under operator control.

The G4 8,192-token configuration carries forward prior serving evidence. G4 16,384 and 32,768, A100 8,192 and 16,384, and H100 8,192 are validation candidates for this notebook. L4, T4, A100 40 GB, partitioned devices and unreviewed models report a preflight block. Cross-GPU recovery and freshly sampled startup margins need live acceptance.
"""


PREFLIGHT = '''
def verified_hardware_handoff():
    verify_pilot_handoff()
    gpu = eligible_gpu(probe_gpus())
    if RUN_PLAN is None or RUN_GPU is None:
        raise WorkstationBlocked("Run the adaptive preflight before setup or inference")
    current = choose_serving_plan(gpu, TOTAL_CONTEXT, MAX_OUTPUT_TOKENS, CHECKPOINT_BYTES,
                                  min_free_mib=MIN_FREE_MIB, memory_retry=MEMORY_RETRY)
    if (current != RUN_PLAN or gpu.capability != RUN_GPU.capability
            or gpu.total_mib != RUN_GPU.total_mib or gpu.driver != RUN_GPU.driver):
        raise WorkstationBlocked("The measured GPU or serving settings changed after preflight")
    if STARTUP_MODE not in {"prepare", "reuse"} or (not current.qualified and ALLOW_CANDIDATE_PROFILE is not True):
        raise WorkstationBlocked("Select the authorized startup mode and profile in preflight first")
    return {"gpu": gpu.name, "total_mib": gpu.total_mib, "free_mib": gpu.free_mib,
            "driver": ".".join(map(str, gpu.driver)), "mode": STARTUP_MODE}


def adaptive_preflight():
    verify_pilot_handoff()
    devices = probe_gpus()
    for gpu in devices:
        print({"gpu": gpu.name, "profile": profile_name(gpu), "architecture": gpu.architecture,
               "compute_capability": gpu.capability,
               "total_mib": gpu.total_mib, "free_mib": gpu.free_mib, "partitioned": gpu.partitioned,
               "driver": ".".join(map(str, gpu.driver)), "native_precision": gpu.native_precision})
    gpu = eligible_gpu(devices)
    resources = host_resources(HUB_CACHE)
    try:
        installed_torch = package_metadata.version("torch")
    except package_metadata.PackageNotFoundError:
        installed_torch = "missing"
    print({**resources, "python": sys.version.split()[0], "installed_torch": installed_torch,
           "required_torch": "2.13.0+cu129", "required_cuda_build": "12.9"})
    if sys.version_info[:2] != (3, 13):
        raise WorkstationBlocked("The reviewed package lock requires Python 3.13")
    plan = choose_serving_plan(gpu, TOTAL_CONTEXT, MAX_OUTPUT_TOKENS, CHECKPOINT_BYTES,
                               min_free_mib=MIN_FREE_MIB, memory_retry=MEMORY_RETRY)
    print({**asdict(plan), "activation_dtype": "bfloat16", "weight_format": "MXFP4", "concurrency": 1,
           "attention": "TRITON_ATTN", "moe": "marlin", "cpu_offload": False,
           "memory_estimate": "Disk-size weight estimate plus BF16 KV and a 4 GiB workspace estimate"})
    if STARTUP_MODE == "prepare" or (STARTUP_MODE == "review" and not OWNERSHIP_FILE.exists()):
        plan.verify_free_memory(gpu)
    if STARTUP_MODE != "review" and not plan.qualified and ALLOW_CANDIDATE_PROFILE is not True:
        raise WorkstationBlocked("This configuration needs explicit authorization for live validation")
    return gpu, plan


RUN_GPU = RUN_PLAN = None
if os.environ.get("GEMINICOLAB_RUNTIME_SHA256") or STARTUP_MODE != "review":
    RUN_GPU, RUN_PLAN = adaptive_preflight()
else:
    print("Review mode. Supply the exact Colab runtime fingerprint privately to display the read-only preflight.")
'''


INSTALL = '''
def verify_or_install_pins():
    try:
        return pin_fingerprint()
    except WorkstationBlocked:
        if STARTUP_MODE != "prepare" or ALLOW_PACKAGE_INSTALL is not True:
            raise
    gpu = verified_hardware_handoff()
    if (OWNERSHIP_FILE.exists() or OWNERSHIP_FILE.is_symlink() or START_PENDING_FILE.exists()
            or START_PENDING_FILE.is_symlink() or gpu_processes() or not loopback_port_is_free()):
        raise WorkstationBlocked("Package preparation requires an idle verified GPU and serving port")
    reserve = 10 * GIB + (0 if checkpoint_files_match(checkpoint_cache()) else CHECKPOINT_BYTES)
    if host_resources(HUB_CACHE)["disk_free_mib"] * 1024 ** 2 < reserve:
        raise WorkstationBlocked("Insufficient disk for dependency staging and the pinned snapshot")
    if gpu["free_mib"] * 100 < gpu["total_mib"] * RUN_PLAN.utilization_pct:
        raise WorkstationBlocked("Free VRAM dropped below the preparation budget")
    with TemporaryDirectory(prefix="workstation-lock-") as directory:
        lock = Path(directory) / "reviewed-constraints.txt"
        lock.write_text(LOCKED_REQUIREMENTS, encoding="utf-8")
        hashes = Path(directory) / "reviewed-hashes.txt"
        hashes.write_text(LOCKED_HASHES, encoding="utf-8")
        bootstrap = Path(directory) / "uv-bootstrap.txt"
        bootstrap.write_text(UV_BOOTSTRAP + "\\n", encoding="utf-8")
        commands = (
            [sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--require-hashes",
             "-r", str(bootstrap)],
            [sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable,
             "--only-binary", ":all:", "--torch-backend", "cu129", "-r", str(lock), "-c", str(hashes)],
        )
        for command in commands:
            try:
                subprocess.run(command, capture_output=True, timeout=600, check=True)
            except (OSError, subprocess.SubprocessError):
                raise WorkstationBlocked("The authorized pinned installation failed. Verify the package environment.") from None
    importlib.invalidate_caches()
    return pin_fingerprint()
'''


LAUNCH = '''
STARTUP_MEMORY = None
STARTUP_READY = False
if STARTUP_MODE != "review":
    measured = verified_hardware_handoff()
    loopback_bearer()
    SNAPSHOT, PINS = verify_dependencies_and_artifacts()
    import httpx

    evidence = {"hardware": measured, "memory_samples": [], "stage_events": [],
                "sampling_errors": [], "startup_error_signals": []}
    monitor = TrialMemory(evidence)
    try:
        with monitor:
            OWNER = start_or_reattach_server(SNAPSHOT, PINS, on_launch=monitor.launching)
            monitor.event("service_verification")
            LIVE_BACKEND = effective_backend_evidence(OWNER, SNAPSHOT)
    finally:
        STARTUP_MEMORY = summarize_memory(evidence, MIN_FREE_MIB or None)
        print({"startup_memory": STARTUP_MEMORY, "startup_error_signals": evidence["startup_error_signals"]})
    print({"reused": OWNER["reattached"], "model": MODEL_ID, "profile": RUN_PLAN.profile,
           "backend": LIVE_BACKEND["attention_backend"], "kv_tokens": LIVE_BACKEND["measured_kv_cache_tokens"]})
    if (not OWNER["reattached"] and MIN_FREE_MIB and STARTUP_MEMORY["status"] != "MEETS_SAMPLED_MARGIN"):
        raise WorkstationBlocked("The owned startup did not establish the requested sampled VRAM margin")
    STARTUP_READY = True
'''


WORKFLOW_DOC = """
## Run a document assignment

Verify the exact saved notebook and permitted hardware before executing live cells. Use `reuse` for the approved owned service. Run the preparation and definition cells through the assignment entry point. The optional smoke cells are below it.

- Build a `DocumentAssignment` with the objective, a tuple of `AssignmentSource` values, a tuple of `AssignmentOutput` values, and a tuple of success checks. Each source supplies an alias, Drive file ID, revision, and parent. The reader supports PDFs, UTF-8 text and Markdown files, and native Google Docs. Each output supplies a stable key, title, MIME type, exact approved `04_outputs` parent, and any exact text that must appear in the artifact. Choose PDF, UTF-8 text, or Markdown. For multiple copies of the same report, put text or Markdown first.
- Use the approved `open_google_workspace` with the intended account, actual `drive.file` grant, and exact broker configuration. Pass that workspace, the approved checkpoint folder ID, and the separate permission for checkpoint writes to `run_adaptive_assignment`.
- In `mode="start"`, supply a trusted `save_location` callback. Save and independently read back the journal root and reserved output IDs in the approved private handoff before returning `True`. Keep the location private. If the assignment already has a location, use `mode="resume"` with the original `AssignmentLocation` and assignment. Use Resume after an interrupted write or final response.
- The broker enforces exact payload approval before each upload. Use existing exact transfer grants or supply a trusted `authorize_upload` callback to verify current approval for the given output, destination and payload digest. Keep payloads and credentials private. Return `True` only for an authorized upload.
- Capture the returned result in the executing process and check the verified artifacts against the assignment. Keep artifact IDs and revisions in the approved private handoff.

From a transient execution cell, use the real assignment and values from the approved private handoff.

```python
result = run_adaptive_assignment(
    assignment, workspace, mode="start", checkpoint_folder=approved_checkpoint_folder,
    allow_checkpoint_write=checkpoint_write_approved,
    save_location=save_private_location, authorize_upload=check_upload_approval,
)
```

To resume, use `mode="resume"` and `location=original_location` in place of the Start mode and its locator writer.

## Existing stage and demo entry point

Use `prepare` or `reuse` and finish the plain and native tool smoke checks below. Open the existing scoped Google workspace with the approved private OAuth grant, `PolicyBroker` folders, and fresh file grants. The caller authorizes the typed journal writer once for the exact `05_memory` folder. Assignment tool writes use the scoped broker and their existing operation-specific approvals.

- **New assignment.** Call `reserve_assignment_root(workspace, allow_checkpoint_write=True)` and preserve the returned ID privately before initializing. Call `open_adaptive_assignment` with that ID and `create=True` once.
- **Resume.** Call `open_adaptive_assignment` with the same ID, the original workload digest, and the same ordered stages. It reads the latest valid checkpoint and verifies recorded output references. Call `assignment.advance()` to finish pending work, or pass `max_stages` to pause at a stage boundary. `assignment.checkpoint()` records a manual checkpoint. Each stage records an automatic checkpoint at its start and after verification. Divide long assignments into independently verifiable work units to control how much uncommitted work can be lost.
- **Workload identity.** Compute `workload_sha256` from the input IDs and revisions, prompts, tool definitions, sampling settings or seeds, and output requirements. Use stable stage keys and change the digest when work semantics change. The notebook also includes the model revision, dependency pins and token limits in the compatibility check. Keep the locator and authorized file grants in the private handoff. The journal contains hashes and opaque IDs.
- **Resume a write.** Define a stage with both `verify(result)` and a **read-only** `reconcile(intent_id)`. Use the intent ID in the approved output identity, then independently read back the ID, revision and contents. Return `None` when the outcome is uncertain and the runner will stop before repeating the write. For native Docs and Sheets, verify the actual content and current revision. The runner cannot infer whether a creation completed from a timeout or a file name alone.
- **OOM or failed startup.** Preserve the last committed checkpoint and output IDs. For an authorized memory-only trial, `MEMORY_RETRY=True` selects lower GPU utilization and a 1,024-token internal prefill chunk. This keeps the pinned model and request contract. The same ownership and fit checks apply. On the same idle runtime, an operator-authorized retry can archive a verified, already-stopped adaptive owner using the private `GEMINICOLAB_STOPPED_OWNER_SHA256` handoff. Unresolved launches block retries.

The root is a private Drive file ID. A new runtime walks its checkpoint chain and compares the workload digest before invoking stages. Earlier schema-1 snapshots from the baseline can be opened with `restore_drive_checkpoint` and reconciled by their recorded output IDs. The adaptive runner uses schema 2 for new assignments. Treat live cross-GPU recovery as unverified until the same assignment resumes on independently verified eligible hardware.
"""


WORKFLOW = '''
def reserve_assignment_root(workspace, *, allow_checkpoint_write=False):
    return DriveJournal(workspace, allow_write=allow_checkpoint_write).reserve()


def open_adaptive_assignment(workspace, root, workload_sha256, stages, *, create=False,
                             allow_checkpoint_write=False):
    if STARTUP_MODE == "review" or not globals().get("ASSIGNMENT_READY"):
        raise WorkstationBlocked("Complete the owned service readiness and startup smoke checks first")
    require_same_service()
    return _open_adaptive_journal(workspace, root, workload_sha256, stages, create=create,
                                  allow_checkpoint_write=allow_checkpoint_write)


def _open_adaptive_journal(workspace, root, workload_sha256, stages, *, create=False,
                           allow_checkpoint_write=False):
    if not matches(r"[0-9a-f]{64}", workload_sha256):
        raise WorkstationBlocked("Supply the original workload's SHA-256 digest")
    lowest = STARTUP_MEMORY["lowest"] if STARTUP_MEMORY and not OWNER["reattached"] else None
    attempt = Attempt(RUN_PLAN.profile, RUN_GPU.total_mib, RUN_PLAN.utilization_pct,
                      RUN_PLAN.prefill_tokens, lowest["free_mib"] if lowest else None)
    contract = {"assignment_sha256": workload_sha256, "model": MODEL_ID, "revision": REVISION,
                "pins": PINS, "weight_format": "MXFP4", "dtype": "bfloat16", "context": TOTAL_CONTEXT,
                "output_tokens": MAX_OUTPUT_TOKENS, "parser": "openai"}
    store = DriveJournal(workspace, allow_write=allow_checkpoint_write)
    assignment = AssignmentJournal(store, root, contract, stages, attempt)
    if create:
        assignment.initialize()
    else:
        assignment.restore()
    return assignment


def run_demo_inference(prompt, expected):
    with (WORK_DIR / "request.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        workers = require_same_service()
        answer = run_plain_smoke(prompt, expected)
        if require_same_service() != workers:
            raise WorkstationBlocked("GPU worker ownership changed during the assignment stage")
    return StageResult(metric=int(answer))


def demo_assignment_stages():
    return [Stage("add", lambda _: run_demo_inference("What is 31 plus 11? Reply with the number only.", "42")),
            Stage("subtract", lambda _: run_demo_inference("What is 100 minus 57? Reply with the number only.", "43"))]


# Stage private inputs only in the authorized execution process.
# demo_digest = digest(b"workstation-assignment-demo-v1")
# assignment = open_adaptive_assignment(workspace, private_root, demo_digest, demo_assignment_stages(),
#                                      create=True, allow_checkpoint_write=True)
# print(assignment.advance(max_stages=1))
# After a new preflight and both smoke checks, call open_adaptive_assignment with create=False,
# the same root and digest, and current approved workspace grants. Then call assignment.advance().
'''


def configure_assignment_upload(broker):
    source = source_of(broker)
    source = replace_once(
        source, "def create_blob(self, parent, title, mime_type, raw, *, disposable=False, original=False):",
        "def create_blob(self, parent, title, mime_type, raw, *, disposable=False, original=False,\n"
        "                    reserved_id=None, assignment_properties=None):",
    )
    source = replace_once(
        source, "return self._create_verified_blob(parent, title, mime_type, raw, disposable, original)",
        "return self._create_verified_blob(parent, title, mime_type, raw, disposable, original,\n"
        "                                          reserved_id=reserved_id, assignment_properties=assignment_properties)",
    )
    source = replace_once(
        source, "def _create_verified_blob(self, parent, title, mime_type, raw, disposable, original):",
        "def _create_verified_blob(self, parent, title, mime_type, raw, disposable, original, *,\n"
        "                              reserved_id=None, assignment_properties=None):",
    )
    source = replace_once(source, """        result = self.execute(self.drive.files().create(body={'name': title, 'parents': [parent], 'mimeType': mime_type}, media_body=upload, fields=DRIVE_METADATA))
        grant = self._adopt(result, parent, original=original, disposable=disposable)""", """        body = {'name': title, 'parents': [parent], 'mimeType': mime_type}
        if reserved_id is not None or assignment_properties is not None:
            if (not file_id(reserved_id) or type(assignment_properties) is not dict
                    or assignment_properties.keys() != {'assignmentKey', 'assignmentIntent', 'assignmentSha256'}
                    or not all(matches(r'[0-9a-f]{64}', value) for value in assignment_properties.values())
                    or assignment_properties['assignmentSha256'] != digest(raw)):
                raise WorkstationBlocked('The assignment upload requires its reserved ID and exact intent')
            body.update(id=reserved_id, appProperties=assignment_properties)
        result = self.execute(self.drive.files().create(body=body, media_body=upload, fields=DRIVE_METADATA))
        if reserved_id is not None and result.get('id') != reserved_id:
            raise WorkstationBlocked('Drive returned a different output ID')
        grant = self._adopt(result, parent, original=original, disposable=disposable)""")
    set_source(broker, source)


def build():
    notebook = json.loads(BASELINE.read_text(encoding="utf-8"))
    cold = json.loads(COLD_TRIAL.read_text(encoding="utf-8"))
    intro, config, handoff, assets, lock, dependencies, server_doc, server, _, *tail = notebook["cells"]
    set_source(intro, dedent(INTRO))
    settings = replace_once(source_of(config), "GPU_DRIVER_FLOOR = (575, 51, 3)\nGPU_MEMORY_UTILIZATION = 0.94",
                            "ALLOW_CANDIDATE_PROFILE = False\nALLOW_PACKAGE_INSTALL = False\n"
                            "MEMORY_RETRY = False\nMIN_FREE_MIB = 0  # Use the agreed sampled margin when supplied")
    settings = ("from importlib import metadata as package_metadata\nimport importlib\n"
                "from tempfile import TemporaryDirectory\n\nSTARTUP_READY = ASSIGNMENT_READY = False\n" + settings)
    set_source(config, settings)
    identity = source_of(handoff)
    identity = identity[identity.index("class PolicyDenied"):identity.index("def verified_hardware_handoff")]
    set_source(handoff, replace_once(identity, '{"reuse", "prepare"}', '{"review", "reuse", "prepare"}'))

    checks = replace_once(source_of(dependencies), 'from importlib import metadata as package_metadata\n\n\n', '')
    checks = replace_once(checks, 'def verify_g4_kernels():', 'def verify_profile_kernels():')
    checks = replace_once(checks, 'import torch\nfrom vllm.platforms', 'import sys\nimport torch\nfrom vllm.platforms')
    checks = replace_once(checks, 'torch.cuda.get_device_capability(0) == (12, 0)',
                          'torch.cuda.get_device_capability(0) == tuple(map(int, sys.argv[1].split(".")))\n'
                          'assert torch.cuda.is_bf16_supported(including_emulation=False)')
    checks = replace_once(checks, '[sys.executable, "-c", probe]',
                          '[sys.executable, "-c", probe, ".".join(map(str, RUN_GPU.capability))]')
    checks = replace_once(checks, 'fingerprint = pin_fingerprint()\n    verify_g4_kernels()',
                          'fingerprint = verify_or_install_pins()\n    verify_profile_kernels()')
    pinned_hashes = (f"LOCKED_HASHES = {LOCK_HASHES.read_text(encoding='utf-8')!r}\n"
                     f"UV_BOOTSTRAP = {UV_BOOTSTRAP!r}\n")
    set_source(dependencies, checks + "\n\n" + pinned_hashes + dedent(INSTALL))

    serve = replace_once(source_of(server), '"--max-num-seqs", str(MAX_CONCURRENT_REQUESTS), "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),',
                         '"--max-num-seqs", str(MAX_CONCURRENT_REQUESTS), *RUN_PLAN.engine_args,')
    serve = replace_once(serve, 'def start_or_reattach_server(snapshot, fingerprint):',
                         'def start_or_reattach_server(snapshot, fingerprint, *, on_launch):')
    serve = replace_once(serve, '''            if measured["free_mib"] < measured["total_mib"] * GPU_MEMORY_UTILIZATION:
                raise WorkstationBlocked("Insufficient free GPU memory for the reviewed configuration")''',
                         '            RUN_PLAN.verify_free_memory(eligible_gpu(probe_gpus()))')
    serve = replace_once(serve, '        measured = verified_hardware_handoff()', '        verified_hardware_handoff()')
    serve = replace_once(serve, '                proc = subprocess.Popen', '                on_launch(log)\n                proc = subprocess.Popen')
    owner_read = '        owner = read_owner()\n'
    serve = replace_once(serve, owner_read, '')
    serve = replace_once(serve, '        reattaching = owner is not None',
                         '        archive_stopped_adaptive_owner(fingerprint)\n'
                         '        owner = read_owner()\n        reattaching = owner is not None')
    serve = replace_once(serve, '"version": 1, "run_id": id_',
                         '"version": 1, "adaptive_profile": RUN_PLAN.profile, "run_id": id_')
    serve = replace_once(serve, '                    raise WorkstationBlocked("The owned server did not reach readiness")',
                         '''                    signal = next((label for marker, label in STARTUP_ERRORS
                                   if marker in log.read_text(errors="replace").lower()), None)
                    detail = f" ({signal})" if signal else ""
                    raise WorkstationBlocked("The owned server did not reach readiness" + detail)''')
    archival = source_of(cold["cells"][7]).split('def archive_stopped_trial_owner', 1)[1]
    archival = 'def archive_stopped_adaptive_owner' + archival.split('\n\ndef start_cold_trial_server', 1)[0]
    archival = replace_once(archival, 'if STARTUP_MODE != "prepare" or not re.fullmatch',
                            'if STARTUP_MODE != "prepare" or not MEMORY_RETRY or not re.fullmatch')
    archival = replace_once(archival, 'old.get("trial_profile") != TRIAL_PROFILE',
                            'old.get("adaptive_profile") != RUN_PLAN.profile')
    archival = replace_once(archival, 'The earlier A100 trial owner', 'The earlier adaptive server owner')
    set_source(server, serve + "\n\n\n" + archival)
    sampler = replace_once(source_of(cold["cells"][8]), '''    required = {"prelaunch", "startup_loading", "startup_profiling", "startup_cache_warmup",
                "service_verification", "near_boundary", "postcheck"}''',
                           '    required = {"prelaunch", "startup_loading", "startup_profiling", "startup_cache_warmup", "service_verification"}')
    sampler = replace_once(sampler, 'elif missing or missing_markers or report["sampling_errors"]:',
                           'elif missing or missing_markers or report["sampling_errors"] or maximum_gap is None or maximum_gap > 1:')
    smoke = replace_once(source_of(tail[-1]), 'SMOKE = "none"',
                         'ASSIGNMENT_READY = False\nSMOKE_RESULT = None\nSMOKE = "startup" if STARTUP_MODE != "review" else "none"')
    smoke = replace_once(smoke, '    if STARTUP_MODE == "review":', '    if not STARTUP_READY:')
    smoke = replace_once(smoke, '''def run_plain_smoke():
    messages = [{"role": "user", "content": "What is 6 times 7? Reply with the number only."}]''',
                         '''def run_plain_smoke(prompt="What is 6 times 7? Reply with the number only.", expected="42"):
    messages = [{"role": "user", "content": prompt}]''')
    smoke = replace_once(smoke, 'value.strip() != "42"', 'value.strip() != expected')
    smoke = replace_once(smoke, 'Plain loopback completion did not return visible 42',
                         'Plain loopback completion did not return the expected visible answer')
    smoke = replace_once(smoke, '        if require_same_service() != workers:', '''        if SMOKE == "startup" and not RUN_PLAN.qualified:
            target = TOTAL_CONTEXT - MAX_OUTPUT_TOKENS
            _, messages = fit_prompt(target, fact_messages, count_served_prompt)
            boundary = {}
            plain_trial(messages, FACTS, boundary, target)
            SMOKE_RESULT["candidate_boundary"] = boundary
        if require_same_service() != workers:''')
    smoke = replace_once(smoke, '        print(SMOKE_RESULT)', '        ASSIGNMENT_READY = SMOKE == "startup"\n        print(SMOKE_RESULT)')
    readiness = smoke[smoke.index("def require_same_service"):smoke.index("def run_plain_smoke")]
    smoke = replace_once(smoke, readiness, "")
    set_source(tail[-1], smoke)
    trial_checks = source_of(cold["cells"][11]).split("\n\ndef native_trial", 1)[0]
    trial_checks = trial_checks[trial_checks.index("FACTS ="):]
    trial_checks = (trial_checks[:trial_checks.index("\n\ndef tool_task")]
                    + trial_checks[trial_checks.index("\n\ndef fit_prompt"):])
    hardware = (SOURCE / "hardware.py").read_text(encoding="utf-8")
    recovery = (SOURCE / "recovery.py").read_text(encoding="utf-8")
    recovery = replace_once(recovery, "from hardware import WorkstationBlocked\n\n\n", "")
    assignment = (SOURCE / "assignment.py").read_text(encoding="utf-8")
    configure_assignment_upload(next(item for item in tail if item["id"] == "scoped-google-broker"))
    notebook["cells"] = [intro, config, cell("code", "adaptive-hardware", hardware), handoff,
                         cell("code", "adaptive-preflight", PREFLIGHT), assets, lock, dependencies, server_doc,
                         server, cell("code", "adaptive-sampling", sampler), cell("code", "adaptive-launch", LAUNCH),
                         *tail[:-1], cell("code", "adaptive-owned-service", readiness),
                         cell("markdown", "adaptive-workflow-guide", WORKFLOW_DOC),
                         cell("code", "adaptive-journal", recovery), cell("code", "adaptive-workflow", WORKFLOW),
                         cell("code", "adaptive-document-assignment", assignment),
                         cell("code", "adaptive-candidate-smoke", trial_checks), tail[-1]]
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            compile(source_of(item), item["id"], "exec")
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify that the checked-in notebook matches its sources")
    args = parser.parse_args()
    rendered = build()
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != rendered:
            parser.exit(1, "Regenerate the adaptive notebook before publishing.\n")
    else:
        OUTPUT.write_text(rendered, encoding="utf-8", newline="\n")
