"""Bundle one standalone Colab notebook from the reviewed cold-trial cells."""

import argparse
import json
from build import COLD_TRIAL, DELIVERABLE, SOURCE, build as build_workstation
from build import cell, replace_once, set_source, source_of


OUTPUT = DELIVERABLE / "GeminiColab_Workstation_Adaptive_Context_Trial.ipynb"

INTRO = """
# Adaptive Colab context trial

Qualify one exact engine context per attempt. A full G4 can run 16,384 or 32,768 tokens. A full A100 80 GB can run 16,384. Both reserve 1,024 tokens for output and serve one request at a time. Use the pinned GPT-OSS 120B snapshot, dependency lock and serving flags inherited from the cold-trial notebooks.

1. Match the exact saved notebook and runtime, then measure the live GPU. Stage the runtime fingerprint and loopback bearer privately. The default review configuration does not launch or run a trial.
2. Set `TOTAL_CONTEXT` to the authorized limit and `ALLOWED_GPU_PROFILES` to the authorized profiles. Enable `STARTUP_MODE = "prepare"` and `RUN_TRIAL = True` only in the verified execution process. Enable package setup and public snapshot download only when authorized. Complete setup before cold sampling.
3. Both G4 windows use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and require at least 2 GiB (2,048 MiB) of sampled free device memory. Set `MIN_FREE_MIB` only to raise that floor on G4 or set an optional floor for A100. The G4 worker logs how much memory PyTorch is using and how much it has reserved in total, including the memory in use. The receipt also records device-wide free and used memory.
4. A G4 32,768 run requires the exact bytes of a qualifying G4 16,384 cold receipt and its independently verified SHA-256 via `GEMINICOLAB_G4_16K_RECEIPT_PATH` and `GEMINICOLAB_G4_16K_RECEIPT_SHA256`. The 16K receipt must match the allocator and serving profile, pass the functional checks, meet the floor and contain complete device and PyTorch measurements.
5. Read back the private receipt after each attempt. A functional pass, complete memory coverage and a passing floor are separate results. A cold start uses a new vLLM process on an idle GPU with the verified disk cache. The operator controls model shutdown and the runtime lifecycle.
"""


def build_context_notebook():
    notebook = json.loads(COLD_TRIAL.read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in notebook["cells"]}
    workstation = {entry["id"]: entry for entry in json.loads(build_workstation())["cells"]}

    def update(ident, before, after):
        entry = by_id[ident]
        set_source(entry, replace_once(source_of(entry), before, after))

    set_source(by_id["start"], INTRO)
    update("settings", "from collections import Counter", "import importlib\n"
           "from importlib import metadata as package_metadata\n"
           "from tempfile import TemporaryDirectory, mkdtemp\nfrom collections import Counter")
    update("settings", 'MIN_FREE_MIB = None  # Set only to an operator-approved sampled margin',
           'MIN_FREE_MIB = None  # G4 defaults to 2048 MiB. A100 accepts an optional margin.\n'
           'ALLOW_PACKAGE_INSTALL = False\nALLOW_CHECKPOINT_DOWNLOAD = False\n'
           'ALLOWED_GPU_PROFILES = ("G4", "A100")')
    update("settings", 'GPU_DRIVER_FLOOR = (575, 51, 3)\n', "")
    update("settings", 'TRIAL_PROFILE = "a100-80gb-16384-cold"', "TRIAL_PROFILE = None")

    hardware = (SOURCE / "hardware.py").read_text(encoding="utf-8")
    hardware = hardware.split("\n\n@dataclass(frozen=True)\nclass ServingPlan:", 1)[0]
    identity = source_of(by_id["runtime-and-hardware"])
    identity = identity[identity.index("class PolicyDenied"):identity.index("def verified_hardware_handoff")]
    set_source(by_id["runtime-and-hardware"], hardware + "\n\n" + identity)

    deps = source_of(workstation["dependency-functions"])
    deps = replace_once(deps, 'def verify_profile_kernels():', 'def verify_profile_kernels(capability):')
    deps = replace_once(deps, '".".join(map(str, RUN_GPU.capability))', 'capability')
    deps = replace_once(deps, '    verified_hardware_handoff()\n    fingerprint = verify_or_install_pins()'
                        '\n    verify_profile_kernels()', '    gpu = verified_hardware_handoff()\n'
                        '    fingerprint = verify_or_install_pins()\n    verify_profile_kernels(gpu["compute_capability"])')
    deps = replace_once(deps, 'gpu["free_mib"] * 100 < gpu["total_mib"] * RUN_PLAN.utilization_pct',
                        'gpu["free_mib"] < gpu["total_mib"] * GPU_MEMORY_UTILIZATION')
    set_source(by_id["dependency-functions"], deps)
    set_source(by_id["pins-explained"], """## Pinned dependencies and model

The trial uses the reviewed CUDA 12.9 stack and 22-file public checkpoint. Optional setup is checked and completed before sampling starts. The engine loads only from the verified local snapshot.""")

    update("server-functions", 'old.get("version") != 1 or old.get("trial_profile") != TRIAL_PROFILE',
           'old.get("version") != 1 or not isinstance(old.get("limits"), dict)')
    update("server-functions", 'old.get("limits") != {"context": TOTAL_CONTEXT, "output": MAX_OUTPUT_TOKENS,\n'
           '                                      "concurrency": MAX_CONCURRENT_REQUESTS}',
           'old["limits"].get("context") not in {8192, 16384, 32768}\n'
           '            or old["limits"] != {"context": old["limits"]["context"], "output": MAX_OUTPUT_TOKENS,\n'
           '                                 "concurrency": MAX_CONCURRENT_REQUESTS}')
    update("server-functions", "The earlier A100 trial owner", "The earlier workstation owner")
    update("server-functions", '        measured = verified_hardware_handoff()\n',
           '        measured = verified_hardware_handoff()\n'
           '        if measured["trial_profile"] != TRIAL_PROFILE:\n'
           '            raise WorkstationBlocked("The verified trial profile changed before launch")\n')
    update("server-functions", "*, before_launch, on_launch):",
           "*, before_launch, on_launch, allocator_directory=None):")
    update("server-functions", "            proc = subprocess.Popen(",
           '            if allocator_directory is not None:\n'
           '                env.update(PYTORCH_CUDA_ALLOC_CONF=G4_ALLOCATOR_CONFIG,\n'
           '                           PYTHONPATH=str(allocator_directory),\n'
           '                           GEMINICOLAB_ALLOCATOR_TRACE_DIR=str(allocator_directory))\n'
           '            proc = subprocess.Popen(')

    sampling = source_of(by_id["trial-memory"])
    set_source(by_id["trial-memory"], sampling[:sampling.index("\n\ndef summarize_memory")])
    update("native-broker", 'if STARTUP_MODE != "review":',
           'def load_native_broker():\n'
           '    global httpx, LoopbackTransport, count_served_prompt, ObservedAdd, run_terminal_trial')
    update("context-checks", 'INPUT_BUDGET = TOTAL_CONTEXT - MAX_OUTPUT_TOKENS\n', '')

    run_id = "run-context-trial"
    update(run_id, '    if MIN_FREE_MIB is not None and (type(MIN_FREE_MIB) is not int or MIN_FREE_MIB <= 0):\n'
           '        raise WorkstationBlocked("The sampled margin must be positive MiB or None")\n'
           '    hardware = verified_hardware_handoff()\n    loopback_bearer()',
           '    global TRIAL_PROFILE, INPUT_BUDGET\n'
           '    hardware = verified_hardware_handoff()\n'
           '    TRIAL_PROFILE = hardware["trial_profile"]\n'
           '    INPUT_BUDGET = TOTAL_CONTEXT - MAX_OUTPUT_TOKENS')
    update(run_id, 'f"trial-a100-16384-{uuid4().hex}.json"', 'f"trial-{TRIAL_PROFILE}-{uuid4().hex}.json"')
    run = source_of(by_id[run_id])
    start, end = run.index('        "schema": 1,'), run.index('        "sample_wait_seconds"')
    run = run[:start] + '        "schema": 2, "status": "IN_PROGRESS", "hardware": hardware,\n' + (
        '        "profile": trial_contract(hardware["profile"], TOTAL_CONTEXT),\n'
    ) + run[end:]
    set_source(by_id[run_id], run)
    update(run_id, '    monitor = TrialMemory(report)\n',
           '    monitor = TrialMemory(report)\n'
           '    is_g4 = hardware["profile"] == "G4"\n'
           '    margin = trial_memory_margin(hardware["profile"], MIN_FREE_MIB)\n'
           '    allocator_directory = None\n')
    update(run_id, '    try:\n        snapshot, pins = verify_dependencies_and_artifacts()',
           '    try:\n'
           '        if TOTAL_CONTEXT == 32768:\n'
           '            monitor.event("g4_16k_basis")\n'
           '            report["g4_16k_basis"] = read_g4_16k_basis()\n'
           '            margin = max(margin, report["g4_16k_basis"]["margin_mib"])\n'
           '        monitor.event("setup")\n'
           '        loopback_bearer()\n'
           '        if START_PENDING_FILE.exists() or START_PENDING_FILE.is_symlink():\n'
           '            raise WorkstationBlocked("A prior launch is unresolved")\n'
           '        if gpu_processes() or not loopback_port_is_free():\n'
           '            raise WorkstationBlocked("A cold trial needs an idle GPU and a free serving port")\n'
           '        if OWNERSHIP_FILE.is_symlink() or (OWNERSHIP_FILE.exists() and not OWNERSHIP_FILE.is_file()):\n'
           '            raise WorkstationBlocked("The server ownership path is not a regular private file")\n'
           '        if OWNERSHIP_FILE.exists():\n'
           '            expected = os.environ.get("GEMINICOLAB_STOPPED_OWNER_SHA256", "")\n'
           '            if sha256(OWNERSHIP_FILE.read_bytes()).hexdigest() != expected:\n'
           '                raise WorkstationBlocked("A prior owner requires a privately verified archival handoff")\n'
           '        snapshot, pins = verify_dependencies_and_artifacts()\n'
           '        load_native_broker()\n'
           '        if is_g4:\n'
           '            allocator_directory = prepare_g4_allocator_trace()')
    update(run_id, 'on_launch=monitor.launching)',
           'on_launch=monitor.launching, allocator_directory=allocator_directory)')
    update(run_id, '                monitor.event("size_above_8192")\n'
           '                _, above = fit_prompt(8_500, fact_messages, count_served_prompt)\n'
           '                check("above_8192", lambda result: plain_trial(above, FACTS, result, 8_500))',
           '                prior_limit, above_target, native_target = CONTEXT_FIXTURES[TOTAL_CONTEXT]\n'
           '                monitor.event("size_above_prior_limit")\n'
           '                _, above = fit_prompt(above_target, fact_messages, count_served_prompt)\n'
           '                check("above_prior_limit", lambda result: plain_trial(above, FACTS, result, above_target))')
    update(run_id, 'fit_prompt(10_000,', 'fit_prompt(native_target,')
    update(run_id, 'native_trial, tool_task(blocks), 8_192)', 'native_trial, tool_task(blocks), prior_limit)')
    update(run_id, 'elif monitor.log is None and monitor.stage == "prelaunch":', 'elif monitor.log is None:')
    update(run_id, '        report["memory"] = summarize_memory(report, MIN_FREE_MIB)',
           '        report["memory"] = summarize_memory(report, margin)\n'
           '        if is_g4:\n'
           '            trace = collect_g4_allocator_trace(allocator_directory, report.get("backend", {}))\n'
           '            report["torch_allocator_telemetry"] = trace\n'
           '            qualified = (report["status"] == "PASS" and trace["coverage"] == "COMPLETE"\n'
           '                         and report["memory"]["margin"] == "MEETS_SAMPLED_MARGIN")\n'
           '            report["qualification"] = "PASS" if qualified else "FAIL"')
    update(run_id, '"memory": report["memory"]["status"]',
           '"memory_coverage": report["memory"]["coverage"], "sampled_margin": report["memory"]["margin"],\n'
           '           **({"qualification": report["qualification"]} if is_g4 else {})')
    update(run_id, '    if report["status"] != "PASS":\n'
           '        raise WorkstationBlocked("The context trial stopped. Read the private receipt for the failing stage.")',
           '    if json_object(path.read_bytes()) != report:\n'
           '        raise WorkstationBlocked("The private trial receipt did not pass read-back")\n'
           '    if report["status"] != "PASS":\n'
           '        raise WorkstationBlocked("The context trial stopped. Read the private receipt for the failing stage.")')

    policy = (SOURCE / "context_trial_policy.py").read_text(encoding="utf-8")
    hardware_policy, evidence_policy = policy.split("\n\n# G4 16K evidence and sampled memory\n", 1)
    allocator = (SOURCE / "context_trial_allocator.py").read_text(encoding="utf-8")
    worker = (SOURCE / "context_trial_allocator_worker.py").read_text(encoding="utf-8")
    allocator += f"\n\nALLOCATOR_WORKER_SOURCE = {worker!r}\n"
    notebook["cells"] = [
        *notebook["cells"][:3], cell("code", "context-profile", hardware_policy),
        *notebook["cells"][3:-1], cell("code", "allocator-telemetry", allocator),
        cell("code", "context-evidence", evidence_policy),
        by_id[run_id],
    ]
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    body = json.dumps(build_context_notebook(), ensure_ascii=False, indent=1) + "\n"
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != body:
            raise SystemExit(f"Regenerate {OUTPUT.name}")
    else:
        OUTPUT.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
