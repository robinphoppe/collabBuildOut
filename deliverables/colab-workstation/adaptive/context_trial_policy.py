"""Context selection and evidence checks embedded in the standalone trial notebook."""


CONTEXT_FIXTURES = {
    # Context limit: (previous limit, fact prompt length, native task sizing target)
    16384: (8192, 8500, 10000),
    32768: (16384, 17000, 28672),
}
CONTEXT_GPU_RANGES = {"A100": (80000, 83000), "G4": (95000, 100000)}


def context_gpu_profile(devices, context, allowed_profiles):
    gpu = eligible_gpu(devices)
    if type(context) is not int or context not in CONTEXT_FIXTURES:
        raise WorkstationBlocked("Select the exact authorized 16,384 or 32,768 context")
    profile = profile_name(gpu)
    if profile not in CONTEXT_GPU_RANGES or profile not in allowed_profiles:
        raise WorkstationBlocked(f"{gpu.name} ({gpu.total_mib:,} MiB) has no authorized context-trial profile")
    low, high = CONTEXT_GPU_RANGES[profile]
    if (not low <= gpu.total_mib <= high or gpu.capability != GPU_PROFILES[profile].capability
            or gpu.driver < GPU_DRIVER_FLOOR or "bf16" not in gpu.native_precision):
        raise WorkstationBlocked(f"{gpu.name} does not match the reviewed hardware, driver and BF16 profile")
    if context == 32768 and profile != "G4":
        raise WorkstationBlocked("The reviewed 32,768-token cold trial requires a full G4")
    return gpu, profile


def check_margin(value):
    if value is not None and (type(value) is not int or value <= 0):
        raise WorkstationBlocked("The sampled margin must be positive MiB or None")


def trial_profile_id(profile, context):
    return f"{profile.lower()}-{context}-cold"


def verified_hardware_handoff():
    verify_pilot_handoff()
    gpu, profile = context_gpu_profile(probe_gpus(), TOTAL_CONTEXT, ALLOWED_GPU_PROFILES)
    if sys.version_info[:2] != (3, 13):
        raise WorkstationBlocked("The reviewed dependency lock requires Python 3.13")
    if (GPU_MEMORY_UTILIZATION, MAX_OUTPUT_TOKENS, MAX_CONCURRENT_REQUESTS) != (0.94, 1024, 1):
        raise WorkstationBlocked("The trial requires 0.94 utilization, a 1,024-token reserve and one request")
    check_margin(MIN_FREE_MIB)
    return {"gpu": gpu.name, "profile": profile, "total_mib": gpu.total_mib, "free_mib": gpu.free_mib,
            "driver": ".".join(map(str, gpu.driver)), "compute_capability": ".".join(map(str, gpu.capability)),
            "mode": STARTUP_MODE, "trial_profile": trial_profile_id(profile, TOTAL_CONTEXT)}


# G4 16K evidence and sampled memory
G4_HISTORICAL_MIN_MIB = 2
MAX_SAMPLE_GAP_SECONDS = 1
REQUIRED_PHASES = {
    "prelaunch", "startup_engine", "startup_loading", "startup_profiling", "startup_cache_warmup",
    "service_verification", "near_boundary", "long_native_tool", "postcheck",
}
REQUIRED_MARKERS = {"model_load_complete", "cache_budget_reported", "cache_and_warmup_complete"}
REQUIRED_CHECKS = {
    "plain_smoke", "native_smoke", "above_prior_limit", "near_boundary", "long_native_tool",
    "guard_rejections", "postcheck",
}


def trial_contract(profile, context):
    contract = {
        "id": trial_profile_id(profile, context), "gpu_profile": profile, "model": MODEL_ID,
        "revision": REVISION, "vllm": VLLM_WHEEL_VERSION,
        "package_lock_sha256": sha256_text(LOCKED_REQUIREMENTS), "context": context,
        "output_reserve": MAX_OUTPUT_TOKENS, "max_input": context - MAX_OUTPUT_TOKENS,
        "max_concurrent_requests": MAX_CONCURRENT_REQUESTS,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION, "backend": "CUDA/BF16/TRITON_ATTN/Marlin",
        "parser": "openai", "prefix_caching": False, "enforce_eager": True,
    }
    if profile == "G4":
        contract["pytorch_cuda_alloc_conf"] = G4_ALLOCATOR_CONFIG
    return contract


def summarize_memory(report, margin_mib):
    check_margin(margin_mib)
    phases = {}
    samples = report["memory_samples"]
    for sample in samples:
        if (sample["total_mib"] != report["hardware"]["total_mib"] or type(sample["free_mib"]) is not int
                or not 0 <= sample["free_mib"] <= sample["total_mib"]):
            raise ValueError("The memory sample differs from the verified device")
        phase = phases.setdefault(sample["stage"], {"samples": 0, "minimum": sample})
        phase["samples"] += 1
        if sample["free_mib"] < phase["minimum"]["free_mib"]:
            phase["minimum"] = sample
    lowest = min(samples, key=lambda sample: sample["free_mib"], default=None)
    missing = sorted(REQUIRED_PHASES - phases.keys())
    markers = {event.get("marker") for event in report["stage_events"]}
    missing_markers = sorted(REQUIRED_MARKERS - markers)
    gaps = [b["elapsed_seconds"] - a["elapsed_seconds"] for a, b in zip(samples, samples[1:])]
    maximum_gap = max(gaps, default=None)
    complete = (not missing and not missing_markers and not report["sampling_errors"] and gaps
                and min(gaps) >= 0 and maximum_gap <= MAX_SAMPLE_GAP_SECONDS)

    if margin_mib is None or lowest is None:
        margin = "NOT_ASSESSED"
    elif lowest["free_mib"] < margin_mib:
        margin = "BELOW_MARGIN"
    elif complete:
        margin = "MEETS_SAMPLED_MARGIN"
    else:
        margin = "NOT_ASSESSED"
    return {"coverage": "COMPLETE" if complete else "INCOMPLETE", "margin": margin,
            "margin_mib": margin_mib, "lowest": lowest, "missing_phases": missing,
            "missing_markers": missing_markers, "sample_count": len(samples),
            "maximum_gap_seconds": maximum_gap, "by_stage": phases}


def validate_g4_16k_basis(report, requested_margin):
    margin = trial_memory_margin("G4", requested_margin)
    try:
        hardware = report["hardware"]
        if (report["schema"] != 2 or report["status"] != "PASS" or report["startup_error_signals"]
                or report["profile"] != trial_contract("G4", 16384)
                or hardware["mode"] != "prepare" or hardware["profile"] != "G4"
                or "RTX PRO 6000 Blackwell" not in hardware["gpu"]
                or not 95000 <= hardware["total_mib"] <= 100000 or hardware["compute_capability"] != "12.0"
                or not re.fullmatch(r"[0-9a-f]{64}", report["package_fingerprint"])):
            raise WorkstationBlocked("The prior receipt does not prove a matching G4 16,384 cold trial")
        checks = report["checks"]
        boundary = checks["near_boundary"]
        backend = report["backend"]
        if (any(checks[name]["status"] != "PASS" for name in REQUIRED_CHECKS)
                or boundary["guard_prompt_tokens"] != 15360 or boundary["served_prompt_tokens"] != 15360
                or boundary["output_reserve"] != 1024 or backend["total_context"] != 16384
                or backend["measured_kv_cache_tokens"] < 16384
                or backend["dtype"] != "bfloat16" or backend["attention_backend"] != "TRITON_ATTN"
                or backend["moe_backend"] != "marlin"
                or checks["postcheck"]["same_service_and_workers"] is not True):
            raise WorkstationBlocked("The G4 16,384 receipt is missing the required context or ownership evidence")
        prior_margin = report["memory"]["margin_mib"]
        memory = summarize_memory(report, prior_margin)
        if memory != report["memory"] or memory["coverage"] != "COMPLETE":
            raise WorkstationBlocked("The prior G4 startup or inference memory coverage is incomplete")
    except (KeyError, TypeError, ValueError):
        raise WorkstationBlocked("The prior G4 16,384 receipt is malformed or incomplete") from None

    minimum = memory["lowest"]["free_mib"]
    if minimum <= G4_HISTORICAL_MIN_MIB:
        raise WorkstationBlocked("The prior G4 16,384 trial reproduced the historical near-exhaustion")
    if prior_margin is None or prior_margin < G4_MIN_FREE_MIB or memory["margin"] != "MEETS_SAMPLED_MARGIN":
        raise WorkstationBlocked("The prior G4 16,384 trial did not pass the 2 GiB sampled memory floor")
    margin = max(prior_margin, margin)
    if minimum < margin:
        raise WorkstationBlocked("The prior G4 16,384 trial fell below the requested sampled memory floor")
    trace = report.get("torch_allocator_telemetry", {})
    if (not isinstance(trace, dict) or trace.get("coverage") != "COMPLETE"
            or not allocator_trace_is_complete(trace, backend)):
        raise WorkstationBlocked("The prior G4 16,384 trial lacks verified PyTorch allocator measurements")
    return {"sampled_minimum_mib": minimum, "margin_mib": margin,
            "decision_basis": "sampled_margin"}


def read_g4_16k_basis():
    receipt_path = os.environ.get("GEMINICOLAB_G4_16K_RECEIPT_PATH")
    expected = os.environ.get("GEMINICOLAB_G4_16K_RECEIPT_SHA256", "")
    if not receipt_path or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise WorkstationBlocked("Supply the verified private G4 16,384 cold-trial receipt and its SHA-256")
    try:
        raw = Path(receipt_path).read_bytes()
    except OSError:
        raise WorkstationBlocked("The staged private G4 16,384 receipt is unavailable") from None
    if sha256(raw).hexdigest() != expected:
        raise WorkstationBlocked("The staged G4 16,384 receipt differs from the verified private bytes")
    basis = validate_g4_16k_basis(json_object(raw), MIN_FREE_MIB)
    return {**basis, "receipt_sha256": expected}
