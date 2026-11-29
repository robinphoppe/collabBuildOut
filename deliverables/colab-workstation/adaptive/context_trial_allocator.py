"""Prepare the private G4 worker probe and verify its receipt evidence."""


G4_ALLOCATOR_CONFIG = "expandable_segments:True"
G4_MIN_FREE_MIB = 2048


def trial_memory_margin(profile, requested):
    check_margin(requested)
    return max(G4_MIN_FREE_MIB, requested or 0) if profile == "G4" else requested


def prepare_g4_allocator_trace():
    directory = Path(mkdtemp(prefix=".g4-allocator-", dir=WORK_DIR))
    with (directory / "sitecustomize.py").open("x", encoding="utf-8") as stream:
        stream.write(ALLOCATOR_WORKER_SOURCE)
    return directory


def allocator_trace_is_complete(telemetry, backend):
    try:
        rows = telemetry["samples"]
        events = {row["event"] for row in rows}
        starts = [row for row in rows if row["event"] == "repack_begin"]
        ends = [row for row in rows if row["event"] == "repack_end"]
        worker_digests = telemetry["raw_stream_sha256"]
        if (telemetry["allocator_setting"] != G4_ALLOCATOR_CONFIG or telemetry["parse_errors"]
                or telemetry["matches_serving_worker"] is not True
                or len(worker_digests) != 1 or not re.fullmatch(r"[0-9a-f]{64}", worker_digests[0])
                or len(starts) != 1 or len(ends) != 1
                or starts[0]["expandable_segments"] is not True or starts[0]["allocator_backend"] != "native"
                or not {"model_load_begin", "model_load_end", "sampling_complete"} <= events
                or {"sampling_error", "sampling_timed_out", "model_load_error"} & events
                or len(backend["worker_pids"]) != 1
                or {row["pid"] for row in rows} != set(backend["worker_pids"])):
            return False
        repack_samples = [row for row in rows
                          if row["event"] == "sample" and row["phase"] == "weight_postprocessing"]
        return (
            len(repack_samples) == telemetry["repack_samples"]
            and any(starts[0]["monotonic_ns"] <= row["monotonic_ns"] <= ends[0]["monotonic_ns"]
                    for row in repack_samples)
            and all(
                type(row["allocated_bytes"]) is int and type(row["reserved_bytes"]) is int
                and 0 <= row["allocated_bytes"] <= row["reserved_bytes"]
                for row in rows
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def collect_g4_allocator_trace(directory, backend):
    records = {}
    errors = []
    if directory is not None:
        try:
            (directory / "stop-telemetry").touch(mode=0o600, exist_ok=False)
            deadline = monotonic() + 2
            while True:
                records = {p.name: p.read_bytes() for p in sorted(directory.glob("allocator-worker-*.jsonl"))}
                finished = all(
                    any(marker in raw for marker in (
                        b'"event":"sampling_complete"', b'"event":"sampling_error"', b'"event":"sampling_timed_out"',
                    ))
                    and raw.endswith(b"\n")
                    for raw in records.values()
                )
                if finished or monotonic() >= deadline:
                    break
                sleep(0.05)
        except OSError:
            errors.append("allocator_trace_unavailable")
    rows = []
    for raw in records.values():
        for line in raw.splitlines():
            try:
                row = json_object(line)
                if type(row.get("pid")) is not int:
                    raise ValueError("Invalid worker identity")
                rows.append(row)
            except (WorkstationBlocked, ValueError):
                errors.append("malformed_telemetry_row")
    workers = set(backend.get("worker_pids", []))
    telemetry = {
        "allocator_setting": G4_ALLOCATOR_CONFIG,
        "matches_serving_worker": bool(workers) and {row["pid"] for row in rows} == workers,
        "repack_samples": sum(row.get("event") == "sample" and row.get("phase") == "weight_postprocessing"
                              for row in rows),
        "raw_stream_sha256": [sha256(raw).hexdigest() for raw in records.values()],
        "parse_errors": errors,
        "samples": rows,
    }
    telemetry["coverage"] = "COMPLETE" if allocator_trace_is_complete(telemetry, backend) else "INCOMPLETE"
    return telemetry
