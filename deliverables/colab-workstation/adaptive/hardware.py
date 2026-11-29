import csv
import math
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


class WorkstationBlocked(RuntimeError):
    """An actionable failure that is safe to display in the notebook."""


GIB = 1024 ** 3
A100_FLOOR_MIB = 80_000
GPU_DRIVER_FLOOR = (575, 51, 3)


@dataclass(frozen=True)
class GPU:
    name: str
    capability: tuple[int, int]
    driver: tuple[int, ...]
    total_mib: int
    free_mib: int
    partitioned: bool

    @property
    def architecture(self):
        return {(7, 5): "Turing", (8, 0): "Ampere", (8, 6): "Ampere", (8, 9): "Ada Lovelace",
                (9, 0): "Hopper", (10, 0): "Blackwell", (12, 0): "Blackwell"}.get(self.capability, "unknown")

    @property
    def native_precision(self):
        return ["fp32", "fp16", "bf16"] if self.capability >= (8, 0) else ["fp32", "fp16"]


@dataclass(frozen=True)
class GPUProfile:
    accelerators: tuple[str, ...]
    capability: tuple[int, int]
    min_mib: int
    utilization_pct: int
    prefill_tokens: int | None
    contexts: tuple[int, ...]
    evidence: str


GPU_PROFILES = {
    "G4": GPUProfile(("RTX PRO 6000 Blackwell",), (12, 0), 95_000, 94, None,
                     (8192, 16384, 32768), "G4 8192 baseline; larger contexts require qualification"),
    "A100": GPUProfile(("A100",), (8, 0), A100_FLOOR_MIB, 90, 2048,
                       (8192, 16384), "A100 historical inference; adaptive backend settings are candidates"),
    "H100": GPUProfile(("H100",), (9, 0), A100_FLOOR_MIB, 90, 4096,
                       (8192,), "Candidate; requires live backend and workload validation"),
    "L4": GPUProfile(("L4",), (8, 9), A100_FLOOR_MIB, 0, None, (), "Below the workstation GPU floor"),
    "T4": GPUProfile(("T4",), (7, 5), A100_FLOOR_MIB, 0, None, (), "Below the workstation GPU floor"),
    "unknown": GPUProfile((), (0, 0), A100_FLOOR_MIB, 0, None, (), "No reviewed serving profile"),
}


def parse_gpu_rows(output):
    devices = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        name, total, free, driver, capability, mig = (value.strip() for value in row)
        cc = tuple(map(int, capability.split(".")))
        version = tuple(map(int, driver.split(".")))
        if (not name or len(cc) != 2 or len(version) < 2 or
                not 0 <= int(free) <= int(total) or int(total) == 0):
            raise ValueError("Invalid GPU observation")
        devices.append(GPU(name, cc, version, int(total), int(free),
                           mig not in {"Disabled", "[N/A]", "[Not Supported]", "N/A"}))
    return devices


def probe_gpus():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap,mig.mode.current",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15,
        )
        if "No devices were found" in result.stdout:
            return []
        result.check_returncode()
        return parse_gpu_rows(result.stdout)
    except FileNotFoundError:
        return []
    except (OSError, subprocess.SubprocessError, ValueError):
        raise WorkstationBlocked("The runtime GPU probe failed. Verify the assigned device before setup.") from None


def profile_name(gpu):
    for name, profile in GPU_PROFILES.items():
        if any(re.search(rf"\b{re.escape(model)}\b", gpu.name, re.IGNORECASE)
               for model in profile.accelerators):
            return name
    return "unknown"


def eligible_gpu(devices):
    if len(devices) != 1:
        raise WorkstationBlocked(f"Expected one full assigned GPU. Measured {len(devices)}.")
    gpu = devices[0]
    if gpu.partitioned or gpu.total_mib < A100_FLOOR_MIB:
        raise WorkstationBlocked(f"{gpu.name} has {gpu.total_mib:,} MiB. A full A100 80 GB-class GPU is required.")
    return gpu


def host_resources(cache_path):
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    ram = {row.split(":")[0]: int(row.split()[1]) // 1024 for row in meminfo
           if row.startswith(("MemTotal:", "MemAvailable:"))}
    disk_path = next(path for path in (cache_path, *cache_path.parents) if path.exists())
    disk = shutil.disk_usage(disk_path)
    return {"ram_total_mib": ram["MemTotal"], "ram_available_mib": ram["MemAvailable"],
            "disk_total_mib": disk.total // (1024 ** 2), "disk_free_mib": disk.free // (1024 ** 2)}


@dataclass(frozen=True)
class ServingPlan:
    profile: str
    evidence: str
    qualified: bool
    context: int
    output_tokens: int
    utilization_pct: int
    prefill_tokens: int | None
    weights_mib: int
    kv_estimate_mib: int
    workspace_estimate_mib: int
    min_free_mib: int

    @property
    def engine_args(self):
        args = ["--gpu-memory-utilization", f"{self.utilization_pct / 100:.2f}"]
        if self.prefill_tokens is not None:
            args += ["--enable-chunked-prefill", "--max-num-batched-tokens", str(self.prefill_tokens)]
        return args

    def verify_free_memory(self, gpu):
        engine_budget = gpu.total_mib * self.utilization_pct // 100
        estimate = self.weights_mib + self.kv_estimate_mib + self.workspace_estimate_mib
        if estimate > engine_budget:
            raise WorkstationBlocked(f"Estimated engine requirement {estimate:,} MiB exceeds budget {engine_budget:,} MiB.")
        required = engine_budget + self.min_free_mib
        if required > gpu.free_mib:
            raise WorkstationBlocked(f"Live free VRAM {gpu.free_mib:,} MiB is below the {required:,} MiB launch budget.")


def choose_serving_plan(gpu, context, output_tokens, checkpoint_bytes, *, min_free_mib=0, memory_retry=False):
    eligible_gpu([gpu])
    if type(context) is not int or type(checkpoint_bytes) is not int or checkpoint_bytes <= 0 or type(memory_retry) is not bool:
        raise WorkstationBlocked("Invalid serving context, checkpoint size or retry selection.")
    name = profile_name(gpu)
    profile = GPU_PROFILES[name]
    if (gpu.capability != profile.capability or gpu.total_mib < profile.min_mib
            or context not in profile.contexts):
        raise WorkstationBlocked(f"No reviewed {name} profile for this hardware and {context:,}-token contract.")
    if gpu.driver < GPU_DRIVER_FLOOR or "bf16" not in gpu.native_precision:
        raise WorkstationBlocked("The pinned CUDA build requires driver 575.51.3 or newer and native BF16.")
    if type(output_tokens) is not int or not 0 < output_tokens < context:
        raise WorkstationBlocked("The completion reserve must be a positive integer below total context.")
    if type(min_free_mib) is not int or min_free_mib < 0:
        raise WorkstationBlocked("The startup margin must be a nonnegative number of MiB.")
    # Estimate a BF16 KV cache as if all 36 GPT-OSS layers retain every token.
    # Serving measurements decide fit. Engine workspace and allocation peaks can vary.
    kv_bytes = context * 36 * 8 * 64 * 2 * 2
    return ServingPlan(name, profile.evidence, name == "G4" and context == 8192 and not memory_retry,
                       context, output_tokens, profile.utilization_pct - (2 if memory_retry else 0),
                       1024 if memory_retry else profile.prefill_tokens,
                       math.ceil(checkpoint_bytes / 1024 ** 2), math.ceil(kv_bytes / 1024 ** 2),
                       4096, min_free_mib)
