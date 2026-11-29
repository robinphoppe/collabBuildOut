"""Local regression checks for the generated Colab context trial."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from build_context_trial import OUTPUT


class ContextTrialTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(OUTPUT.read_text(encoding="utf-8"))
        self.cells = {cell["id"]: cell for cell in self.notebook["cells"]}
        self.runtime = {}
        fcntl = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=Mock())
        with patch.dict(sys.modules, {"fcntl": fcntl}):
            for cell in self.notebook["cells"]:
                if cell["cell_type"] == "code":
                    self.assertIsNone(cell["execution_count"])
                    self.assertEqual(cell["outputs"], [])
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), self.runtime)
        self.assertFalse(self.runtime["RUN_TRIAL"])

    def test_hardware_selects_only_reviewed_windows(self):
        gpu = self.runtime["GPU"]
        g4 = gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0), (580, 82, 7), 97887, 97000, False)
        a100 = gpu("NVIDIA A100-SXM4-80GB", (8, 0), (580, 82, 7), 81920, 81000, False)
        l4 = gpu("NVIDIA L4", (8, 9), (580, 82, 7), 23034, 22000, False)
        choose = self.runtime["context_gpu_profile"]
        blocked = self.runtime["WorkstationBlocked"]
        self.assertEqual(choose([g4], 16384, ("G4",))[1], "G4")
        self.assertEqual(choose([g4], 32768, ("G4",))[1], "G4")
        self.assertEqual(choose([a100], 16384, ("A100",))[1], "A100")
        with self.assertRaisesRegex(blocked, "requires a full G4"):
            choose([a100], 32768, ("A100",))
        with self.assertRaisesRegex(blocked, "required"):
            choose([l4], 16384, ("G4", "A100"))
        with self.assertRaisesRegex(blocked, "no authorized"):
            choose([g4], 16384, ("A100",))

    def simulate_trial(self, context, directory, *, profile="G4", minimum=3500, margin=None, active=False):
        runtime = self.runtime
        device = "NVIDIA RTX PRO 6000 Blackwell Server Edition" if profile == "G4" else "NVIDIA A100-SXM4-80GB"
        runtime.update(TOTAL_CONTEXT=context, WORK_DIR=directory, STARTUP_MODE="prepare", RUN_TRIAL=False,
                       START_PENDING_FILE=directory / "pending.json", MIN_FREE_MIB=margin,
                       OWNERSHIP_FILE=directory / "owner.json")
        runtime["verified_hardware_handoff"] = lambda: {
            "mode": "prepare", "profile": profile, "gpu": device,
            "total_mib": 97887 if profile == "G4" else 81920,
            "compute_capability": "12.0" if profile == "G4" else "8.0",
            "trial_profile": runtime["trial_profile_id"](profile, context),
        }
        owner = {"run_id": "owner", "process": {}, "stopped_owner_archived": False}
        current = None

        class SimulatedMemory(runtime["TrialMemory"]):
            def _sample(self):
                total_mib = self.report["hardware"]["total_mib"]
                self.samples.append({
                    "stage": self.stage, "total_mib": total_mib,
                    "free_mib": minimum if self.stage == "startup_loading" else 5000,
                    "elapsed_seconds": len(self.samples) / 4,
                })
                return True

            def watch(self):
                pass

        def launch(snapshot, pins, *, before_launch, on_launch, allocator_directory):
            nonlocal current
            if profile == "G4":
                self.assertEqual((allocator_directory / "sitecustomize.py").read_text(encoding="utf-8"),
                                 runtime["ALLOCATOR_WORKER_SOURCE"])
                rows = []
                for index, event in enumerate(("model_load_begin", "repack_begin", "sample", "repack_end",
                                               "model_load_end", "sampling_complete")):
                    row = {"pid": 1, "event": event, "monotonic_ns": index, "phase": "weight_postprocessing",
                           "allocated_bytes": 100, "reserved_bytes": 200}
                    if event == "repack_begin":
                        row.update(expandable_segments=True, allocator_backend="native")
                    rows.append(json.dumps(row, separators=(",", ":")))
                (allocator_directory / "allocator-worker-1.jsonl").write_text(
                    "\n".join(rows) + "\n", encoding="utf-8")
            else:
                self.assertIsNone(allocator_directory)
            before_launch()
            on_launch(directory / "owned.log")
            (directory / "owned.log").touch()
            monitor = on_launch.__self__
            for stage in ("startup_engine", "startup_loading", "startup_profiling", "startup_cache_warmup"):
                monitor.event(stage)
                monitor.sample()
            monitor.events.extend({"marker": marker} for marker in sorted(runtime["REQUIRED_MARKERS"]))
            current = owner
            return owner

        def plain(messages, expected, result, expected_count=None):
            measured = count(messages, [])
            if expected_count is not None:
                self.assertEqual(measured, expected_count)
            result.update(guard_prompt_tokens=measured, served_prompt_tokens=measured, output_reserve=1024)

        def count(messages, tools):
            return 50 + messages[0]["content"].count(" neutral")

        def read_owner():
            if current is None and runtime["OWNERSHIP_FILE"].exists():
                self.fail("The stopped owner was read as a live process before guarded archival")
            return current

        runtime.update(TrialMemory=SimulatedMemory, start_cold_trial_server=Mock(side_effect=launch),
                       verify_dependencies_and_artifacts=Mock(return_value=(directory, "a" * 64)),
                       load_native_broker=Mock(), loopback_bearer=Mock(), verify_pilot_handoff=Mock(),
                       effective_backend_evidence=lambda *_: {
                           "worker_pids": [1], "total_context": context, "measured_kv_cache_tokens": 100000,
                           "cuda_device": "cuda", "dtype": "bfloat16",
                           "attention_backend": "TRITON_ATTN", "moe_backend": "marlin",
                       },
                       server_command=Mock(), read_owner=read_owner, verify_owned_server=lambda *_: [1],
                       gpu_processes=lambda: {1} if active else set(), loopback_port_is_free=lambda: not active,
                       plain_trial=plain, native_trial=Mock(), count_served_prompt=count,
                       rejection_trial=Mock())
        with contextlib.redirect_stdout(io.StringIO()):
            return runtime["run_context_trial"]()

    def test_qualifying_readback_allows_the_32k_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            result16 = self.simulate_trial(16384, directory)
            self.assertEqual(result16["checks"]["near_boundary"]["served_prompt_tokens"], 15360)
            self.assertEqual(result16["memory"]["margin"], "MEETS_SAMPLED_MARGIN")
            self.assertEqual(result16["memory"]["margin_mib"], 2048)
            self.assertEqual(result16["torch_allocator_telemetry"]["coverage"], "COMPLETE")
            self.assertEqual(result16["qualification"], "PASS")
            receipt = next(directory.glob("trial-g4-16384-*.json"))
            digest = sha256(receipt.read_bytes()).hexdigest()
            with patch.dict("os.environ", {"GEMINICOLAB_G4_16K_RECEIPT_PATH": str(receipt),
                                            "GEMINICOLAB_G4_16K_RECEIPT_SHA256": digest}):
                result32 = self.simulate_trial(32768, directory, margin=3000)
            self.assertEqual(result32["status"], "PASS")
            self.assertEqual(result32["checks"]["near_boundary"]["served_prompt_tokens"], 31744)
            self.assertEqual(result32["g4_16k_basis"]["receipt_sha256"], digest)
            self.assertEqual(result32["memory"]["margin_mib"], 3000)
            self.assertEqual(result32["qualification"], "PASS")
            self.assertEqual(self.runtime["start_cold_trial_server"].call_count, 1)

    def test_32k_mismatched_receipt_blocks_before_setup_and_persists_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            receipt = directory / "prior.json"
            receipt.write_text("{}", encoding="utf-8")
            with patch.dict("os.environ", {"GEMINICOLAB_G4_16K_RECEIPT_PATH": str(receipt),
                                            "GEMINICOLAB_G4_16K_RECEIPT_SHA256": "0" * 64}):
                with self.assertRaisesRegex(self.runtime["WorkstationBlocked"], "private receipt"):
                    self.simulate_trial(32768, directory)
            self.runtime["start_cold_trial_server"].assert_not_called()
            self.runtime["verify_dependencies_and_artifacts"].assert_not_called()
            report = json.loads(next(directory.glob("trial-g4-32768-*.json")).read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "BLOCKED")
            self.assertEqual(report["error"]["stage"], "g4_16k_basis")

    def test_basis_rejects_near_exhaustion_and_a100(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            g4 = self.simulate_trial(16384, directory, minimum=2)
            a100 = self.simulate_trial(16384, directory, profile="A100", minimum=19)
            validate = self.runtime["validate_g4_16k_basis"]
            blocked = self.runtime["WorkstationBlocked"]
            self.assertEqual(a100["status"], "PASS")
            with self.assertRaisesRegex(blocked, "near-exhaustion"):
                validate(g4, None)
            with self.assertRaisesRegex(blocked, "matching G4"):
                validate(a100, None)

    def test_g4_floor_cannot_be_lowered_by_a_trial_setting(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.simulate_trial(16384, Path(temp), minimum=2047, margin=1024)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["memory"]["margin_mib"], 2048)
        self.assertEqual(result["qualification"], "FAIL")
        with self.assertRaisesRegex(self.runtime["WorkstationBlocked"], "2 GiB"):
            self.runtime["validate_g4_16k_basis"](result, 1024)

    def test_gate_requires_allocator_profile_and_worker_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.simulate_trial(16384, Path(temp))
        blocked = self.runtime["WorkstationBlocked"]
        validate = self.runtime["validate_g4_16k_basis"]
        legacy = copy.deepcopy(result)
        del legacy["profile"]["pytorch_cuda_alloc_conf"]
        with self.assertRaisesRegex(blocked, "matching G4"):
            validate(legacy, None)
        unverified = copy.deepcopy(result)
        unverified["torch_allocator_telemetry"]["samples"][1]["expandable_segments"] = False
        with self.assertRaisesRegex(blocked, "allocator measurements"):
            validate(unverified, None)
        with self.assertRaisesRegex(blocked, "requested sampled memory floor"):
            validate(result, 4000)

    def test_existing_service_blocks_before_kernel_or_setup_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaisesRegex(self.runtime["WorkstationBlocked"], "private receipt"):
                self.simulate_trial(16384, directory, active=True)
            self.runtime["verify_dependencies_and_artifacts"].assert_not_called()
            report = json.loads(next(directory.glob("trial-g4-16384-*.json")).read_text(encoding="utf-8"))
            self.assertIn("idle GPU", report["error"]["reason"])

    def test_matched_stopped_owner_reaches_the_guarded_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            prior = directory / "owner.json"
            prior.write_bytes(b'{"prior_owner":"stopped"}')
            digest = sha256(prior.read_bytes()).hexdigest()
            with patch.dict("os.environ", {"GEMINICOLAB_STOPPED_OWNER_SHA256": digest}):
                result = self.simulate_trial(16384, directory)
            self.assertEqual(result["status"], "PASS")
            self.runtime["start_cold_trial_server"].assert_called_once()


if __name__ == "__main__":
    unittest.main()
