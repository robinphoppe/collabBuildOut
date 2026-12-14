import io
import json
import os
import sys
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from build import OUTPUT, build, source_of
from hardware import WorkstationBlocked, choose_serving_plan, eligible_gpu, parse_gpu_rows
from recovery import Artifact, AssignmentJournal, Attempt, DriveJournal, Stage, StageResult, digest


CHECKPOINT_BYTES = 65_276_839_171
G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 97000, 580.82.07, 12.0, [N/A]"
A100 = "NVIDIA A100-SXM4-80GB, 81920, 81000, 580.82.07, 8.0, Disabled"
H100 = "NVIDIA H100 80GB HBM3, 81559, 81000, 580.82.07, 9.0, Disabled"
L4 = "NVIDIA L4, 23034, 23000, 580.82.07, 8.9, [N/A]"
T4 = "Tesla T4, 15360, 15300, 580.82.07, 7.5, [N/A]"


class HardwareTests(unittest.TestCase):
    def plan(self, row, context=8192, **options):
        gpu = eligible_gpu(parse_gpu_rows(row))
        plan = choose_serving_plan(gpu, context, 1024, CHECKPOINT_BYTES, **options)
        plan.verify_free_memory(gpu)
        return plan

    def test_simulated_profiles_keep_the_request_contract(self):
        g4, a100, h100 = (self.plan(row) for row in (G4, A100, H100))
        self.assertEqual([plan.profile for plan in (g4, a100, h100)], ["G4", "A100", "H100"])
        self.assertEqual([plan.qualified for plan in (g4, a100, h100)], [True, False, False])
        self.assertEqual({(plan.context, plan.output_tokens) for plan in (g4, a100, h100)}, {(8192, 1024)})
        self.assertEqual([plan.prefill_tokens for plan in (g4, a100, h100)], [None, 2048, 4096])
        self.assertEqual(self.plan(G4, 32768).context, 32768)
        self.assertEqual(self.plan(A100, 16384).context, 16384)

    def test_rejects_lower_tiers_partitions_unknown_and_unreviewed_contexts(self):
        for row in (L4, T4, A100.replace("81920, 81000", "40960, 40000"),
                    H100.replace("Disabled", "Enabled"), H100.replace("H100", "Other")):
            with self.subTest(row=row), self.assertRaises(WorkstationBlocked):
                self.plan(row)
        with self.assertRaisesRegex(WorkstationBlocked, "No reviewed"):
            self.plan(A100, 32768)
        with self.assertRaisesRegex(WorkstationBlocked, "Expected one"):
            eligible_gpu(parse_gpu_rows(G4 + "\n" + A100))
        with self.assertRaisesRegex(WorkstationBlocked, "Measured 0"):
            eligible_gpu([])

    def test_rejects_insufficient_vram_and_incompatible_driver(self):
        with self.assertRaisesRegex(WorkstationBlocked, "Live free VRAM"):
            self.plan(A100.replace("81920, 81000", "81920, 70000"))
        with self.assertRaisesRegex(WorkstationBlocked, "driver"):
            self.plan(G4.replace("580.82.07", "530.0.0"))
        with self.assertRaisesRegex(WorkstationBlocked, "launch budget"):
            self.plan(G4, min_free_mib=8000)
        with self.assertRaisesRegex(WorkstationBlocked, "Estimated engine requirement"):
            gpu = eligible_gpu(parse_gpu_rows(H100))
            choose_serving_plan(gpu, 8192, 1024, 90 * 1024**3).verify_free_memory(gpu)

    def test_memory_only_retry_preserves_context_and_precision_budget(self):
        default, lower = self.plan(A100, 16384), self.plan(A100, 16384, memory_retry=True)
        self.assertEqual((lower.context, lower.output_tokens), (default.context, default.output_tokens))
        self.assertEqual(lower.weights_mib, default.weights_mib)
        self.assertEqual(lower.kv_estimate_mib, default.kv_estimate_mib)
        self.assertLess(lower.utilization_pct, default.utilization_pct)
        self.assertEqual(lower.engine_args[-2:], ["--max-num-batched-tokens", "1024"])


class SimulatedDrive:
    def __init__(self):
        self.counter = 0
        self.files = {}
        self.lose_response = False

    def reserve(self):
        self.counter += 1
        return f"file-{self.counter}"

    def read(self, identifier):
        return self.files.get(identifier)

    def create(self, identifier, raw):
        if identifier in self.files:
            raise WorkstationBlocked("Already exists")
        self.files[identifier] = raw
        if self.lose_response:
            self.lose_response = False
            raise WorkstationBlocked("Connection lost after create")


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.store = SimulatedDrive()
        self.root = self.store.reserve()
        self.calls = []
        self.stages = tuple(Stage(key, lambda intent, name=key: self.run_pure(name, intent))
                            for key in ("extract", "summarize"))

    def run_pure(self, name, intent):
        self.calls.append((name, intent))
        return StageResult(metric=42)

    def journal(self, profile="G4", workload="reviewed-work", stages=None):
        mib = 97_887 if profile == "G4" else 81_920
        return AssignmentJournal(self.store, self.root, workload, self.stages if stages is None else stages,
                                 Attempt(profile, mib, 90, 2048, None))

    def test_resumes_on_simulated_a100_and_skips_completed_work(self):
        original = self.journal()
        original.initialize()
        original.advance(max_stages=1)
        original.checkpoint()
        fresh = self.journal("A100")
        before = fresh.restore()
        self.assertEqual(before["completed"], ["extract"])
        self.assertEqual(before["last_gpu_attempt"]["profile"], "G4")
        after = fresh.advance()
        self.assertEqual(after["pending"], [])
        self.assertEqual(after["last_gpu_attempt"]["profile"], "A100")
        self.assertEqual([call[0] for call in self.calls], ["extract", "summarize"])

    def test_lost_response_is_resolved_by_readback(self):
        original = self.journal()
        self.store.lose_response = True
        original.initialize()
        self.store.lose_response = True
        original.advance(max_stages=1)
        self.assertEqual(original.status()["verified_generations"], 3)
        self.assertEqual(len(self.calls), 1)

    def test_competing_writer_cannot_claim_same_stage(self):
        original, competing = self.journal(), self.journal("A100")
        original.initialize()
        competing.restore()
        original.advance(max_stages=1)
        with self.assertRaisesRegex(WorkstationBlocked, "another runtime advanced"):
            competing.advance(max_stages=1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(competing.restore()["completed"], ["extract"])

    def test_reconciles_interrupted_write_without_replaying_it(self):
        artifacts = {}
        writes = []
        verified = []
        reference = Artifact("verified-output", "5", digest(b"result"))

        def interrupted_write(intent):
            writes.append(intent)
            artifacts[intent] = StageResult(artifacts=(reference,))
            raise TimeoutError("Drive response lost")

        def verify(result):
            self.assertEqual(result.artifacts, (reference,))
            verified.append(result)

        stages = [Stage("write", interrupted_write, verify, artifacts.get)]
        original = self.journal(stages=stages)
        original.initialize()
        with self.assertRaises(TimeoutError):
            original.advance()
        fresh = self.journal("A100", stages=stages)
        self.assertEqual(fresh.restore()["interrupted_stage"], "write")
        self.assertEqual(fresh.advance()["completed"], ["write"])
        self.assertEqual(len(writes), 1)
        self.journal(stages=stages).restore()
        self.assertEqual(len(verified), 2)

    def test_uncertain_write_and_corrupt_checkpoint_pause_progress(self):
        write = Mock(side_effect=TimeoutError)
        stages = [Stage("write", write, Mock(), lambda _: None)]
        original = self.journal(stages=stages)
        original.initialize()
        with self.assertRaises(TimeoutError):
            original.advance()
        fresh = self.journal(stages=stages)
        fresh.restore()
        with self.assertRaisesRegex(WorkstationBlocked, "uncertain write"):
            fresh.advance()
        self.assertEqual(write.call_count, 1)
        self.store.files[fresh.next_id] = b"incomplete upload"
        damaged = self.journal(stages=stages)
        status = damaged.restore()
        self.assertEqual(status["verified_generations"], 2)
        self.assertIsNotNone(status["recovery_warning"])
        with self.assertRaisesRegex(WorkstationBlocked, "corrupt"):
            damaged.advance()

    def test_contract_mismatch_blocks_resume(self):
        self.journal().initialize()
        with self.assertRaisesRegex(WorkstationBlocked, "workload differs"):
            self.journal(workload="changed-context").restore()


class DriveAdapterTests(unittest.TestCase):
    def test_exact_folder_and_404_handling(self):
        workspace = Mock()
        workspace.broker.folders = {"05_memory": "private-folder"}
        workspace.metadata.return_value = {"id": "private-folder", "trashed": False,
                                           "mimeType": "application/vnd.google-apps.folder"}
        journal = DriveJournal(workspace)
        with self.assertRaisesRegex(WorkstationBlocked, "Enable checkpoint writes"):
            journal.reserve()
        workspace.execute.side_effect = WorkstationBlocked("Google API returned HTTP 404. Verify the operation before retrying.")
        self.assertIsNone(journal.read("absent"))
        workspace.execute.side_effect = WorkstationBlocked("Google API returned HTTP 403. Verify the operation before retrying.")
        with self.assertRaisesRegex(WorkstationBlocked, "403"):
            journal.read("denied")

    def test_independent_readback_and_changed_revision(self):
        workspace = Mock()
        workspace.broker.folders = {"05_memory": "private-folder"}
        workspace.metadata.return_value = {"id": "private-folder", "trashed": False,
                                           "mimeType": "application/vnd.google-apps.folder"}
        metadata = {"id": "stage-file", "name": "adaptive-assignment-checkpoint.json", "parents": ["private-folder"],
                    "mimeType": "application/json", "trashed": False, "size": "2", "version": "1"}
        workspace.execute.side_effect = [metadata, b"{}", metadata]
        self.assertEqual(DriveJournal(workspace).read("stage-file"), b"{}")
        workspace.execute.side_effect = [metadata, b"{}", {**metadata, "version": "2"}]
        with self.assertRaisesRegex(WorkstationBlocked, "changed during read-back"):
            DriveJournal(workspace).read("stage-file")


class NotebookTests(unittest.TestCase):
    def review_notebook(self):
        generated = build()
        self.assertEqual(OUTPUT.read_text(encoding="utf-8"), generated)
        notebook = json.loads(generated)
        namespace = {"__name__": "adaptive_review_test"}
        with patch.dict(sys.modules, {"fcntl": types.ModuleType("fcntl")}), patch.dict(os.environ, clear=True):
            with redirect_stdout(io.StringIO()):
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell["outputs"], [])
                        exec(compile(source_of(cell), cell["id"], "exec"), namespace)
        return namespace

    def test_generated_notebook_runs_all_review_cells_without_live_side_effects(self):
        namespace = self.review_notebook()
        self.assertFalse(namespace["STARTUP_READY"])
        self.assertFalse(namespace["ASSIGNMENT_READY"])
        self.assertIsNone(namespace["RUN_GPU"])
        demo_inference = Mock(side_effect=[namespace["StageResult"](metric=42), namespace["StageResult"](metric=43)])
        namespace["run_demo_inference"] = demo_inference
        self.assertEqual([stage.run("test").metric for stage in namespace["demo_assignment_stages"]()], [42, 43])
        self.assertEqual(demo_inference.call_count, 2)

    def test_assignment_entry_point_resumes_on_simulated_a100(self):
        namespace = self.review_notebook()
        storage = SimulatedDrive()
        demo_inference = Mock(side_effect=[namespace["StageResult"](metric=42), namespace["StageResult"](metric=43)])
        namespace.update(STARTUP_MODE="prepare", ASSIGNMENT_READY=True, require_same_service=Mock(),
                         STARTUP_MEMORY=None, OWNER={"reattached": False}, PINS="simulated-pins",
                         DriveJournal=Mock(return_value=storage), run_demo_inference=demo_inference)
        workload = digest(b"workstation-assignment-demo-v1")
        root = namespace["reserve_assignment_root"](None, allow_checkpoint_write=True)

        def select(row):
            gpu = eligible_gpu(parse_gpu_rows(row))
            namespace.update(RUN_GPU=gpu, RUN_PLAN=choose_serving_plan(gpu, 8192, 1024, CHECKPOINT_BYTES))

        select(G4)
        original = namespace["open_adaptive_assignment"](None, root, workload, namespace["demo_assignment_stages"](),
                                                        create=True, allow_checkpoint_write=True)
        self.assertEqual(original.advance(max_stages=1)["completed"], ["add"])
        select(A100)
        resumed = namespace["open_adaptive_assignment"](None, root, workload, namespace["demo_assignment_stages"](),
                                                       allow_checkpoint_write=True)
        self.assertEqual(resumed.status()["completed"], ["add"])
        self.assertEqual(resumed.advance()["completed"], ["add", "subtract"])
        self.assertEqual(resumed.status()["last_gpu_attempt"]["profile"], "A100")
        self.assertEqual(demo_inference.call_count, 2)

    def test_notebook_preflight_stops_before_host_or_setup_checks_on_l4(self):
        cells = json.loads(build())["cells"]
        namespace = {"__name__": "adaptive_preflight_test"}
        probe = Mock(return_value=parse_gpu_rows(L4))
        host = Mock(side_effect=AssertionError("Preflight must stop before host checks"))
        with patch.dict(sys.modules, {"fcntl": types.ModuleType("fcntl")}), patch.dict(os.environ, clear=True):
            for cell in cells[1:4]:
                exec(source_of(cell), namespace)
            namespace.update(verify_pilot_handoff=Mock(), probe_gpus=probe, host_resources=host,
                             STARTUP_MODE="prepare")
            with redirect_stdout(io.StringIO()) as output:
                with self.assertRaisesRegex(namespace["WorkstationBlocked"], "A100 80 GB-class"):
                    exec(source_of(cells[4]), namespace)
        self.assertIn("NVIDIA L4", output.getvalue())
        self.assertIsNone(namespace["RUN_PLAN"])
        host.assert_not_called()


class DownloadFingerprintTests(unittest.TestCase):
    def test_every_pypi_pin_has_a_matching_fingerprint(self):
        from hash_lock import LOCK, NOT_FROM_PYPI, OUTPUT, pypi_pins

        hashed = {}
        for line in OUTPUT.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                requirement, *hashes = line.split(" ")
                self.assertTrue(hashes and all(item.startswith("--hash=sha256:") for item in hashes), line)
                name, version = requirement.split("==", 1)
                hashed[name] = version
        expected = dict(pypi_pins(LOCK.read_text(encoding="utf-8")))
        self.assertEqual(hashed, expected, "Rerun hash_lock.py after changing the lock")
        self.assertFalse(NOT_FROM_PYPI & set(hashed))

    def test_installer_checks_fingerprints(self):
        from build import LOCK_HASHES, UV_BOOTSTRAP

        notebook = json.loads(OUTPUT.read_text(encoding="utf-8"))
        sources = "\n".join(source_of(item) for item in notebook["cells"])
        self.assertIn(f"LOCKED_HASHES = {LOCK_HASHES.read_text(encoding='utf-8')!r}", sources)
        self.assertIn('"--require-hashes",\n             "-r", str(bootstrap)', sources)
        self.assertIn('"-r", str(lock), "-c", str(hashes)', sources)
        self.assertTrue(UV_BOOTSTRAP.startswith("uv==0.13.10 --hash=sha256:"))


if __name__ == "__main__":
    unittest.main()
