import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from time import monotonic
from typing import Callable
from uuid import uuid4

from hardware import WorkstationBlocked


CHECKPOINT_NAME = "adaptive-assignment-checkpoint.json"
EVENT_LIMIT = 64 * 1024


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def matches(pattern, value):
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def file_id(value):
    return matches(r"[A-Za-z0-9_-]{1,200}", value)


@dataclass(frozen=True)
class Artifact:
    file_id: str
    revision: str
    sha256: str

    def __post_init__(self):
        if (not file_id(self.file_id) or not matches(r"[0-9]{1,40}", self.revision)
                or not matches(r"[0-9a-f]{64}", self.sha256)):
            raise ValueError("Invalid artifact ID, Drive revision or content digest")


@dataclass(frozen=True)
class StageResult:
    artifacts: tuple[Artifact, ...] = ()
    metric: int | None = None

    def __post_init__(self):
        if (type(self.artifacts) is not tuple or any(type(item) is not Artifact for item in self.artifacts)
                or (self.metric is not None and (type(self.metric) is not int or abs(self.metric) > 2**53))):
            raise ValueError("Expected artifact references and an optional integer metric")

    @classmethod
    def from_json(cls, data):
        if type(data) is not dict or data.keys() != {"artifacts", "metric"} or type(data["artifacts"]) is not list:
            raise ValueError("Invalid checkpoint stage result")
        return cls(tuple(Artifact(**artifact) for artifact in data["artifacts"]), data["metric"])


@dataclass(frozen=True)
class Stage:
    key: str
    run: Callable[[str], StageResult]
    verify: Callable[[StageResult], None] | None = None
    reconcile: Callable[[str], StageResult | None] | None = None

    def __post_init__(self):
        if not matches(r"[a-z][a-z0-9_-]{0,63}", self.key) or not callable(self.run):
            raise ValueError("Expected a stable stage key and a callable")
        if self.verify is not None and not callable(self.verify):
            raise ValueError("Stage verification must be callable")
        if self.reconcile is not None and (not callable(self.reconcile) or self.verify is None):
            raise ValueError("Stages that write require read-only reconciliation and verification")

    def check_result(self, result):
        if type(result) is not StageResult:
            raise WorkstationBlocked("The stage must return a structured, redacted checkpoint result.")
        if self.verify is None and result.artifacts:
            raise WorkstationBlocked("Durable artifact references require an independent read-back verifier.")
        if self.verify is not None:
            self.verify(result)


@dataclass(frozen=True)
class Attempt:
    profile: str
    gpu_mib: int
    utilization_pct: int
    prefill_tokens: int | None
    startup_min_mib: int | None

    def __post_init__(self):
        if (self.profile not in {"G4", "A100", "H100"} or type(self.gpu_mib) is not int or self.gpu_mib < 80_000
                or type(self.utilization_pct) is not int or not 1 <= self.utilization_pct <= 100
                or (self.prefill_tokens is not None and (type(self.prefill_tokens) is not int or self.prefill_tokens <= 0))
                or (self.startup_min_mib is not None and
                    (type(self.startup_min_mib) is not int or not 0 <= self.startup_min_mib <= self.gpu_mib))):
            raise ValueError("Invalid GPU attempt evidence")


class DriveJournal:
    """An explicitly authorized, notebook-owned writer to the broker's exact memory folder."""

    def __init__(self, workspace, *, allow_write=False):
        self.workspace = workspace
        self.allow_write = allow_write is True
        self.folder = workspace.broker.folders.get("05_memory")
        if not file_id(self.folder):
            raise WorkstationBlocked("The approved 05_memory checkpoint folder is required.")
        metadata = workspace.metadata(self.folder)
        if (metadata.get("id") != self.folder or metadata.get("mimeType") != "application/vnd.google-apps.folder"
                or metadata.get("trashed") is not False):
            raise WorkstationBlocked("The approved checkpoint folder is unavailable.")

    def _require_write(self):
        if not self.allow_write:
            raise WorkstationBlocked("Enable checkpoint writes only for the approved 05_memory folder.")
        self.workspace.broker.require_create(self.folder)

    def reserve(self):
        self._require_write()
        files = self.workspace.drive.files()
        ids = self.workspace.execute(files.generateIds(count=1, space="drive", type="files")).get("ids", [])
        if len(ids) != 1 or not file_id(ids[0]):
            raise WorkstationBlocked("Drive did not reserve a checkpoint ID.")
        return ids[0]

    def read(self, identifier):
        if not file_id(identifier):
            raise WorkstationBlocked("Invalid checkpoint locator.")
        files = self.workspace.drive.files()
        try:
            metadata = self.workspace.execute(files.get(fileId=identifier, fields="id,name,parents,mimeType,trashed,size,version"))
        except WorkstationBlocked as error:
            if str(error).startswith("Google API returned HTTP 404."):
                return None
            raise
        if (metadata.get("id") != identifier or metadata.get("parents") != [self.folder]
                or metadata.get("name") != CHECKPOINT_NAME or metadata.get("mimeType") != "application/json"
                or metadata.get("trashed") is not False or not metadata.get("version")):
            raise WorkstationBlocked("Checkpoint metadata differs from the approved journal.")
        if not matches(r"[0-9]{1,6}", metadata.get("size")) or int(metadata["size"]) > EVENT_LIMIT:
            raise ValueError("Invalid checkpoint size")
        raw = self.workspace.execute(files.get_media(fileId=identifier))
        after = self.workspace.execute(files.get(fileId=identifier, fields="id,name,parents,mimeType,trashed,size,version"))
        if after != metadata or type(raw) is not bytes or len(raw) != int(metadata["size"]):
            raise WorkstationBlocked("The checkpoint changed during read-back.")
        return raw

    def create(self, identifier, raw):
        from googleapiclient.http import MediaIoBaseUpload

        self._require_write()
        if not file_id(identifier) or type(raw) is not bytes or not 0 < len(raw) <= EVENT_LIMIT:
            raise WorkstationBlocked("Invalid journal upload.")
        files = self.workspace.drive.files()
        media = MediaIoBaseUpload(BytesIO(raw), mimetype="application/json", resumable=False)
        self.workspace.execute(files.create(
            body={"id": identifier, "name": CHECKPOINT_NAME, "parents": [self.folder], "mimeType": "application/json"},
            media_body=media, fields="id",
        ))


class AssignmentJournal:
    """Advance a verified list of work units, keeping a durable intent before effects."""

    def __init__(self, store, root, workload, stages, attempt):
        self.store, self.root, self.attempt = store, root, attempt
        self.stages = tuple(stages)
        if not file_id(root) or not self.stages or len({stage.key for stage in self.stages}) != len(self.stages):
            raise ValueError("Expected a stable root locator and unique stages")
        if type(attempt) is not Attempt:
            raise ValueError("Expected typed GPU attempt evidence")
        self.contract = digest(canonical_json({"workload": workload, "stages": [
            {"name": stage.key, "writes": stage.reconcile is not None} for stage in self.stages
        ]}))
        self.actor = uuid4().hex
        self.results = {}
        self.pending = None
        self.last = None
        self.recovery_warning = None
        self.next_id, self.previous, self.generation = root, None, 0

    def _decode(self, raw):
        if type(raw) is not bytes or not 0 < len(raw) <= EVENT_LIMIT:
            raise ValueError("Invalid checkpoint size")
        envelope = json.loads(raw)
        if type(envelope) is not dict or envelope.keys() != {"body", "sha256"}:
            raise ValueError("Invalid checkpoint envelope")
        body = envelope["body"]
        if envelope["sha256"] != digest(canonical_json(body)) or canonical_json(envelope) != raw:
            raise ValueError("Invalid checkpoint checksum or encoding")
        if (type(body) is not dict or body.keys() != {"schema", "root", "generation", "previous", "next_id",
                                                      "contract", "actor", "time", "attempt", "kind", "details"}
                or type(body["schema"]) is not int or body["schema"] != 2 or body["root"] != self.root
                or type(body["generation"]) is not int or body["generation"] != self.generation
                or body["previous"] != self.previous or not file_id(body["next_id"])
                or body["next_id"] in {self.root, self.next_id} or not matches(r"[0-9a-f]{32}", body["actor"])):
            raise ValueError("Invalid checkpoint lineage")
        if body["contract"] != self.contract:
            raise WorkstationBlocked("The workload differs from the checkpoint. Restore the original contract.")
        if type(body["time"]) is not str or datetime.fromisoformat(body["time"]).utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError("Invalid checkpoint timestamp")
        Attempt(**body["attempt"])
        return body

    def _accept(self, raw):
        body = self._decode(raw)
        kind, details = body["kind"], body["details"]
        stage = self.stages[len(self.results)] if len(self.results) < len(self.stages) else None
        if kind == "start" and self.generation == 0 and details == {}:
            pass
        elif kind == "manual" and self.generation > 0 and self.pending is None and details == {}:
            pass
        elif (kind == "intent" and self.generation > 0 and self.pending is None and stage is not None
              and details == {"stage": stage.key}):
            self.pending = (stage.key, self.next_id)
        elif (kind == "complete" and stage is not None and self.pending is not None and type(details) is dict
              and details.keys() == {"stage", "intent_id", "result", "duration_ms"}
              and (details["stage"], details["intent_id"]) == self.pending
              and type(details["duration_ms"]) is int and details["duration_ms"] >= 0):
            self.results[stage.key] = StageResult.from_json(details["result"])
            self.pending = None
        else:
            raise ValueError("Unexpected checkpoint event")
        self.last = body
        self.next_id, self.previous, self.generation = body["next_id"], digest(raw), self.generation + 1

    def restore(self):
        while True:
            try:
                raw = self.store.read(self.next_id)
                if raw is None:
                    break
                self._accept(raw)
            except (TypeError, ValueError, KeyError, RecursionError):
                self.recovery_warning = "A checkpoint is corrupt. Reconcile the journal before continuing."
                break
        if self.generation == 0 and self.recovery_warning is None:
            raise WorkstationBlocked("The checkpoint root is unavailable under the current Drive grant.")
        for stage in self.stages[:len(self.results)]:
            stage.check_result(self.results[stage.key])
        return self.status()

    def status(self):
        return {"verified_generations": self.generation, "completed": list(self.results),
                "pending": [stage.key for stage in self.stages if stage.key not in self.results],
                "interrupted_stage": self.pending[0] if self.pending else None,
                "recovery_warning": self.recovery_warning,
                "last_gpu_attempt": self.last["attempt"] if self.last else None}

    def _append(self, kind, details):
        if self.recovery_warning:
            raise WorkstationBlocked(self.recovery_warning)
        body = {"schema": 2, "root": self.root, "generation": self.generation, "previous": self.previous,
                "next_id": self.store.reserve(), "contract": self.contract, "actor": self.actor,
                "time": datetime.now(timezone.utc).isoformat(), "attempt": asdict(self.attempt),
                "kind": kind, "details": details}
        encoded = canonical_json(body)
        raw = canonical_json({"body": body, "sha256": digest(encoded)})
        if len(raw) > EVENT_LIMIT:
            raise WorkstationBlocked("The checkpoint is too large. Store artifacts separately and reference them by ID.")
        try:
            self.store.create(self.next_id, raw)
        except WorkstationBlocked:
            # A response can be lost after creation. Only this exact generation belongs to the caller.
            if self.store.read(self.next_id) != raw:
                raise WorkstationBlocked("Checkpoint commit is uncertain or another runtime advanced it. Read back the journal before continuing.") from None
        else:
            if self.store.read(self.next_id) != raw:
                raise WorkstationBlocked("Checkpoint read-back failed. Verify progress before continuing.")
        self._accept(raw)

    def initialize(self):
        if self.generation != 0 or self.store.read(self.root) is not None:
            raise WorkstationBlocked("This assignment journal has already been initialized.")
        self._append("start", {})

    def checkpoint(self):
        if self.generation == 0 or self.pending is not None:
            raise WorkstationBlocked("Manual checkpoints are available at verified stage boundaries.")
        self._append("manual", {})
        return self.status()

    def advance(self, max_stages=None):
        if self.recovery_warning:
            raise WorkstationBlocked(self.recovery_warning)
        if self.generation == 0:
            raise WorkstationBlocked("Initialize or restore the durable journal before running stages.")
        if max_stages is not None and (type(max_stages) is not int or max_stages < 1):
            raise ValueError("max_stages must be a positive integer or None")
        start = len(self.results)
        end = None if max_stages is None else start + max_stages
        for stage in self.stages[start:end]:
            interrupted = self.pending is not None
            if not interrupted:
                self._append("intent", {"stage": stage.key})
            intent_id = self.pending[1]
            started = monotonic()
            if interrupted and stage.reconcile is not None:
                result = stage.reconcile(intent_id)
                if result is None:
                    raise WorkstationBlocked(f"Stage {stage.key} has an uncertain write. Read back the outcome before retrying.")
            else:
                result = stage.run(intent_id)
            stage.check_result(result)
            self._append("complete", {"stage": stage.key, "intent_id": intent_id,
                                      "result": asdict(result), "duration_ms": round((monotonic() - started) * 1000)})
        return self.status()
