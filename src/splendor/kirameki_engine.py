"""Persistent offline bridge to the downloaded Kirameki website engine.

The website's own worker remains the referee and owns the hidden deck.  Local
checkpoint policies only see the actor-safe Observation reconstructed from the
worker payload; their chosen native action is projected back to the website's
atomic USI action.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import multiprocessing as mp
import os
import queue
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .actions import (
    Action,
    BuyMarket,
    BuyReserved,
    ClaimNoble,
    Pay,
    ReturnTokens,
    TakeDistinct,
    TakePair,
)
from .catalog import Catalog, load_default_catalog
from .contracts import DecisionRequest, Policy
from .kirameki_live import SITE_NOBLE_IDS, request_from_snapshot, site_action
from .model import DecisionPhase
from .observation import build_observation
from .replay import REPLAY_SCHEMA_VERSION, ReplayHeader, ReplayRecord
from .result import TerminalReason, TerminalResult
from .rules import apply_legal_action
from .runner import MatchOutcome, MatchResult, RunStatus
from .search_policy import _determinized_state, request_from_observation

if TYPE_CHECKING:
    from .evaluation import FixedEvaluationConfig, ParallelPairResult, _ParallelPairTask


LEVEL_PRESETS: dict[str, dict[str, Any]] = {
    "bga1000-v5": {
        "name": "宝神",
        "model_id": "h128l3_long100k",
        "simulations": 800,
        "leaf_batch_size": 8,
        "mate_probe_ms": 150,
        "mate_probe_depth": 3,
        "ponder": False,
        "chance_widening": None,
    },
    "phoenix-v1": {
        "name": "宝凰",
        "model_id": "h384l8_v4v5",
        "simulations": 20000,
        "leaf_batch_size": 64,
        "mate_probe_ms": 1000,
        "mate_probe_depth": 4,
        "ponder": True,
        "chance_widening": {"base": 1.0, "alpha": 0.5},
    },
}
SUPPORTED_LEVELS = tuple(LEVEL_PRESETS)
TORCH_POOL_BACKENDS = ("torch_cuda", "torch_cpu")
SUPPORTED_BACKENDS = ("wasm_cpu", "webgpu", "ort_cpu", *TORCH_POOL_BACKENDS)
ORT_PACKAGE_DIR = Path("runtime/kirameki_ort")
DEFAULT_WEBGPU_PACKAGE_DIR = Path("runtime/kirameki_webgpu")
KIRAMEKI_RULESET = "kirameki-website-worker-v1"
_ENGINE_IDENTITY_CACHE: dict[tuple[str, str, str, str], tuple[tuple[tuple[int, ...], ...], dict[str, Any]]] = {}
_BRIDGE_CACHE: dict[str, "KiramekiEngineBridge"] = {}


@dataclass(frozen=True, slots=True)
class KiramekiSettings:
    engine_dir: Path
    level_id: str
    backend: str = "wasm_cpu"
    ponder_mode: str = "disabled"
    ponder_simulations: int = 0
    node_binary: str = "node"
    threads: int = 1
    tuning: Mapping[str, Any] = field(default_factory=dict)
    webgpu_package_dir: Path = DEFAULT_WEBGPU_PACKAGE_DIR
    webgpu_adapter: str | None = None
    mode: str = "website"
    active_games: int = 64
    inference_batch_size: int = 128
    pool_workers: int = 10
    local_microbatch: int = 128
    local_max_batch_size: int = 500
    max_batch_wait_ms: float = 1.0
    kirameki_batch_buckets: tuple[int, ...] = ()
    kirameki_compile_mode: str | None = "inductor-cudagraph"
    kirameki_precision: str = "float32"

    @property
    def preset(self) -> dict[str, Any]:
        return LEVEL_PRESETS[self.level_id]

    def effective_tuning(self) -> dict[str, Any]:
        tuning = json.loads(json.dumps(dict(self.tuning), ensure_ascii=False))
        entry = dict(tuning.get(self.level_id, {}))
        aliases = {
            "leaf_batch_size": "leafBatch",
            "mate_probe_ms": "mateProbeMs",
            "mate_probe_depth": "mateProbeDepth",
            "chance_widening": "chanceWidening",
        }
        for source, target in aliases.items():
            if source in entry:
                entry.setdefault(target, entry.pop(source))
        if self.mode != "website":
            entry.update(mateProbeMs=0, ponder=False)
            if self.mode == "greedy":
                entry["simulations"] = 0
            else:
                entry.setdefault("simulations", int(self.preset["simulations"]))
                entry["leafBatch"] = int(self.preset["leaf_batch_size"])
        if self.ponder_mode == "fixed_simulations" and self.ponder_simulations:
            base = int(entry.get("simulations", self.preset["simulations"]))
            entry["simulations"] = base + self.ponder_simulations
        if entry:
            tuning[self.level_id] = entry
        return tuning

    def effective_simulations(self) -> int:
        return int(
            self.effective_tuning()
            .get(self.level_id, {})
            .get("simulations", self.preset["simulations"])
        )

    def to_dict(self) -> dict[str, Any]:
        result = {
            "schema": "kirameki-engine-policy-v1",
            "backend": self.backend,
            "engine_dir": str(self.engine_dir.resolve()),
            "level_id": self.level_id,
            "name": self.preset["name"],
            "model_id": self.preset["model_id"],
            "preset": dict(self.preset),
            "ponder_mode": self.ponder_mode,
            "ponder_simulations": self.ponder_simulations,
            "effective_simulations": self.effective_simulations(),
            "node_binary": self.node_binary,
            "threads": self.threads,
            "tuning": json.loads(json.dumps(dict(self.tuning), ensure_ascii=False)),
            "effective_tuning": self.effective_tuning(),
        }
        if self.mode != "website":
            result.update(mode=self.mode, active_games=self.active_games,
                          inference_batch_size=self.inference_batch_size)
        if self.backend in TORCH_POOL_BACKENDS:
            result.update(
                pool_workers=self.pool_workers,
                local_microbatch=self.local_microbatch,
                local_max_batch_size=self.local_max_batch_size,
                max_batch_wait_ms=self.max_batch_wait_ms,
                kirameki_batch_buckets=list(self.kirameki_batch_buckets),
                kirameki_compile_mode=self.kirameki_compile_mode,
                kirameki_precision=self.kirameki_precision,
            )
        if self.backend == "webgpu":
            result.update(
                webgpu_package_dir=str(self.webgpu_package_dir.resolve()),
                webgpu_adapter=self.webgpu_adapter,
            )
        return result


def settings_from_mapping(value: Mapping[str, Any]) -> KiramekiSettings:
    engine_dir = value.get("engine_dir")
    level_id = value.get("level_id")
    if not isinstance(engine_dir, str) or not engine_dir:
        raise ValueError("kirameki policy requires engine_dir")
    if level_id not in SUPPORTED_LEVELS:
        raise ValueError(
            f"unsupported Kirameki level {level_id!r}; choose {', '.join(SUPPORTED_LEVELS)}"
        )
    backend = str(value.get("backend", "wasm_cpu"))
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"unsupported Kirameki backend {backend!r}; choose {', '.join(SUPPORTED_BACKENDS)}")
    webgpu_adapter = value.get("webgpu_adapter")
    if webgpu_adapter is not None and (
        not isinstance(webgpu_adapter, str) or not webgpu_adapter.strip()
    ):
        raise ValueError("kirameki webgpu_adapter must be a nonempty string")
    webgpu_package_dir = value.get("webgpu_package_dir", str(DEFAULT_WEBGPU_PACKAGE_DIR))
    if not isinstance(webgpu_package_dir, str) or not webgpu_package_dir:
        raise ValueError("kirameki webgpu_package_dir must be a nonempty path")
    if "ponder_mode" not in value and level_id == "phoenix-v1":
        raise ValueError(
            "phoenix-v1 requires an explicit ponder_mode: use 'disabled' and document "
            "the omission, or 'fixed_simulations' with a reproducible extra budget"
        )
    ponder_mode = str(value.get("ponder_mode", "disabled"))
    if ponder_mode not in ("disabled", "fixed_simulations"):
        raise ValueError("ponder_mode must be disabled or fixed_simulations")
    ponder_simulations = int(value.get("ponder_simulations", 0))
    if ponder_simulations < 0:
        raise ValueError("ponder_simulations must be nonnegative")
    if ponder_mode == "fixed_simulations" and ponder_simulations == 0:
        raise ValueError("fixed_simulations ponder requires a positive budget")
    threads = int(value.get("threads", 1))
    if threads != 1:
        raise ValueError("the verified offline WASM bridge requires threads=1")
    tuning = value.get("tuning", {})
    if not isinstance(tuning, Mapping):
        raise ValueError("kirameki tuning must be an object")
    if set(tuning) - {level_id}:
        raise ValueError("kirameki tuning must target the selected level")
    level_tuning = tuning.get(level_id, {})
    if not isinstance(level_tuning, Mapping):
        raise ValueError("kirameki level tuning must be an object")
    allowed = {
        "simulations", "leafBatch", "leaf_batch_size", "mateProbeMs", "mate_probe_ms",
        "mateProbeDepth", "mate_probe_depth", "chanceWidening", "chance_widening",
    }
    if set(level_tuning) - allowed:
        raise ValueError("kirameki tuning accepts simulation, batch, mate-probe and chance settings only")
    mode = value.get("mode", "website")
    if mode not in ("website", "greedy", "turn_search"):
        raise ValueError("unknown Kirameki mode")
    if (backend == "ort_cpu" or backend in TORCH_POOL_BACKENDS) and mode == "website":
        raise ValueError(f"{backend} requires batched Kirameki (greedy or turn_search)")
    active = value.get("active_games", 64)
    rows = value.get("inference_batch_size", 128)
    expected_leaf_batch = int(LEVEL_PRESETS[level_id]["leaf_batch_size"])
    if mode != "website":
        if type(active) is not int or active < 1 or type(rows) is not int or rows < 1:
            raise ValueError("active_games and inference_batch_size must be positive integers")
        if ponder_mode != "disabled" or ponder_simulations:
            raise ValueError("batched Kirameki requires ponder disabled")
        if mode == "turn_search":
            if backend not in TORCH_POOL_BACKENDS and level_id != "bga1000-v5":
                raise ValueError("turn_search on wasm_cpu/webgpu/ort_cpu requires bga1000-v5")
            if rows < expected_leaf_batch:
                raise ValueError(f"turn_search requires inference_batch_size >= {expected_leaf_batch}")
        for key, item in level_tuning.items():
            if key in ("mateProbeMs", "mate_probe_ms") and item == 0:
                continue
            if mode == "turn_search":
                if key == "simulations" and type(item) is int and item > 0:
                    continue
                if key in ("leafBatch", "leaf_batch_size") and item == expected_leaf_batch:
                    continue
            raise ValueError(f"{mode} cannot override {key} with {item!r}")
    elif "active_games" in value or "inference_batch_size" in value:
        raise ValueError("batch settings require greedy or turn_search mode")
    pool_workers = int(value.get("pool_workers", 10))
    local_microbatch = int(value.get("local_microbatch", 128))
    local_max_batch_size = int(value.get("local_max_batch_size", 500))
    max_batch_wait_ms = float(value.get("max_batch_wait_ms", 1.0))
    raw_k_buckets = value.get("kirameki_batch_buckets", ())
    kirameki_batch_buckets = tuple(int(b) for b in raw_k_buckets)
    kirameki_compile_mode = value.get(
        "kirameki_compile_mode",
        "inductor-cudagraph" if backend == "torch_cuda" else None,
    )
    kirameki_precision = str(value.get("kirameki_precision", "float32"))
    if backend in TORCH_POOL_BACKENDS:
        if pool_workers < 1 or local_microbatch < 1 or local_max_batch_size < 1:
            raise ValueError("pool_workers, local_microbatch, and local_max_batch_size must be positive")
        if max_batch_wait_ms < 0:
            raise ValueError("max_batch_wait_ms must be nonnegative")
        if kirameki_batch_buckets and (
            any(b <= 0 for b in kirameki_batch_buckets)
            or tuple(sorted(set(kirameki_batch_buckets))) != kirameki_batch_buckets
        ):
            raise ValueError("kirameki_batch_buckets must be sorted positive integers")
        if kirameki_compile_mode not in (None, "cudagraph", "inductor-cudagraph", "compiled-cudagraph"):
            raise ValueError(f"unsupported kirameki_compile_mode: {kirameki_compile_mode!r}")
        if kirameki_precision not in ("float32", "fp32", "tf32", "bfloat16", "bf16", "float16", "fp16"):
            raise ValueError(f"unsupported kirameki_precision: {kirameki_precision!r}")
    return KiramekiSettings(
        mode=mode,
        active_games=active,
        inference_batch_size=rows,
        engine_dir=Path(engine_dir).resolve(),
        level_id=str(level_id),
        backend=backend,
        ponder_mode=ponder_mode,
        ponder_simulations=ponder_simulations,
        node_binary=str(value.get("node_binary", "node")),
        threads=threads,
        tuning=dict(tuning),
        webgpu_package_dir=Path(webgpu_package_dir).resolve(),
        webgpu_adapter=webgpu_adapter,
        pool_workers=pool_workers,
        local_microbatch=local_microbatch,
        local_max_batch_size=local_max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        kirameki_batch_buckets=kirameki_batch_buckets,
        kirameki_compile_mode=kirameki_compile_mode,
        kirameki_precision=kirameki_precision,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest(engine_dir: Path) -> dict[str, Any]:
    path = engine_dir / "manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Kirameki engine manifest not found: {path}") from None
    if not isinstance(value, dict) or not isinstance(value.get("files"), list):
        raise ValueError(f"invalid Kirameki engine manifest: {path}")
    return value


def engine_identity(settings: KiramekiSettings) -> dict[str, Any]:
    """Hash every downloaded asset and the selected model manifest."""

    manifest_path = settings.engine_dir / "manifest.json"
    manifest = _manifest(settings.engine_dir)
    source_files = (Path(__file__), Path(__file__).with_name("kirameki_engine_host.mjs"),
                    Path(__file__).with_name("kirameki_live.py"))
    if settings.mode != "website":
        source_files += tuple(Path(__file__).with_name(name) for name in (
            "kirameki_batch.py", "kirameki_local_batch.py",
        ))
    if settings.backend in TORCH_POOL_BACKENDS:
        source_files += tuple(Path(__file__).with_name(name) for name in (
            "kirameki_pool.py", "kirameki_onnx_torch.py",
        ))
    if settings.backend == "ort_cpu":
        source_files += (ORT_PACKAGE_DIR / "package-lock.json",)
    asset_paths = (settings.engine_dir / str(entry["path"]) for entry in manifest["files"])
    stamps = tuple(
        (stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns)
        for stamp in (path.stat() for path in (manifest_path, *source_files, *asset_paths))
    )
    key = (str(manifest_path), settings.level_id, settings.mode, settings.backend)
    cached = _ENGINE_IDENTITY_CACHE.get(key)
    if cached is not None and cached[0] == stamps:
        return dict(cached[1])
    files: dict[str, str] = {}
    for entry in manifest["files"]:
        relative = str(entry.get("path", ""))
        expected = str(entry.get("sha256", ""))
        if not relative or not expected:
            raise ValueError("manifest file entry is missing path or sha256")
        path = settings.engine_dir / relative
        digest = _sha256(path)
        if digest != expected:
            raise ValueError(f"Kirameki asset hash mismatch: {path}")
        files[relative] = digest
    models = manifest.get("models")
    if not isinstance(models, Mapping) or settings.level_id not in models:
        raise ValueError(f"manifest has no model for level {settings.level_id}")
    model = models[settings.level_id]
    weights = str(model["weights"])
    site_manifest = str(model["site_manifest"])
    identity = {
        "schema": "kirameki-engine-assets-v1",
        "ruleset": KIRAMEKI_RULESET,
        "engine_dir": str(settings.engine_dir),
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "level_id": settings.level_id,
        "model_id": str(model["model_id"]),
        "weights": weights,
        "weights_sha256": files[weights],
        "site_manifest": site_manifest,
        "site_manifest_sha256": files[site_manifest],
        "files_sha256": files,
        "bridge_source_sha256": {path.name: _sha256(path) for path in source_files},
        "interactive_delay": "disabled",
    }
    _ENGINE_IDENTITY_CACHE[key] = (stamps, identity)
    return dict(identity)


def _file_url(path: Path) -> str:
    return path.resolve().as_uri()


def _asset_params(settings: KiramekiSettings) -> dict[str, Any]:
    manifest = _manifest(settings.engine_dir)
    by_name = {
        Path(str(entry["path"])).name: settings.engine_dir / str(entry["path"])
        for entry in manifest["files"]
    }

    def pick(*, prefix: str, suffix: str, exclude: str | None = None) -> Path:
        matches = [
            path
            for name, path in by_name.items()
            if name.startswith(prefix) and name.endswith(suffix)
            and (exclude is None or exclude not in name)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one Kirameki asset {prefix}*{suffix}, found {len(matches)}"
            )
        return matches[0]

    worker = pick(prefix="worker.", suffix=".mjs")
    engine_js = pick(prefix="csplendor.", suffix=".mjs")
    engine_wasm = pick(prefix="csplendor.", suffix=".wasm")
    ort_js = pick(prefix="ort.wasm.min.", suffix=".mjs")
    ort_mjs = pick(prefix="ort-wasm-simd-threaded.", suffix=".mjs", exclude="asyncify")
    ort_wasm = pick(prefix="ort-wasm-simd-threaded.", suffix=".wasm", exclude="asyncify")
    models = {
        str(model["model_id"]): {
            "manifest": _file_url(settings.engine_dir / str(model["site_manifest"])),
            "model": _file_url(settings.engine_dir / str(model["weights"])),
        }
        for model in manifest["models"].values()
    }
    assets = {
        "workerJs": _file_url(worker),
        "engineJs": _file_url(engine_js),
        "engineWasm": _file_url(engine_wasm),
        "ortJs": _file_url(ort_js),
        "ortMjs": _file_url(ort_mjs),
        "ortWasm": _file_url(ort_wasm),
        "gpu": {"wasmParts": []},
    }
    no_gpu = settings.backend != "webgpu"
    if not no_gpu:
        assets["gpu"] = {
            "js": _file_url(pick(prefix="ort.webgpu.min.", suffix=".mjs")),
            "mjs": _file_url(pick(prefix="ort-wasm-simd-threaded.asyncify.", suffix=".mjs")),
            "wasmParts": [
                _file_url(pick(prefix=f"ort-wasm-simd-threaded.asyncify.part{i}.", suffix=".wasm"))
                for i in (0, 1)
            ],
        }
    return {
        "assets": assets,
        "models": models,
        "threads": settings.threads,
        "noGpu": no_gpu,
        "tuning": settings.effective_tuning(),
        "mode": settings.mode,
        "batchRows": settings.inference_batch_size,
        "levelId": settings.level_id,
        "bench": {"inference": "wasm" if no_gpu else "webgpu"},
    }


class KiramekiEngineBridge:
    """One long-lived Node process hosting the downloaded website worker."""

    def __init__(self, settings: KiramekiSettings) -> None:
        self.mode = settings.mode
        params = _asset_params(settings)
        host = Path(__file__).with_name("kirameki_engine_host.mjs")
        environment = dict(os.environ)
        environment.setdefault("OMP_NUM_THREADS", "1")
        self._process = subprocess.Popen(
            [
                settings.node_binary,
                str(host),
                json.dumps(
                    {
                        **params,
                        "ortPackageDir": str(ORT_PACKAGE_DIR.resolve()) if settings.backend == "ort_cpu" else None,
                        "webgpuPackageDir": str(settings.webgpu_package_dir.resolve()),
                        "webgpuAdapter": settings.webgpu_adapter,
                    },
                    ensure_ascii=False,
                ),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=environment,
        )
        if self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("failed to create Kirameki Node pipes")
        self._stdin = self._process.stdin
        self._stdout = self._process.stdout
        self._stderr = self._process.stderr
        self._pending: dict[int, tuple[queue.Queue[Any], float]] = {}
        self._rid = 0
        self._lock = threading.Lock()
        self._stderr_tail = ""
        self._closed = False
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_reader.start()
        self.gpu_info: dict[str, Any] | None = None
        try:
            self.init = self.call({"cmd": "init", **params}, timeout=120)
            if settings.backend == "webgpu":
                self.gpu_info = self.call(
                    {"cmd": "warmModel", "modelId": settings.preset["model_id"]}, timeout=120
                )
                if self.gpu_info["backend"] != "webgpu":
                    raise RuntimeError("Kirameki did not initialize WebGPU inference")
        except BaseException:
            self.close()
            raise

    def _read_stdout(self) -> None:
        assert self._stdout is not None
        for line in self._stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if message.get("cmd") not in ("result", "error"):
                continue
            rid = message.get("rid")
            with self._lock:
                pending = self._pending.get(rid)
            if pending is None:
                continue
            pending[0].put(message)
        with self._lock:
            pending = tuple(self._pending.values())
            self._pending.clear()
        for channel, _ in pending:
            channel.put(RuntimeError("Kirameki Node process exited"))

    def _read_stderr(self) -> None:
        assert self._stderr is not None
        for line in self._stderr:
            self._stderr_tail = (self._stderr_tail + line)[-8192:]

    def call(self, payload: Mapping[str, Any], *, timeout: float = 3600.0) -> Any:
        if self._closed:
            raise RuntimeError("Kirameki Node process is closed")
        with self._lock:
            self._rid += 1
            rid = self._rid
            channel: queue.Queue[Any] = queue.Queue(maxsize=1)
            self._pending[rid] = (channel, time.monotonic())
        message = dict(payload)
        message["rid"] = rid
        try:
            self._stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._stdin.flush()
        except BrokenPipeError:
            raise RuntimeError(
                f"Kirameki Node process exited; stderr: {self._stderr_tail[-2000:]}"
            ) from None
        try:
            reply = channel.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"Kirameki Node command timed out: {payload.get('cmd')}") from None
        finally:
            with self._lock:
                self._pending.pop(rid, None)
        if isinstance(reply, BaseException):
            raise RuntimeError(f"{reply}; stderr: {self._stderr_tail[-2000:]}")
        if reply.get("cmd") == "error":
            raise RuntimeError(
                f"Kirameki engine error: {reply.get('message')}; "
                f"code={reply.get('code')!r} args={reply.get('args')!r}"
            )
        return reply.get("result")

    def new_game(
        self,
        seed: int,
        *,
        human_seat: int,
        level_id: str,
        moves: Sequence[str] = (),
    ) -> dict[str, Any]:
        if self.mode != "website":
            raise ValueError("use batchStep for greedy and turn_search games")
        if human_seat not in (0, 1):
            raise ValueError("human_seat must be 0 or 1")
        levels = [None, None]
        levels[1 - human_seat] = level_id
        result = self.call(
            {
                "cmd": "newGame",
                "request": {
                    "seed": int(seed),
                    "mode": "human-vs-ai",
                    "humanSeat": human_seat,
                    "levelIds": levels,
                    "humanClock": "unlimited",
                    "startedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "ranked": False,
                    "moves": list(moves),
                },
            }
        )
        return result

    def human_action(self, index: int) -> dict[str, Any]:
        return self.call({"cmd": "humanAction", "index": int(index)})

    def ai_action(self) -> dict[str, Any]:
        return self.call({"cmd": "aiAction"})

    def probe_mate(
        self,
        *,
        seed: int,
        moves: Sequence[str],
        ms: int,
        depth: int,
        previous_value: float | None = None,
    ) -> dict[str, Any]:
        return self.call(
            {
                "cmd": "probeMate",
                "seed": int(seed),
                "moves": list(moves),
                "ms": int(ms),
                "depth": int(depth),
                "previousValue": previous_value,
            }
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._process.terminate()
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown
        try:
            self.close()
        except Exception:
            pass


def _bridge_key(settings: KiramekiSettings) -> str:
    return json.dumps(settings.to_dict(), sort_keys=True, ensure_ascii=False)


def shared_bridge(settings: KiramekiSettings) -> KiramekiEngineBridge:
    key = _bridge_key(settings)
    bridge = _BRIDGE_CACHE.get(key)
    if bridge is None:
        bridge = KiramekiEngineBridge(settings)
        _BRIDGE_CACHE[key] = bridge
    return bridge


def close_shared_bridges() -> None:
    while _BRIDGE_CACHE:
        _, bridge = _BRIDGE_CACHE.popitem()
        bridge.close()


atexit.register(close_shared_bridges)


def snapshot_from_payload(payload: Mapping[str, Any], catalog: Catalog | None = None) -> dict[str, Any]:
    del catalog
    human_seat = int(payload["human_seat"])
    state = payload["state"]
    return {
        "schema": "kirameki-engine-v1",
        "ranked": False,
        "perspective": human_seat,
        "human_seat": human_seat,
        "isHumanTurn": int(state["board"]["current_player"]) == human_seat,
        "publicReservedCardIds": list(payload.get("public_reserved_card_ids", [])),
        "hiddenReservedLevels": dict(payload.get("hidden_reserved_levels", {})),
        "moves": [str(move["usi"]) for move in payload.get("moves", [])],
        "state": state,
    }


def _expected_return(action: Action | None) -> tuple[int, ...]:
    if isinstance(action, ReturnTokens):
        return tuple(int(value) for value in action.tokens)
    return (0, 0, 0, 0, 0, 0)


def _site_pay(action: Mapping[str, Any]) -> tuple[int, ...] | None:
    value = action.get("pay")
    return None if value is None else tuple(int(item) for item in value)


def _followup_request(
    request: DecisionRequest, chosen: Action, catalog: Catalog,
) -> DecisionRequest | None:
    if not isinstance(
        chosen,
        (TakeDistinct, TakePair, BuyMarket, BuyReserved),
    ):
        return None
    state = _determinized_state(request.observation, catalog, seed=0)
    following = apply_legal_action(state, chosen, catalog)
    if following.current_player != 0:
        return None
    if following.phase not in (DecisionPhase.PAYMENT, DecisionPhase.RETURN_TOKENS):
        return None
    return request_from_observation(build_observation(following, 0, catalog), catalog=catalog)


def select_site_action_index(
    payload: Mapping[str, Any],
    request: DecisionRequest,
    policy: Policy,
    *,
    catalog: Catalog | None = None,
) -> tuple[int, Action, Action | None]:
    """Project one exact local policy choice to the website legal index."""

    steps = _site_action_steps(payload, request, catalog or load_default_catalog())
    action = None
    while True:
        try:
            decision = steps.send(action)
        except StopIteration as done:
            return done.value
        action = policy.choose(decision)


def _site_action_steps(payload, request, catalog):
    """Suspend on each native decision, including conditional payment/returns."""
    actions = list(payload["state"].get("legal_actions", []))
    if not actions:
        raise ValueError("website payload has no legal actions")
    if len(actions) == 1 and int(actions[0]["type"]) in (5, 6):
        return int(actions[0]["index"]), site_action(actions[0]), None

    chosen = yield request
    followup = None
    phase = request.observation.phase
    if phase is DecisionPhase.MAIN_ACTION:
        following = _followup_request(request, chosen, catalog)
        if following is not None:
            followup = yield following
            expected = Pay if following.observation.phase is DecisionPhase.PAYMENT else ReturnTokens
            if not isinstance(followup, expected):
                raise ValueError(f"expected {expected.__name__} for local follow-up")
        expected_return = _expected_return(followup)
        expected_pay = tuple(int(v) for v in followup.tokens) if isinstance(followup, Pay) else None
        for action in actions:
            if site_action(action) != chosen:
                continue
            # Reserve actions submit only the reservation; the website then
            # exposes the mandatory token return as its own legal phase.  Take
            # actions, by contrast, carry the chosen return in the atomic USI.
            if isinstance(chosen, (TakeDistinct, TakePair)) and (
                tuple(int(v) for v in action.get("return_gems", [0] * 6))
                != expected_return
            ):
                continue
            if isinstance(chosen, (BuyMarket, BuyReserved)):
                if _site_pay(action) != expected_pay:
                    continue
            return int(action["index"]), chosen, followup
    elif phase is DecisionPhase.RETURN_TOKENS:
        if not isinstance(chosen, ReturnTokens):
            raise ValueError("return-token phase policy did not return ReturnTokens")
        colors = tuple(int(value) for value in chosen.tokens)
        if sum(colors) != 1:
            # The website exposes one-token return actions.  Order is irrelevant
            # to the final multiset, so submit the first token deterministically.
            color = next(index for index, value in enumerate(colors) if value)
            wanted = tuple(int(index == color) for index in range(6))
        else:
            wanted = colors
        for action in actions:
            if int(action["type"]) == 7 and tuple(int(v) for v in action["return_gems"]) == wanted:
                return int(action["index"]), chosen, None
    elif phase is DecisionPhase.CHOOSE_NOBLE:
        if not isinstance(chosen, ClaimNoble):
            raise ValueError("noble phase policy did not return ClaimNoble")
        for action in actions:
            if int(action["type"]) == 5 and SITE_NOBLE_IDS[int(action["noble_choice"])] == chosen.noble_id:
                return int(action["index"]), chosen, None
    else:  # pragma: no cover - engine contract prevents this
        raise ValueError(f"unsupported local decision phase: {phase}")

    detail = {
        "phase": phase.value,
        "local_action": repr(chosen),
        "followup": repr(followup),
        "site_actions": actions,
    }
    raise ValueError("local policy action has no exact website action: " + json.dumps(detail, ensure_ascii=False))


def _site_main_moves(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        move
        for move in payload.get("moves", [])
        if not str(move.get("usi", "")).startswith(("return:", "noble:"))
    ]


def _terminal_from_payload(
    payload: Mapping[str, Any],
    *,
    game_in_pair: int,
    reason: TerminalReason,
) -> tuple[TerminalResult, int | None, tuple[int, int], tuple[int, int]]:
    state = payload["state"]
    players = state["players"]
    physical_order = (0 ^ game_in_pair, 1 ^ game_in_pair)
    scores = tuple(int(players[index]["points"]) for index in physical_order)
    cards = tuple(len(players[index]["purchased_cards"]) for index in physical_order)
    physical_winner = int(state["board"]["winner"])
    if physical_winner not in (-2, 0, 1):
        raise ValueError(f"invalid website terminal winner code: {physical_winner}")
    winner_id = (
        None
        if physical_winner not in (0, 1)
        else physical_winner ^ game_in_pair
    )
    winner_ids = (0, 1) if winner_id is None else (winner_id,)
    physical_turns = [0, 0]
    for move in _site_main_moves(payload):
        physical_turns[int(move["player"])] += 1
    completed_turns = (physical_turns[physical_order[0]], physical_turns[physical_order[1]])
    result = TerminalResult(
        scores=scores,
        purchased_card_counts=cards,
        winner_ids=winner_ids,
        completed_turns=completed_turns,
        reason=reason,
    )
    return result, winner_id, scores, cards


def _kirameki_replay(
    catalog: Catalog, game_seed: int, first_player: int, result: TerminalResult | None = None
) -> ReplayRecord:
    # Site USI moves are logged separately from the native engine replay events.
    return ReplayRecord(
        header=ReplayHeader(
            schema_version=REPLAY_SCHEMA_VERSION,
            ruleset_id=KIRAMEKI_RULESET,
            data_fingerprint=catalog.data_fingerprint,
            rng_algorithm="kirameki-website-worker",
            game_seed=game_seed,
            first_player=first_player,
        ),
        result=result,
    )


def _payload_digest(payload: Mapping[str, Any]) -> str:
    state_and_moves = (
        payload["state"],
        payload.get("termination_reason"),
        [(move["player"], move["usi"]) for move in payload.get("moves", [])],
    )
    value = json.dumps(state_and_moves, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def play_kirameki_game(
    *,
    pair_id: int,
    game_in_pair: int,
    game_seed: int,
    policy_seeds: tuple[int, int],
    local_policy: Policy,
    local_id: int,
    kirameki: KiramekiSettings,
    bridge: KiramekiEngineBridge,
    catalog: Catalog,
    failure_dir: Path,
    max_completed_turns: int,
    policy_names: tuple[str, str],
) -> tuple[MatchResult, dict[str, Any]]:
    """Run one seat-swapped game with Kirameki as the authoritative referee."""

    payload = bridge.new_game(game_seed, human_seat=local_id ^ game_in_pair,
                              level_id=kirameki.level_id)
    steps = _game_steps(
        pair_id=pair_id, game_in_pair=game_in_pair, game_seed=game_seed,
        policy_seeds=policy_seeds, policy_names=policy_names, local_id=local_id,
        kirameki=kirameki, catalog=catalog, failure_dir=failure_dir,
        max_completed_turns=max_completed_turns, payload=payload,
    )
    try:
        event = next(steps)
        while True:
            try:
                if isinstance(event, DecisionRequest):
                    reply = local_policy.choose(event)
                elif event is None:
                    reply = bridge.ai_action()
                else:
                    reply = bridge.human_action(event)
            except Exception as error:
                event = steps.throw(error)
            else:
                event = steps.send(reply)
    except StopIteration as done:
        return done.value


def _game_steps(*, pair_id, game_in_pair, game_seed, policy_seeds, policy_names,
                local_id, kirameki, catalog, failure_dir, max_completed_turns, payload):
    """Yield DecisionRequest, site action index, or None for a site AI move."""
    local_seat = local_id ^ game_in_pair
    main_request: DecisionRequest | None = None
    local_decisions = 0
    ai_decisions = 0
    started = time.perf_counter()
    try:
        while True:
            state = payload["state"]
            board = state["board"]
            if bool(board["game_over"]) or payload.get("termination_reason") is not None:
                break
            completed_turns = len(_site_main_moves(payload))
            if completed_turns >= max_completed_turns and not (
                board["waiting_noble"] or board["waiting_return"]
            ):
                failure = failure_dir / (
                    f"pair-{pair_id:06d}-game-{game_in_pair}-turn-limit.json"
                )
                failure.parent.mkdir(parents=True, exist_ok=True)
                failure.write_text(
                    json.dumps(
                        {"reason": "turn_limit", "payload": payload, "limit": max_completed_turns},
                        ensure_ascii=False,
                        sort_keys=True,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                return _error_match(
                    pair_id,
                    game_in_pair,
                    game_seed,
                    policy_seeds,
                    policy_names,
                    RunStatus.ENGINEERING_TRUNCATION,
                    "TurnLimit",
                    f"website game exceeded {max_completed_turns} completed player turns",
                    failure,
                    payload,
                    catalog,
                ), {"local_seat": local_seat, "payload": payload}

            current = int(board["current_player"])
            if current == local_seat:
                snapshot = snapshot_from_payload(payload, catalog)
                legal = list(state.get("legal_actions", []))
                if len(legal) == 1 and int(legal[0]["type"]) in (5, 6):
                    payload = yield int(legal[0]["index"])
                    continue
                request = request_from_snapshot(
                    snapshot,
                    catalog,
                    previous=None if request_phase(snapshot) is DecisionPhase.MAIN_ACTION else main_request,
                )
                if request.observation.phase is DecisionPhase.MAIN_ACTION:
                    main_request = request
                index, _, _ = yield from _site_action_steps(payload, request, catalog)
                payload = yield index
                local_decisions += 1
            else:
                payload = yield None
                main_request = None
                ai_decisions += 1

        site_reason = payload.get("termination_reason")
        reason_map = {
            "rules": TerminalReason.FINAL_ROUND,
            "stalemate": TerminalReason.STALEMATE,
            "repetition": TerminalReason.REPETITION,
        }
        if site_reason not in reason_map:
            failure = failure_dir / (
                f"pair-{pair_id:06d}-game-{game_in_pair}-site-terminal.json"
            )
            failure.parent.mkdir(parents=True, exist_ok=True)
            failure.write_text(
                json.dumps(
                    {"reason": "unsupported_site_terminal", "termination_reason": site_reason, "payload": payload},
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return _error_match(
                pair_id,
                game_in_pair,
                game_seed,
                policy_seeds,
                policy_names,
                RunStatus.ENGINEERING_TRUNCATION,
                "SiteTerminal",
                f"unsupported website termination_reason: {site_reason!r}",
                failure,
                payload,
                catalog,
            ), {"local_seat": local_seat, "site_terminal_reason": site_reason}

        terminal, winner_id, scores, cards = _terminal_from_payload(
            payload, game_in_pair=game_in_pair, reason=reason_map[site_reason]
        )
        outcome = (
            MatchOutcome.DRAW
            if winner_id is None
            else (MatchOutcome.A_WIN if winner_id == 0 else MatchOutcome.A_LOSS)
        )
        physical_turns = [0, 0]
        for move in _site_main_moves(payload):
            physical_turns[int(move["player"])] += 1
        completed_turns = (
            physical_turns[local_id ^ game_in_pair],
            physical_turns[(1 - local_id) ^ game_in_pair],
        )
        first_player = game_in_pair
        replay = _kirameki_replay(catalog, game_seed, first_player, terminal)
        match = MatchResult(
            pair_id=pair_id,
            game_in_pair=game_in_pair,
            game_seed=game_seed,
            policy_names=policy_names,
            policy_seeds=policy_seeds,
            first_player=first_player,
            status=RunStatus.NATURAL_TERMINAL,
            normal_end=True,
            terminal_result=terminal,
            outcome_for_a=outcome,
            winner_id=winner_id,
            draw=winner_id is None,
            scores=scores,
            purchased_card_counts=cards,
            completed_turns=completed_turns,
            completed_player_turns=sum(completed_turns),
            decision_count=len(payload.get("moves", [])),
            forced_skips=sum(move["usi"] == "pass" for move in payload.get("moves", [])),
            replay=replay,
            final_state_digest=_payload_digest(payload),
        )
        meta = {
            "engine": "kirameki_website_worker",
            "level_id": kirameki.level_id,
            "local_policy_id": local_id,
            "local_seat": local_seat,
            "local_decisions": local_decisions,
            "kirameki_decisions": ai_decisions,
            "elapsed_seconds": time.perf_counter() - started,
            "backend": kirameki.backend,
            "ponder_mode": kirameki.ponder_mode,
            "ponder_simulations": kirameki.ponder_simulations,
            "effective_simulations": kirameki.effective_simulations(),
            "effective_tuning": kirameki.effective_tuning(),
            "mate_probe_ms": int(
                kirameki.effective_tuning().get(kirameki.level_id, {}).get(
                    "mateProbeMs", kirameki.preset["mate_probe_ms"]
                )
            ),
            "mate_probe_depth": int(
                kirameki.effective_tuning().get(kirameki.level_id, {}).get(
                    "mateProbeDepth", kirameki.preset["mate_probe_depth"]
                )
            ),
            "site_moves": [move["usi"] for move in payload.get("moves", [])],
            "site_terminal_reason": site_reason,
        }
        return match, meta
    except Exception as error:
        failure = failure_dir / f"pair-{pair_id:06d}-game-{game_in_pair}-error.json"
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(
            json.dumps(
                {"reason": "error", "error": repr(error), "payload": payload},
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return _error_match(
            pair_id,
            game_in_pair,
            game_seed,
            policy_seeds,
            policy_names,
            RunStatus.ERROR,
            type(error).__name__,
            str(error),
            failure,
            payload,
            catalog,
        ), {"local_seat": local_seat, "site_terminal_reason": payload.get("termination_reason")}


def request_phase(snapshot: Mapping[str, Any]) -> DecisionPhase:
    board = snapshot["state"]["board"]
    if board["waiting_return"]:
        return DecisionPhase.RETURN_TOKENS
    if board["waiting_noble"]:
        return DecisionPhase.CHOOSE_NOBLE
    return DecisionPhase.MAIN_ACTION


def _error_match(
    pair_id: int,
    game_in_pair: int,
    game_seed: int,
    policy_seeds: tuple[int, int],
    policy_names: tuple[str, str],
    status: RunStatus,
    error_type: str,
    error_detail: str,
    failure_scene: Path,
    payload: Mapping[str, Any],
    catalog: Catalog,
) -> MatchResult:
    replay = _kirameki_replay(catalog, game_seed, game_in_pair)
    return MatchResult(
        pair_id=pair_id,
        game_in_pair=game_in_pair,
        game_seed=game_seed,
        policy_names=policy_names,
        policy_seeds=policy_seeds,
        first_player=game_in_pair,
        status=status,
        normal_end=False,
        terminal_result=None,
        outcome_for_a=None,
        winner_id=None,
        draw=False,
        scores=None,
        purchased_card_counts=None,
        completed_turns=(0, 0),
        completed_player_turns=0,
        decision_count=len(payload.get("moves", [])),
        forced_skips=sum(move["usi"] == "pass" for move in payload.get("moves", [])),
        replay=replay,
        final_state_digest=_payload_digest(payload),
        failure_scene=failure_scene,
        error_type=error_type,
        error_detail=error_detail,
    )


def _run_pair(task: _ParallelPairTask, device: str) -> ParallelPairResult:
    from .evaluation import (
        ParallelPairResult,
        _append_game_log,
        _create_serializable_policy,
        _game_log_record,
        _numeric_policy_stats,
        _sum_numeric_stats,
    )

    local_id = 0 if task.policy_a.kind != "kirameki" else 1
    local_spec = task.policy_a if local_id == 0 else task.policy_b
    kirameki_spec = task.policy_b if local_id == 0 else task.policy_a
    kirameki = settings_from_mapping(kirameki_spec.kirameki or {})
    identity = engine_identity(kirameki)
    bridge = shared_bridge(kirameki)
    catalog = load_default_catalog()
    policy_seeds = (
        task.policy_seed_base + task.pair_id * 2,
        task.policy_seed_base + task.pair_id * 2 + 1,
    )
    matches: list[MatchResult] = []
    a_stats: dict[str, int | float] = {}
    b_stats: dict[str, int | float] = {}
    records: list[dict[str, Any]] = []
    failure_dir = Path(task.failure_dir)
    for game_in_pair in (0, 1):
        local_policy = _create_serializable_policy(
            local_spec, seed=policy_seeds[local_id], device=device
        )
        match, meta = play_kirameki_game(
            pair_id=task.pair_id,
            game_in_pair=game_in_pair,
            game_seed=task.game_seed,
            policy_seeds=policy_seeds,
            local_policy=local_policy,
            local_id=local_id,
            kirameki=kirameki,
            bridge=bridge,
            catalog=catalog,
            failure_dir=failure_dir / f"pair-{task.pair_id:06d}-game-{game_in_pair}",
            max_completed_turns=task.max_completed_turns,
            policy_names=(task.policy_a.name, task.policy_b.name),
        )
        matches.append(match)
        local_stats = _numeric_policy_stats(local_policy)
        kirameki_stats = {
            "decisions": int(meta.get("kirameki_decisions", 0)),
            "elapsed_seconds": float(meta.get("elapsed_seconds", 0.0)),
        }
        if local_id == 0:
            _sum_numeric_stats(a_stats, local_stats)
            _sum_numeric_stats(b_stats, kirameki_stats)
        else:
            _sum_numeric_stats(a_stats, kirameki_stats)
            _sum_numeric_stats(b_stats, local_stats)
        record = _game_log_record(
            match,
            local_stats if local_id == 0 else kirameki_stats,
            kirameki_stats if local_id == 0 else local_stats,
        )
        record["kirameki"] = {**meta, "engine_identity": identity}
        if bridge.gpu_info is not None:
            record["kirameki"]["inference_device"] = bridge.gpu_info
        _append_game_log(task, record)
        records.append(record)
    return ParallelPairResult(
        matches=(matches[0], matches[1]),
        policy_a_stats=a_stats,
        policy_b_stats=b_stats,
        records=tuple(records),
    )


def evaluate_kirameki_pairs(
    config: FixedEvaluationConfig,
    missing_ids: Sequence[int],
    game_log_dir: Path,
    failure_dir: Path,
    *,
    pair_callback=None,
) -> dict[str, Any]:
    """Evaluate missing pair ids with a persistent Node process per worker."""

    from .evaluation import _ParallelPairTask, _parallel_worker_init

    tasks = tuple(
        _ParallelPairTask(
            policy_a=config.policy_a,
            policy_b=config.policy_b,
            pair_id=int(pair_id),
            game_seed=int(config.game_seeds[int(pair_id)]),
            policy_seed_base=config.policy_seed_base,
            max_completed_turns=config.max_completed_turns,
            failure_dir=str(Path(failure_dir)),
            adjudicate_deterministic_policy_cycles=False,
            game_log_dir=str(Path(game_log_dir)),
        )
        for pair_id in missing_ids
    )
    opponent = config.policy_a if config.policy_a.kind == "kirameki" else config.policy_b
    settings = settings_from_mapping(opponent.kirameki or {})
    stats = {
        "backend": f"kirameki_node_{settings.backend}",
        "workers": config.workers,
        "local_device": config.device,
        "pairs": len(tasks),
    }
    if not tasks:
        return stats
    if settings.backend in TORCH_POOL_BACKENDS:
        from .kirameki_pool import evaluate_kirameki_pool

        _parallel_worker_init()
        return evaluate_kirameki_pool(config, settings, tasks, pair_callback)
    if settings.mode != "website":
        from .kirameki_batch import evaluate_batches

        _parallel_worker_init()
        return evaluate_batches(config, settings, tasks, pair_callback)
    if config.workers == 1:
        _parallel_worker_init()
        for task in tasks:
            result = _run_pair(task, config.device)
            if pair_callback is not None:
                pair_callback(result)
        return stats
    context = mp.get_context("spawn")
    executor = ProcessPoolExecutor(
        max_workers=min(config.workers, len(tasks)), mp_context=context,
        initializer=_parallel_worker_init,
    )
    try:
        futures = [executor.submit(_run_pair, task, config.device) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            if pair_callback is not None:
                pair_callback(result)
    except BaseException:
        worker_processes = tuple((executor._processes or {}).values())
        executor.shutdown(wait=False, cancel_futures=True)
        for process in worker_processes:
            try:
                if process.is_alive():
                    process.terminate()
            except OSError:
                pass
        for process in worker_processes:
            process.join(timeout=2)
            try:
                if process.is_alive():
                    process.kill()
            except OSError:
                pass
            process.join()
        raise
    else:
        executor.shutdown(wait=True)
    return stats
