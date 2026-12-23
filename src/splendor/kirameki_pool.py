"""Unified single-GPU-owner multi-worker pool for high-speed Kirameki matches.

Architecture:
- One Python GPU owner process holds BOTH models in a single CUDA context:
  * `policy_a`: local native ActorCritic (`FrozenSearchInference`, native-cudagraph)
  * `policy_b`: exact Kirameki ONNX model (`KiramekiTorchEvaluator`, inductor-cudagraph)
- `N` spawned CPU worker processes (no CUDA context) each drive `quota` active
  games concurrently using:
  * local C++ `NativeSearchJob` (`_native_search` extension) for `policy_a`
  * one lightweight Node child process running only `csplendor.wasm` + `worker.mjs`
    (no WebGPU / Dawn / ORT-WASM) communicating over a binary UNIX socketpair
- Leaf evaluations from both sides travel via POSIX `/dev/shm` slots to the GPU
  owner, which coalesces across all workers into large CUDA Graph batches and
  computes Kirameki legal-action gather + softmax directly on GPU.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import queue
import socket
import struct
import subprocess
import threading
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, replace
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .actions import Action
from .catalog import load_default_catalog
from .contracts import DecisionRequest
from .evaluation import (
    ParallelPairResult,
    _ParallelPairTask,
    _game_log_record,
    _sum_numeric_stats,
)
from .evaluation_pool import _PairLogWriter
from .kirameki_engine import (
    KiramekiSettings,
    _asset_params,
    _game_steps,
    _manifest,
    engine_identity,
)
from .kirameki_onnx_torch import KiramekiTorchEvaluator
from .mcts_policy import MCTSConfig
from .model import DecisionPhase
from .multiworker_gpu import (
    SlotNames,
    _OutputSink,
    _RemoteEvaluator,
    _Slot,
    _watch_owner,
)
from .native_policy import (
    ChanceWideningConfig,
    NativeChancePUCTSearchPolicy,
    NativeGreedyPolicy,
    NativePUCTSearchPolicy,
    _default_catalog,
    _extension,
    _native_catalog,
)
from .opponent_pool import load_frozen_actor_critic_checkpoint
from .runner import RunStatus
from .search_inference import FrozenSearchInference, InferenceConfig

_REQ_MAGIC = 0x4B495251  # 'KIRQ'
_REP_MAGIC = 0x4B495250  # 'KIRP'
_REQ_HDR = struct.Struct("<6I")
_REP_HDR = struct.Struct("<5I")
_KIRAMEKI_STATE_DIM = 316
_MAX_LEGAL_PER_ROW = 128


@dataclass(frozen=True)
class _KiramekiSlotNames:
    states: str
    legal_ids: str
    offsets: str
    scores: str
    values: str
    max_rows: int
    state_dim: int
    max_legal: int


class _KiramekiSlot:
    """Shared-memory transfer buffer for one worker's Kirameki inference slot."""

    def __init__(self, names: _KiramekiSlotNames, *, create: bool = False) -> None:
        self.names = names
        segments: list[SharedMemory] = []
        specs = (
            (names.states, names.max_rows * names.state_dim * 4),
            (names.legal_ids, names.max_legal * 4),
            (names.offsets, (names.max_rows + 1) * 4),
            (names.scores, names.max_legal * 4),
            (names.values, names.max_rows * 4),
        )
        try:
            for seg_name, nbytes in specs:
                segments.append(SharedMemory(name=seg_name, create=create, size=nbytes if create else 0))
        except BaseException:
            for seg in segments:
                seg.close()
                if create:
                    seg.unlink()
            raise
        self.segments = tuple(segments)
        self.states = np.ndarray((names.max_rows, names.state_dim), np.float32, buffer=segments[0].buf)
        self.legal_ids = np.ndarray((names.max_legal,), np.int32, buffer=segments[1].buf)
        self.offsets = np.ndarray((names.max_rows + 1,), np.int32, buffer=segments[2].buf)
        self.scores = np.ndarray((names.max_legal,), np.float32, buffer=segments[3].buf)
        self.values = np.ndarray((names.max_rows,), np.float32, buffer=segments[4].buf)

    def close(self) -> None:
        del self.states, self.legal_ids, self.offsets, self.scores, self.values
        for seg in self.segments:
            seg.close()

    def unlink(self) -> None:
        for seg in self.segments:
            seg.unlink()


def _recv_exact_into(sock: socket.socket, mv: memoryview) -> bool:
    """Read exactly `len(mv)` bytes from `sock`; return False on clean EOF at byte 0."""
    got = 0
    total = len(mv)
    while got < total:
        n = sock.recv_into(mv[got:])
        if n == 0:
            if got == 0:
                return False
            raise EOFError(f"unexpected EOF on Kirameki binary socket ({got}/{total} bytes)")
        got += n
    return True


def _onnx_path_for(settings: KiramekiSettings) -> Path:
    manifest = _manifest(settings.engine_dir)
    model = manifest["models"][settings.level_id]
    return settings.engine_dir / str(model["weights"])


class _AsyncNodeBridge:
    """Lightweight Node process running csplendor.wasm with binary IPC inference."""

    def __init__(
        self,
        settings: KiramekiSettings,
        *,
        node_batch_rows: int,
        on_slot_done: Callable[[int, dict[str, Any]], None],
        on_slot_error: Callable[[int, str], None],
    ) -> None:
        params = _asset_params(settings)
        params["batchRows"] = int(node_batch_rows)
        params["externalInference"] = True
        params["noGpu"] = True
        host = Path(__file__).with_name("kirameki_engine_host.mjs")

        self.parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        child_fd = child_sock.fileno()
        params["inferFd"] = child_fd
        environment = dict(os.environ)
        environment.setdefault("OMP_NUM_THREADS", "1")
        try:
            self._process = subprocess.Popen(
                [
                    settings.node_binary,
                    str(host),
                    json.dumps(
                        {
                            **params,
                            "ortPackageDir": None,
                            "webgpuPackageDir": str(settings.webgpu_package_dir.resolve()),
                            "webgpuAdapter": None,
                        },
                        ensure_ascii=False,
                    ),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                pass_fds=(child_fd,),
                env=environment,
            )
        finally:
            child_sock.close()

        assert self._process.stdin is not None and self._process.stdout is not None
        self._stdin = self._process.stdin
        self._stdout = self._process.stdout
        self._stderr = self._process.stderr
        self._on_slot_done = on_slot_done
        self._on_slot_error = on_slot_error
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._pending: dict[int, queue.Queue[Any]] = {}
        self._rid = 0
        self._stderr_tail = ""
        self._closed = False

        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_reader.start()

        try:
            self.call({"cmd": "init", **params}, timeout=120.0)
            self.call({"cmd": "installBatch"}, timeout=30.0)
        except BaseException:
            self.close()
            raise

    def _read_stdout(self) -> None:
        for line in self._stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            cmd = message.get("cmd")
            if cmd == "slotDone":
                self._on_slot_done(int(message["slot"]), message["result"])
                continue
            if cmd == "slotError":
                self._on_slot_error(int(message["slot"]), str(message.get("message", "slot error")))
                continue
            if cmd not in ("result", "error"):
                continue
            rid = message.get("rid")
            with self._lock:
                ch = self._pending.get(rid)
            if ch is not None:
                ch.put(message)
        with self._lock:
            waiting = tuple(self._pending.values())
            self._pending.clear()
        for ch in waiting:
            ch.put(RuntimeError("Kirameki Node process exited"))
        if not self._closed:
            self._on_slot_error(-1, f"Kirameki Node process exited unexpectedly; stderr: {self._stderr_tail[-1500:]}")

    def _read_stderr(self) -> None:
        assert self._stderr is not None
        for line in self._stderr:
            self._stderr_tail = (self._stderr_tail + line)[-8192:]

    def call(self, payload: dict[str, Any], *, timeout: float = 120.0) -> Any:
        if self._closed:
            raise RuntimeError("Kirameki Node process is closed")
        with self._lock:
            self._rid += 1
            rid = self._rid
            ch: queue.Queue[Any] = queue.Queue(maxsize=1)
            self._pending[rid] = ch
        msg = dict(payload, rid=rid)
        try:
            with self._write_lock:
                self._stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
                self._stdin.flush()
        except BrokenPipeError:
            raise RuntimeError(f"Kirameki Node exited; stderr: {self._stderr_tail[-1500:]}") from None
        try:
            reply = ch.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"Kirameki Node command timed out: {payload.get('cmd')}") from None
        finally:
            with self._lock:
                self._pending.pop(rid, None)
        if isinstance(reply, BaseException):
            raise RuntimeError(f"{reply}; stderr: {self._stderr_tail[-1500:]}")
        if reply.get("cmd") == "error":
            raise RuntimeError(f"Kirameki Node error: {reply.get('message')}")
        return reply.get("result")

    def submit_slots(self, items: list[dict[str, Any]]) -> None:
        if not items or self._closed:
            return
        with self._write_lock:
            self._stdin.write(json.dumps({"cmd": "submitSlots", "items": items}, ensure_ascii=False) + "\n")
            self._stdin.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.parent_sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.parent_sock.close()
        except OSError:
            pass
        try:
            self._process.terminate()
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


@dataclass
class _PoolGame:
    slot: int
    task: _ParallelPairTask
    seat: int
    main_policy: Any
    greedy_policy: Any
    steps: Any = None
    event: DecisionRequest | int | None = None
    job: Any = None
    moves: list = None
    counts: dict = None
    in_node: bool = False
    started: bool = False

    def __post_init__(self) -> None:
        if self.moves is None:
            self.moves = []
        if self.counts is None:
            self.counts = {}

    @property
    def seeds(self) -> tuple[int, int]:
        base = self.task.policy_seed_base + 2 * self.task.pair_id
        return base, base + 1

    def local_stats(self) -> dict[str, int | float]:
        policies = (self.main_policy,) if self.main_policy is self.greedy_policy else (
            self.main_policy, self.greedy_policy
        )
        totals: dict[str, int | float] = {}
        for policy in policies:
            for name, value in policy.stats.to_dict().items():
                totals[name] = totals.get(name, 0) + value
        return totals


def _pool_worker(
    worker_id: int,
    quota: int,
    settings: KiramekiSettings,
    policy_a_spec: Any,
    checkpoint_sha: str,
    identity: dict[str, Any],
    gpu_info: dict[str, Any] | None,
    local_slot_names: tuple[SlotNames, ...],
    kirameki_slot_names: tuple[_KiramekiSlotNames, ...],
    local_microbatch: int,
    candidate_buckets: tuple[int, ...],
    width_limit: int,
    tasks_q: Any,
    ready_q: Any,
    local_reply_q: Any,
    kirameki_reply_q: Any,
    parent_pid: int,
) -> None:
    _watch_owner(parent_pid)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    attached_local = [_Slot(names) for names in local_slot_names]
    attached_kirameki = [_KiramekiSlot(names) for names in kirameki_slot_names]
    catalog = _default_catalog()
    native_cat = _native_catalog(catalog)
    remote_eval = _RemoteEvaluator()

    wakeup = threading.Event()
    node_events: queue.Queue[tuple[str, int, Any]] = queue.Queue()
    local_events: queue.Queue[Any] = queue.Queue()
    relay_error: list[BaseException] = []
    stop_flag = threading.Event()

    def on_slot_done(slot: int, result: dict[str, Any]) -> None:
        node_events.put(("done", slot, result))
        wakeup.set()

    def on_slot_error(slot: int, message: str) -> None:
        node_events.put(("error", slot, message))
        wakeup.set()

    node_batch_rows = kirameki_slot_names[0].max_rows
    bridge: _AsyncNodeBridge | None = None

    # Relay threads for Kirameki binary IPC <-> /dev/shm <-> GPU owner
    free_kslots: queue.Queue[int] = queue.Queue()
    for idx in range(len(attached_kirameki)):
        free_kslots.put(idx)
    k_inflight: dict[int, tuple[int, int, int, int]] = {}  # kslot -> (kgen, req_id, rows, total_legal)
    k_lock = threading.Lock()
    k_gens = [0] * len(attached_kirameki)

    def kirameki_rx_loop(sock: socket.socket) -> None:
        hdr_buf = bytearray(_REQ_HDR.size)
        hdr_mv = memoryview(hdr_buf)
        try:
            while not stop_flag.is_set():
                if not _recv_exact_into(sock, hdr_mv):
                    return
                magic, req_id, mode, rows, state_dim, total_legal = _REQ_HDR.unpack(hdr_buf)
                if magic != _REQ_MAGIC:
                    raise RuntimeError(f"bad Kirameki request magic 0x{magic:x}")
                kslot = free_kslots.get()
                if stop_flag.is_set():
                    return
                shm = attached_kirameki[kslot]
                if rows > shm.names.max_rows or state_dim != shm.names.state_dim or total_legal > shm.names.max_legal:
                    raise RuntimeError(
                        f"Kirameki request ({rows}x{state_dim}, legal={total_legal}) exceeds slot "
                        f"({shm.names.max_rows}x{shm.names.state_dim}, legal={shm.names.max_legal})"
                    )
                if not _recv_exact_into(sock, memoryview(shm.states[:rows]).cast("B")):
                    raise EOFError("EOF reading features")
                if total_legal > 0 and not _recv_exact_into(sock, memoryview(shm.legal_ids[:total_legal]).cast("B")):
                    raise EOFError("EOF reading legal_ids")
                if not _recv_exact_into(sock, memoryview(shm.offsets[: rows + 1]).cast("B")):
                    raise EOFError("EOF reading offsets")
                with k_lock:
                    k_gens[kslot] += 1
                    kgen = k_gens[kslot]
                    k_inflight[kslot] = (kgen, req_id, rows, total_legal)
                ready_q.put(("kbatch", (worker_id, kslot, kgen, rows, total_legal, mode)), timeout=60)
        except BaseException as exc:
            if not stop_flag.is_set():
                relay_error.append(exc)
                wakeup.set()

    def kirameki_tx_loop(sock: socket.socket) -> None:
        try:
            while not stop_flag.is_set():
                try:
                    msg = kirameki_reply_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if msg is None:
                    return
                if msg[0] == "abort":
                    raise RuntimeError(f"GPU owner aborted: {msg[1]}")
                _, kslot, kgen = msg
                with k_lock:
                    expected = k_inflight.pop(kslot, None)
                if expected is None or expected[0] != kgen:
                    raise RuntimeError(f"stale Kirameki reply slot={kslot} gen={kgen}")
                _, req_id, rows, total_legal = expected
                shm = attached_kirameki[kslot]
                hdr = _REP_HDR.pack(_REP_MAGIC, req_id, 0, rows, total_legal)
                sock.sendall(hdr)
                if total_legal > 0:
                    sock.sendall(memoryview(shm.scores[:total_legal]).cast("B"))
                if rows > 0:
                    sock.sendall(memoryview(shm.values[:rows]).cast("B"))
                free_kslots.put(kslot)
        except BaseException as exc:
            if not stop_flag.is_set():
                relay_error.append(exc)
                wakeup.set()

    def local_reply_forwarder() -> None:
        try:
            while not stop_flag.is_set():
                try:
                    msg = local_reply_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if msg is None:
                    return
                local_events.put(msg)
                wakeup.set()
        except BaseException as exc:
            if not stop_flag.is_set():
                relay_error.append(exc)
                wakeup.set()

    def make_local_policies(seed: int) -> tuple[Any, Any]:
        greedy = NativeGreedyPolicy(
            None,
            evaluator=remote_eval,
            catalog=catalog,
            device="cpu",
            model_version=checkpoint_sha,
        )
        if policy_a_spec.kind == "greedy_checkpoint":
            return greedy, greedy
        search = dict(policy_a_spec.search_config)
        search["seed"] = int(search.get("seed", 0)) ^ seed
        cls = (
            NativeChancePUCTSearchPolicy
            if policy_a_spec.search_backend == "native_chance"
            else NativePUCTSearchPolicy
        )
        kwargs = (
            {}
            if policy_a_spec.chance_widening is None
            else {"chance_widening": ChanceWideningConfig(**policy_a_spec.chance_widening)}
        )
        main = cls(
            None,
            config=MCTSConfig(**search),
            evaluator=remote_eval,
            catalog=catalog,
            device="cpu",
            model_version=checkpoint_sha,
            **kwargs,
        )
        return main, greedy

    expected_a_sims = (
        0 if policy_a_spec.kind == "greedy_checkpoint"
        else int((policy_a_spec.search_config or {}).get("simulations", 0))
    )
    expected_b_sims = settings.effective_simulations()

    try:
        bridge = _AsyncNodeBridge(
            settings,
            node_batch_rows=node_batch_rows,
            on_slot_done=on_slot_done,
            on_slot_error=on_slot_error,
        )
        rx_thread = threading.Thread(target=kirameki_rx_loop, args=(bridge.parent_sock,), daemon=True)
        tx_thread = threading.Thread(target=kirameki_tx_loop, args=(bridge.parent_sock,), daemon=True)
        lr_thread = threading.Thread(target=local_reply_forwarder, daemon=True)
        rx_thread.start()
        tx_thread.start()
        lr_thread.start()

        free_game_slots = list(range(quota))
        active: dict[int, _PoolGame] = {}
        local_outstanding: dict[int, tuple[int, Any, list[Any], list[Any]]] = {}
        local_gens = [0] * len(attached_local)
        local_buffers: dict[tuple[int, bool, int], Any] = {}
        kind_turn = 0
        exhausted = False
        to_node: list[dict[str, Any]] = []

        def finish_game(game: _PoolGame, match: Any, meta: dict[str, Any]) -> None:
            own = game.local_stats()
            other = game.counts
            if match.status == RunStatus.NATURAL_TERMINAL:
                if other["decisions"] != meta["kirameki_decisions"]:
                    raise RuntimeError("site decision count mismatch")
                if other["simulations"] != expected_b_sims * other["search_decisions"]:
                    raise RuntimeError("site simulation count mismatch")
                if (
                    own["simulations"] != own["searchable_decisions"] * expected_a_sims
                    or own["searchable_decisions"] > match.completed_turns[0]
                    or other["search_decisions"] > match.completed_turns[1]
                ):
                    raise RuntimeError("per-turn simulation budget mismatch")
            meta.update(mode=settings.mode, engine_identity=identity, actual=other)
            if gpu_info is not None:
                meta["inference_device"] = gpu_info
            record = _game_log_record(match, own, other)
            record["kirameki"] = meta
            if match.status != RunStatus.NATURAL_TERMINAL:
                raise RuntimeError(f"Kirameki pair {game.task.pair_id} failed: {match.error_detail}")
            lean_match = replace(match, replay=None)
            ready_q.put(
                ("game_done", worker_id, game.task.pair_id, game.seat, lean_match, record, own, other),
                timeout=60,
            )
            del active[game.slot]
            free_game_slots.append(game.slot)

        def drive_game_after_event(game: _PoolGame) -> None:
            while True:
                ev = game.event
                if isinstance(ev, DecisionRequest):
                    policy = (
                        game.main_policy
                        if ev.observation.phase is DecisionPhase.MAIN_ACTION
                        else game.greedy_policy
                    )
                    if len(ev.legal_actions) == 1:
                        policy.stats.decisions += 1
                        policy.stats.single_candidate_decisions += 1
                        try:
                            game.event = game.steps.send(ev.legal_actions[0])
                        except StopIteration as done:
                            finish_game(game, *done.value)
                            return
                        continue
                    game.job = policy.start_job(ev, add_root_noise=False, temperature=0.0)
                    if game.job.done:
                        chosen = ev.legal_actions[game.job.result.chosen_candidate_index]
                        game.job = None
                        try:
                            game.event = game.steps.send(chosen)
                        except StopIteration as done:
                            finish_game(game, *done.value)
                            return
                        continue
                    return
                # Event is None (AI turn) or int (human action index) -> submit to Node
                game.in_node = True
                if ev is None:
                    to_node.append({"slot": game.slot})
                else:
                    to_node.append({"slot": game.slot, "index": int(ev)})
                return

        def publish_local(lslot: int) -> bool:
            nonlocal kind_turn
            for state_only in ((kind_turn % 2) == 1, (kind_turn % 2) == 0):
                jobs = [
                    g.job for g in active.values()
                    if g.job is not None and g.job.pending_rows(state_only)
                ]
                if not jobs:
                    continue
                kind_turn += 1
                actual_width = 1 if state_only else max(job.pending_width(False) for job in jobs)
                if actual_width > width_limit:
                    raise ValueError(
                        f"candidate width {actual_width} exceeds shared_candidate_width={width_limit}"
                    )
                width = (
                    actual_width if state_only else
                    next((b for b in candidate_buckets if actual_width <= b), width_limit)
                )
                key = (lslot, state_only, width)
                batch = local_buffers.get(key)
                if batch is None:
                    batch = _extension().NativeBatch(
                        native_cat, state_only, local_microbatch, width,
                        attached_local[lslot].floats, attached_local[lslot].masks,
                    )
                    local_buffers[key] = batch
                roots = [j for j in jobs if j.root_pending()]
                used_jobs = []
                for job in jobs:
                    if batch.fill(job.core):
                        used_jobs.append(job)
                    if batch.row_count() == local_microbatch:
                        break
                rows = batch.row_count()
                if not rows:
                    continue
                roots = [j for j in used_jobs if j in roots]
                local_gens[lslot] += 1
                gen = local_gens[lslot]
                local_outstanding[lslot] = (gen, batch, roots, used_jobs)
                desc = (worker_id, lslot, gen, rows, "value" if state_only else "policy", width)
                ready_q.put(("lbatch", desc), timeout=60)
                return True
            return False

        ready_q.put(("hello", worker_id))

        while True:
            if relay_error:
                raise relay_error[0]

            progressed = False

            # 1. Refill free game slots from task queue
            while free_game_slots and not exhausted:
                try:
                    item = tasks_q.get_nowait() if active else tasks_q.get(timeout=0.01)
                except queue.Empty:
                    break
                if item is None:
                    exhausted = True
                    break
                task, seat = item
                slot = free_game_slots.pop()
                seed = task.policy_seed_base + 2 * task.pair_id
                main_pol, greedy_pol = make_local_policies(seed)
                game = _PoolGame(slot=slot, task=task, seat=seat, main_policy=main_pol, greedy_policy=greedy_pol)
                game.in_node = True
                active[slot] = game
                to_node.append({"slot": slot, "seed": task.game_seed, "seat": seat})
                progressed = True

            # 2. Drain completed Node slot steps
            while True:
                try:
                    ekind, slot, payload = node_events.get_nowait()
                except queue.Empty:
                    break
                progressed = True
                if ekind == "error":
                    raise RuntimeError(f"Kirameki Node slot {slot} error: {payload}")
                game = active[slot]
                game.in_node = False
                game.counts = payload.pop("counts")
                game.moves.extend(payload["moves"])
                payload["moves"] = game.moves
                try:
                    if not game.started:
                        game.started = True
                        task = game.task
                        game.steps = _game_steps(
                            pair_id=task.pair_id,
                            game_in_pair=game.seat,
                            game_seed=task.game_seed,
                            policy_seeds=game.seeds,
                            policy_names=(task.policy_a.name, task.policy_b.name),
                            local_id=0,
                            kirameki=settings,
                            catalog=catalog,
                            payload=payload,
                            failure_dir=Path(task.failure_dir) / f"pair-{task.pair_id:06d}-game-{game.seat}",
                            max_completed_turns=task.max_completed_turns,
                        )
                        game.event = next(game.steps)
                    else:
                        game.event = game.steps.send(payload)
                except StopIteration as done:
                    finish_game(game, *done.value)
                    continue
                drive_game_after_event(game)

            # 3. Drain completed local GPU replies
            while True:
                try:
                    msg = local_events.get_nowait()
                except queue.Empty:
                    break
                progressed = True
                if msg[0] == "abort":
                    raise RuntimeError(f"GPU owner aborted: {msg[1]}")
                _, lslot, lgen = msg
                current = local_outstanding.pop(lslot, None)
                if current is None or current[0] != lgen:
                    raise RuntimeError(f"stale local reply worker={worker_id} slot={lslot} gen={lgen}")
                _, batch, roots, used_jobs = current
                rows, width = batch.row_count(), batch.padded_width()
                if batch.is_state_only():
                    batch.submit(None, attached_local[lslot].results[:rows])
                else:
                    batch.submit_fused(attached_local[lslot].results[: rows * (width + 1)].reshape(rows, width + 1))
                for job in roots:
                    job.initialize_worlds()
                for job in used_jobs:
                    job.collect_if_done()
                # Advance any games whose local search job just finished
                for game in tuple(active.values()):
                    if game.job is not None and game.job.done:
                        ev = game.event
                        assert isinstance(ev, DecisionRequest)
                        chosen: Action = ev.legal_actions[game.job.result.chosen_candidate_index]
                        game.job = None
                        try:
                            game.event = game.steps.send(chosen)
                        except StopIteration as done:
                            finish_game(game, *done.value)
                            continue
                        drive_game_after_event(game)

            # 4. Flush pending Node commands immediately (non-blocking)
            if to_node:
                bridge.submit_slots(to_node)
                to_node.clear()
                progressed = True

            # 5. Publish pending local search batches to GPU owner
            for lslot in range(len(attached_local)):
                if lslot not in local_outstanding:
                    if publish_local(lslot):
                        progressed = True

            # 6. Check completion
            if exhausted and not active and not local_outstanding:
                break

            if not progressed:
                wakeup.wait(timeout=0.02)
                wakeup.clear()

        node_stats = bridge.call({"cmd": "getBatchStats"}, timeout=10.0)
        stop_flag.set()
        ready_q.put(("done", worker_id, node_stats), timeout=30)
    except BaseException as error:
        stop_flag.set()
        try:
            ready_q.put(("error", worker_id, repr(error), traceback.format_exc()), timeout=10)
        except Exception:
            pass
    finally:
        stop_flag.set()
        if bridge is not None:
            bridge.close()
        for shm in attached_local:
            shm.close()
        for shm in attached_kirameki:
            shm.close()


def evaluate_kirameki_pool(
    config: Any,
    settings: KiramekiSettings,
    tasks: Sequence[_ParallelPairTask],
    on_pair: Callable[[ParallelPairResult], None] | None,
) -> dict[str, Any]:
    """Run paired Kirameki matches using one GPU owner and N CPU/Node workers."""
    started = time.perf_counter()
    total_games = 2 * len(tasks)
    if total_games == 0:
        return {"backend": f"kirameki_pool_{settings.backend}", "pairs": 0}

    device = config.device
    use_cuda = str(device).startswith("cuda")
    if settings.backend == "torch_cuda" and not use_cuda:
        raise ValueError("kirameki backend=torch_cuda requires top-level device=cuda")

    active_total = min(settings.active_games, total_games)
    worker_count = max(1, min(settings.pool_workers, active_total))
    quotas = [active_total // worker_count + (i < active_total % worker_count) for i in range(worker_count)]

    # Local policy_a inference configuration
    policy_a = config.policy_a
    if policy_a.kind != "greedy_checkpoint" and (
        policy_a.kind != "mcts_checkpoint" or policy_a.search_backend not in ("native", "native_chance")
    ):
        raise ValueError("kirameki pool requires policy_a to be greedy_checkpoint or native/native_chance mcts_checkpoint")

    inf_dict = dict(policy_a.inference or {})
    if use_cuda and not inf_dict and policy_a.kind == "mcts_checkpoint":
        inf_dict = {
            "mode": "compiled",
            "compile_mode": "native-cudagraph",
            "batch_buckets": [64, 128, 256, 500],
            "candidate_buckets": [32, 48, 64],
            "compile_failure_policy": "fail_fast",
            "precision": "float32",
            "native_transport": "reused",
        }
    local_inf_cfg = InferenceConfig(**inf_dict) if inf_dict else InferenceConfig()
    candidate_buckets = (
        tuple(local_inf_cfg.candidate_buckets)
        if local_inf_cfg.mode == "compiled"
        else (16, 32, 48, 64)
    )
    compiled_width = candidate_buckets[-1]
    width_limit = max(256, compiled_width)
    local_max_batch = max(
        settings.local_max_batch_size,
        local_inf_cfg.batch_buckets[-1] if local_inf_cfg.batch_buckets else 0,
    )
    local_microbatch = min(settings.local_microbatch, max(16, max(quotas) * 2))
    local_slots_per_worker = 2

    kirameki_max_batch = max(settings.inference_batch_size, 32)
    per_worker_k_rows = max(
        64,
        min(
            kirameki_max_batch,
            max(quotas) * int(settings.effective_tuning().get(settings.level_id, {}).get("leafBatch", settings.preset["leaf_batch_size"])),
        ),
    )
    k_slots_per_worker = 2
    max_wait_sec = max(0.0, settings.max_batch_wait_ms / 1000.0)

    # Load BOTH models in the single GPU owner process before spawning workers?
    # Spawn workers BEFORE initializing CUDA in owner so children inherit clean state!
    checkpoint_path = Path(policy_a.checkpoint)
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    identity = engine_identity(settings)
    onnx_path = _onnx_path_for(settings)

    gpu_info: dict[str, Any] | None = None
    if use_cuda and torch.cuda.is_available():
        gpu_info = {
            "backend": settings.backend,
            "device": torch.cuda.get_device_name(torch.device(device)),
            "torch_version": torch.__version__,
            "kirameki_compile_mode": settings.kirameki_compile_mode,
            "kirameki_precision": settings.kirameki_precision,
        }

    ctx = mp.get_context("spawn")
    tasks_q = ctx.Queue()
    ready_q = ctx.Queue(maxsize=worker_count * 16)
    local_reply_qs = [ctx.Queue(maxsize=local_slots_per_worker * 4) for _ in range(worker_count)]
    kirameki_reply_qs = [ctx.Queue(maxsize=k_slots_per_worker * 4) for _ in range(worker_count)]

    native = _extension()
    native_cat = _native_catalog(_default_catalog())
    policy_probe = native.NativeBatch(native_cat, False, 1, width_limit)
    float_stride = policy_probe.float_stride()
    mask_stride = policy_probe.mask_stride()
    float_count = local_microbatch * float_stride
    mask_count = local_microbatch * mask_stride
    result_count = local_microbatch * (width_limit + 1)

    created_local: list[_Slot] = []
    local_slot_names: list[tuple[SlotNames, ...]] = []
    created_kirameki: list[_KiramekiSlot] = []
    kirameki_slot_names: list[tuple[_KiramekiSlotNames, ...]] = []
    processes: list[Any] = []

    log_dir = Path(tasks[0].game_log_dir)
    pair_writer = _PairLogWriter(log_dir)

    try:
        # Allocate /dev/shm slots
        pid = os.getpid()
        for wid in range(worker_count):
            lnames = []
            for s in range(local_slots_per_worker):
                prefix = f"kpl_{pid}_{wid}_{s}"
                sn = SlotNames(prefix + "_f", prefix + "_m", prefix + "_r", float_count, mask_count, result_count)
                created_local.append(_Slot(sn, create=True))
                lnames.append(sn)
            local_slot_names.append(tuple(lnames))

            knames = []
            for s in range(k_slots_per_worker):
                prefix = f"kpk_{pid}_{wid}_{s}"
                ksn = _KiramekiSlotNames(
                    prefix + "_s", prefix + "_l", prefix + "_o", prefix + "_p", prefix + "_v",
                    max_rows=per_worker_k_rows,
                    state_dim=_KIRAMEKI_STATE_DIM,
                    max_legal=per_worker_k_rows * _MAX_LEGAL_PER_ROW,
                )
                created_kirameki.append(_KiramekiSlot(ksn, create=True))
                knames.append(ksn)
            kirameki_slot_names.append(tuple(knames))

        # Pre-seed initial game wave; pair seat 0 and seat 1 together for fast pair completion
        all_game_items = [(task, seat) for task in tasks for seat in (0, 1)]
        unassigned = iter(all_game_items)
        for _ in range(active_total):
            tasks_q.put(next(unassigned))
        all_assigned = active_total == len(all_game_items)
        if all_assigned:
            for _ in range(worker_count):
                tasks_q.put(None)

        # Spawn CPU/Node workers before initializing CUDA in owner
        thread_vars = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        prev_threads = {k: os.environ.get(k) for k in thread_vars}
        try:
            for k in thread_vars:
                os.environ[k] = "1"
            for wid in range(worker_count):
                proc = ctx.Process(
                    target=_pool_worker,
                    args=(
                        wid, quotas[wid], settings, policy_a, checkpoint_sha, identity, gpu_info,
                        local_slot_names[wid], kirameki_slot_names[wid],
                        local_microbatch, candidate_buckets, width_limit,
                        tasks_q, ready_q, local_reply_qs[wid], kirameki_reply_qs[wid], pid,
                    ),
                    name=f"kirameki-worker-{wid}",
                )
                proc.start()
                processes.append(proc)
        finally:
            for k, prev in prev_threads.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev

        # Initialize BOTH models on the single GPU owner
        torch.set_num_threads(1)
        local_model = load_frozen_actor_critic_checkpoint(checkpoint_path, device=device)
        local_eval = FrozenSearchInference(local_model, device=device, config=local_inf_cfg)

        k_buckets = settings.kirameki_batch_buckets
        if not k_buckets:
            k_buckets = tuple(b for b in (32, 64, 128, 256, 512, 1024) if b <= kirameki_max_batch)
            if not k_buckets or k_buckets[-1] < kirameki_max_batch:
                k_buckets = (*k_buckets, kirameki_max_batch)
        k_compile = settings.kirameki_compile_mode if use_cuda else None
        kirameki_eval = KiramekiTorchEvaluator(
            onnx_path,
            device=device,
            state_dim=_KIRAMEKI_STATE_DIM,
            batch_buckets=k_buckets,
            compile_mode=k_compile,
            precision=settings.kirameki_precision,
        )

        # Warm up Kirameki buckets upfront so graphs are ready as soon as workers connect
        k_warmup_seconds = kirameki_eval.warmup() if use_cuda else 0.0
        l_warmup_seconds = (
            local_eval.warmup_native(candidate_buckets)
            if (use_cuda and local_inf_cfg.mode == "compiled")
            else 0.0
        )

        # Transfer cache for local native batches (exact same layout as multiworker_gpu)
        gather_rows = native.gather_packed_rows
        copy_results = native.dispatch_packed_rows
        local_transfers: dict[tuple[bool, int], tuple[Any, dict[str, Any], int, int, int, int, int]] = {}

        def get_local_transfer(state_only: bool, bucket: int) -> tuple[Any, dict[str, Any], int, int, int, int, int]:
            key = (state_only, bucket)
            entry = local_transfers.get(key)
            if entry is None:
                probe = native.NativeBatch(native_cat, state_only, 1, bucket or 1)
                layout = probe.packed()
                f_stride, m_stride = probe.float_stride(), probe.mask_stride()
                base_float, base_mask, action_dim = f_stride, m_stride, 0
                if bucket:
                    base_float, cand_elems = next(
                        (offset, count) for name, offset, count, _ in layout["float_fields"]
                        if name == "candidate_features"
                    )
                    base_mask = next(
                        offset for name, offset, _, _ in layout["mask_fields"]
                        if name == "candidate_mask"
                    )
                    action_dim = cand_elems // bucket
                transfer = local_eval.new_native_transfer(
                    state_only=state_only,
                    capacity=local_max_batch,
                    width=bucket or 1,
                    float_stride=f_stride,
                    mask_stride=m_stride,
                )
                entry = (transfer, layout, f_stride, m_stride, base_float, base_mask, action_dim)
                local_transfers[key] = entry
            return entry

        # Owner queues
        l_pending: list[dict[str, Any]] = []
        k_pending: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
        l_deadline: float | None = None
        k_deadlines: dict[int, float | None] = {0: None, 1: None}

        active_workers = set(range(worker_count))
        pairs_buf: dict[int, dict[int, tuple[Any, dict[str, Any], dict, dict]]] = defaultdict(dict)
        completed_games = 0
        local_gpu_seconds = 0.0
        site_gpu_seconds = 0.0
        local_batches_owner = 0
        local_rows_owner = 0
        local_max_rows_owner = 0
        node_worker_stats: list[dict[str, Any]] = []

        def accept_event(event: Any) -> None:
            nonlocal l_deadline, completed_games, all_assigned
            kind = event[0]
            if kind == "hello":
                return
            if kind == "lbatch":
                if not l_pending:
                    l_deadline = time.perf_counter() + max_wait_sec
                l_pending.append({"desc": event[1], "offset": 0})
            elif kind == "kbatch":
                desc = event[1]
                mode = desc[5]
                if not k_pending[mode]:
                    k_deadlines[mode] = time.perf_counter() + max_wait_sec
                k_pending[mode].append({"desc": desc})
            elif kind == "game_done":
                _, wid, pair_id, seat, match, record, own, other = event
                completed_games += 1
                if not all_assigned:
                    try:
                        tasks_q.put(next(unassigned))
                    except StopIteration:
                        all_assigned = True
                        for _ in range(worker_count):
                            tasks_q.put(None)
                pairs_buf[pair_id][seat] = (match, record, own, other)
                if len(pairs_buf[pair_id]) == 2:
                    pair = pairs_buf.pop(pair_id)
                    records = (pair[0][1], pair[1][1])
                    pair_writer.submit(pair_id, records)
                    totals: list[dict[str, int | float]] = [{}, {}]
                    for _, _, a_s, b_s in pair.values():
                        _sum_numeric_stats(totals[0], a_s)
                        _sum_numeric_stats(totals[1], b_s)
                    if on_pair is not None:
                        on_pair(ParallelPairResult(
                            (pair[0][0], pair[1][0]), *totals, records=records,
                        ))
            elif kind == "done":
                _, wid, nstats = event
                active_workers.discard(wid)
                if nstats is not None:
                    node_worker_stats.append(nstats)
            elif kind == "error":
                _, wid, err_repr, tb = event
                raise RuntimeError(f"Kirameki pool worker {wid} failed: {err_repr}\n{tb}")

        def run_local_batch() -> None:
            nonlocal l_deadline, local_gpu_seconds, local_batches_owner, local_rows_owner, local_max_rows_owner
            if not l_pending:
                return
            t0 = time.perf_counter()
            first = l_pending[0]["desc"]
            target_kind = first[4]
            target_wide = target_kind == "policy" and first[5] > compiled_width
            state_only = target_kind == "value"

            selected_indices: list[int] = []
            parts = []
            used = 0
            max_w = 1
            for idx, entry in enumerate(l_pending):
                wid, lslot, lgen, rows, kind, width = entry["desc"]
                is_wide = kind == "policy" and width > compiled_width
                if kind != target_kind or is_wide != target_wide:
                    continue
                rem = rows - entry["offset"]
                take = min(rem, local_max_batch - used)
                if take <= 0:
                    break
                parts.append((entry, wid, lslot, lgen, entry["offset"], used, take, width))
                entry["offset"] += take
                used += take
                if not state_only:
                    max_w = max(max_w, width)
                if entry["offset"] == rows:
                    selected_indices.append(idx)
                if used == local_max_batch:
                    break

            for idx in reversed(selected_indices):
                l_pending.pop(idx)
            l_deadline = (time.perf_counter() + max_wait_sec) if l_pending else None

            bucket = 0 if state_only else (
                next((b for b in candidate_buckets if max_w <= b), width_limit)
                if not target_wide else max_w
            )
            transfer, layout, f_stride, m_stride, base_float, base_mask, action_dim = get_local_transfer(state_only, bucket)
            for _, wid, lslot, _, src_off, dst_off, take, src_w in parts:
                shm = created_local[wid * local_slots_per_worker + lslot]
                eff_w = 0 if state_only else src_w
                src_f_stride = base_float + eff_w * action_dim
                src_m_stride = base_mask + eff_w
                gather_rows(
                    shm.floats, shm.masks, transfer.float_staging, transfer.mask_staging,
                    src_off, dst_off, take, src_f_stride, src_m_stride, f_stride, m_stride,
                )
            sink = _OutputSink(used, layout)
            handle = transfer.begin_value_only(sink) if state_only else transfer.begin_policy_value(sink)
            handle.finish()
            output = sink.output
            assert output is not None

            for entry, wid, lslot, lgen, src_off, dst_off, take, src_w in parts:
                shm = created_local[wid * local_slots_per_worker + lslot]
                eff_w = 0 if state_only else src_w
                bad = copy_results(output, shm.results, dst_off, src_off, take, bucket, eff_w)
                if bad >= 0:
                    raise ValueError(f"non-finite local output at row {bad}")
                if entry["offset"] == entry["desc"][3]:
                    local_reply_qs[wid].put(("lreply", lslot, lgen))

            now_after = time.perf_counter()
            local_gpu_seconds += now_after - t0
            local_batches_owner += 1
            local_rows_owner += used
            local_max_rows_owner = max(local_max_rows_owner, used)
            for m in (0, 1):
                if k_deadlines[m] is not None and k_deadlines[m] < now_after + max_wait_sec * 0.5:
                    k_deadlines[m] = now_after + max_wait_sec * 0.5

        # Reusable staging arrays for Kirameki batch coalescing (zero per-batch allocs)
        k_legal_buf = np.empty((kirameki_max_batch * _MAX_LEGAL_PER_ROW,), dtype=np.int32)
        k_offsets_buf = np.empty((kirameki_max_batch + 1,), dtype=np.int32)
        k_states_fallback = np.empty((kirameki_max_batch, _KIRAMEKI_STATE_DIM), dtype=np.float32)

        def run_kirameki_batch(mode: int) -> None:
            nonlocal site_gpu_seconds, l_deadline
            q = k_pending[mode]
            if not q:
                return
            t0 = time.perf_counter()
            chosen = []
            total_rows = 0
            total_legal = 0
            while q and (not chosen or total_rows + q[0]["desc"][3] <= kirameki_max_batch):
                item = q.pop(0)
                chosen.append(item)
                total_rows += item["desc"][3]
                total_legal += item["desc"][4]
            k_deadlines[mode] = (time.perf_counter() + max_wait_sec) if q else None

            if len(chosen) == 1:
                wid, kslot, kgen, rows, legals, _ = chosen[0]["desc"]
                shm = created_kirameki[wid * k_slots_per_worker + kslot]
                scores, values = kirameki_eval.evaluate_legal(
                    shm.states[:rows], shm.legal_ids[:legals], shm.offsets[: rows + 1],
                    return_logits=(mode == 1),
                )
                if legals > 0:
                    shm.scores[:legals] = scores
                shm.values[:rows] = values
                kirameki_reply_qs[wid].put(("kreply", kslot, kgen))
            else:
                staged = (
                    kirameki_eval.host_state_numpy is not None
                    and total_rows <= kirameki_eval.max_staged_rows
                )
                states_dst = kirameki_eval.host_state_numpy if staged else k_states_fallback
                k_offsets_buf[0] = 0
                r_cur = 0
                l_cur = 0
                slices = []
                for item in chosen:
                    wid, kslot, kgen, rows, legals, _ = item["desc"]
                    shm = created_kirameki[wid * k_slots_per_worker + kslot]
                    states_dst[r_cur : r_cur + rows] = shm.states[:rows]
                    if legals > 0:
                        k_legal_buf[l_cur : l_cur + legals] = shm.legal_ids[:legals]
                    k_offsets_buf[r_cur + 1 : r_cur + rows + 1] = shm.offsets[1 : rows + 1] + l_cur
                    slices.append((wid, kslot, kgen, shm, r_cur, rows, l_cur, legals))
                    r_cur += rows
                    l_cur += legals

                if staged:
                    scores, values = kirameki_eval.evaluate_legal_staged(
                        total_rows, k_legal_buf[:total_legal], k_offsets_buf[: total_rows + 1],
                        return_logits=(mode == 1),
                    )
                else:
                    scores, values = kirameki_eval.evaluate_legal(
                        states_dst[:total_rows], k_legal_buf[:total_legal], k_offsets_buf[: total_rows + 1],
                        return_logits=(mode == 1),
                    )
                for wid, kslot, kgen, shm, r_cur, rows, l_cur, legals in slices:
                    if legals > 0:
                        shm.scores[:legals] = scores[l_cur : l_cur + legals]
                    shm.values[:rows] = values[r_cur : r_cur + rows]
                    kirameki_reply_qs[wid].put(("kreply", kslot, kgen))
            now_after = time.perf_counter()
            site_gpu_seconds += now_after - t0
            # Avoid letting our GPU call prematurely expire the other model's coalesce window
            if l_deadline is not None and l_deadline < now_after + max_wait_sec * 0.5:
                l_deadline = now_after + max_wait_sec * 0.5

        def drain_ready_nowait() -> bool:
            got = False
            while True:
                try:
                    ev = ready_q.get_nowait()
                except queue.Empty:
                    return got
                accept_event(ev)
                got = True

        # Main owner event loop
        while active_workers or l_pending or k_pending[0] or k_pending[1]:
            drain_ready_nowait()
            now = time.perf_counter()
            fired = False

            # Check Kirameki queues (search=0, greedy=1)
            for mode in (0, 1):
                q = k_pending[mode]
                if not q:
                    continue
                q_rows = sum(item["desc"][3] for item in q)
                q_workers = len({item["desc"][0] for item in q})
                if (
                    q_rows >= kirameki_max_batch
                    or not active_workers
                    or q_workers >= len(active_workers)
                    or (k_deadlines[mode] is not None and now >= k_deadlines[mode])
                ):
                    run_kirameki_batch(mode)
                    fired = True

            # Check Local queue
            if l_pending:
                first_kind = l_pending[0]["desc"][4]
                first_wide = first_kind == "policy" and l_pending[0]["desc"][5] > compiled_width
                l_rows = sum(
                    item["desc"][3] - item["offset"]
                    for item in l_pending
                    if item["desc"][4] == first_kind
                    and (item["desc"][4] == "policy" and item["desc"][5] > compiled_width) == first_wide
                )
                l_workers = len({item["desc"][0] for item in l_pending})
                if (
                    l_rows >= local_max_batch
                    or not active_workers
                    or l_workers >= len(active_workers)
                    or (l_deadline is not None and now >= l_deadline)
                ):
                    run_local_batch()
                    fired = True

            if fired:
                continue

            if not active_workers:
                break

            # Compute next wake deadline
            deadlines = [d for d in (l_deadline, k_deadlines[0], k_deadlines[1]) if d is not None]
            timeout = max(0.0002, min(deadlines) - time.perf_counter()) if deadlines else 0.05
            try:
                ev = ready_q.get(timeout=timeout)
                accept_event(ev)
            except queue.Empty:
                # Check for crashed workers
                for wid in tuple(active_workers):
                    if not processes[wid].is_alive() and processes[wid].exitcode not in (None, 0):
                        raise RuntimeError(
                            f"Kirameki pool worker {wid} died with exit code {processes[wid].exitcode}"
                        )

        # Cleanly signal worker reply threads to stop and join workers
        for wid in range(worker_count):
            local_reply_qs[wid].put(None)
            kirameki_reply_qs[wid].put(None)
        for proc in processes:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)

        pair_writer.close(raise_errors=True)

        return {
            "backend": f"kirameki_pool_{settings.backend}",
            "mode": settings.mode,
            "local_device": str(device),
            "pool_workers": worker_count,
            "active_games": active_total,
            "pairs": len(tasks),
            "wall_seconds": time.perf_counter() - started,
            "local_warmup_seconds": l_warmup_seconds,
            "site_warmup_seconds": k_warmup_seconds,
            "local_seconds": local_gpu_seconds,
            "site_seconds": site_gpu_seconds,
            "local_batches": local_batches_owner,
            "local_requests": local_rows_owner,
            "local_max_rows": local_max_rows_owner,
            "local_inference": {
                "batches": local_eval.stats.batches,
                "rows": local_eval.stats.positions,
            },
            "site_inference": kirameki_eval.stats.to_dict(),
            "node_ipc_batches": sum(s.get("batches", 0) for s in node_worker_stats),
        }
    except BaseException:
        for wid in range(worker_count):
            try:
                local_reply_qs[wid].put_nowait(("abort", "owner failed"))
            except Exception:
                pass
            try:
                kirameki_reply_qs[wid].put_nowait(("abort", "owner failed"))
            except Exception:
                pass
        for proc in processes:
            try:
                if proc.is_alive():
                    proc.terminate()
            except OSError:
                pass
        for proc in processes:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.kill()
                proc.join()
        pair_writer.close(raise_errors=False)
        raise
    finally:
        for shm in created_local:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        for shm in created_kirameki:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
