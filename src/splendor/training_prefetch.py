"""Ordered CPU batch preparation over one immutable anonymous shared arena.

Workers use spawn and read-only mappings of a Linux memfd. Compact payloads live
in the shared mapping; workers receive small array descriptors and keep bounded
local metadata caches. They never own a replay LRU or sample a random position.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
from itertools import cycle, islice
import mmap
import multiprocessing as mp
import os
import pickle
import signal
import time
import traceback

import numpy as np

from .compact_game_cache import DictionaryArray, compact
from .continuation_auxiliary import ContinuationAuxiliaryConfig, continuation_targets, game_continuation_targets
from .rng import DeterministicRng
from .selfplay_data import (SelfPlaySample, collate_selfplay_samples,
                            collate_value_samples, load_game)
from .progress_auxiliary import game_progress_targets, progress_targets
from .value_auxiliary import auxiliary_targets

_worker_arena = None
_worker_auxiliary = None
_worker_entries = None
_worker_progress = False
_worker_value_auxiliary = None


def _anonymous_file(capacity):
    # This Conda Python omits os.memfd_create; glibc on the target Linux exposes it.
    library = ctypes.CDLL(None, use_errno=True)
    create = library.memfd_create
    create.argtypes, create.restype = (ctypes.c_char_p, ctypes.c_uint), ctypes.c_int
    descriptor = create(b"splendor-training-cache", 1)  # MFD_CLOEXEC
    if descriptor < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    os.ftruncate(descriptor, capacity)
    return descriptor


def _load_game(job):
    game, auxiliary, progress = job
    tick = time.perf_counter()
    arrays, metadata = load_game(game.path)
    load_seconds = time.perf_counter() - tick
    raw_bytes = sum(a.nbytes for a in arrays.values())
    tick = time.perf_counter()
    extra = game_continuation_targets(arrays, metadata, auxiliary) if auxiliary is not None else {}
    if progress:
        extra.update(game_progress_targets(arrays, metadata))
    entry, metadata, size = compact(arrays, metadata)
    entry.update(extra)
    return game.key, entry, metadata, size + sum(a.nbytes for a in extra.values()), raw_bytes, load_seconds, time.perf_counter()-tick


def _load_chunk(jobs):
    return [_load_game(job) for job in jobs]


def _worker_init(arena_path, capacity, auxiliary, progress, value_auxiliary):
    global _worker_arena, _worker_auxiliary, _worker_entries, _worker_progress, _worker_value_auxiliary
    descriptor = os.open(arena_path, os.O_RDONLY)
    try:
        _worker_arena = mmap.mmap(descriptor, capacity, access=mmap.ACCESS_READ)
    finally:
        os.close(descriptor)
    _worker_auxiliary = auxiliary
    _worker_progress = progress
    _worker_value_auxiliary = value_auxiliary
    _worker_entries = OrderedDict()
    # The worker owns only bounded descriptors/batches, never a replay LRU.
    gc.disable()


def _array_view(spec):
    offset, shape, dtype = spec
    array = np.ndarray(shape, dtype=np.dtype(dtype), buffer=_worker_arena, offset=offset)
    array.flags.writeable = False
    return array


def _sample(key, specification, decision_index):
    entry = _worker_entries.get(key)
    if entry is None:
        if specification is None:
            raise RuntimeError("prefetch worker lost an uncached game specification")
        specs, metadata = pickle.loads(specification)
        arrays = {}
        for name, spec in specs.items():
            if spec[0] == "dictionary":
                value = DictionaryArray.__new__(DictionaryArray)
                value.values, value.codes = _array_view(spec[1]), _array_view(spec[2])
                value.nbytes = value.values.nbytes + value.codes.nbytes
            else:
                value = _array_view(spec[1])
            arrays[name] = value
        entry = arrays, metadata
        _worker_entries[key] = entry
        if len(_worker_entries) > 1024:
            _worker_entries.popitem(last=False)
    else:
        _worker_entries.move_to_end(key)
    return SelfPlaySample(*entry, decision_index)


def _prepare_batch(job):
    policy_specs, value_specs = job
    tick = time.perf_counter()
    policy_samples = [_sample(*spec) for spec in policy_specs]
    value_samples = None if value_specs is None else [_sample(*spec) for spec in value_specs]
    policy = collate_selfplay_samples(policy_samples)
    value = None if value_samples is None else collate_value_samples(value_samples)
    labels = None
    if _worker_auxiliary is not None:
        labels = continuation_targets(value_samples, _worker_auxiliary)
    elif _worker_progress:
        labels = progress_targets(value_samples)
    elif _worker_value_auxiliary is not None:
        labels = auxiliary_targets(policy_samples, _worker_value_auxiliary)
    return policy, value, labels, time.perf_counter()-tick, os.getpid()


def _serve_worker(connection, work, initializer, initargs):
    with connection:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if initializer is not None:
            initializer(*initargs)
        while True:
            try:
                job = connection.recv()
            except EOFError:
                return
            try:
                result = work(job)
            except Exception as error:
                error.add_note(traceback.format_exc())
                connection.send((False, error))
            else:
                connection.send((True, result))
                del result
            del job


def _exchange(process, connection, job):
    try:
        connection.send(job)
        success, result = connection.recv()
    except (EOFError, OSError) as error:
        raise RuntimeError(f"{process.name} worker PID {process.pid} exited unexpectedly") from error
    if not success:
        raise result
    return result


class _OrderedWorkerPool:
    """Dedicated pipes make a worker death during a write visible as EOF."""

    def __init__(self, workers, work, *, name, initializer=None, initargs=()):
        self._channels = []
        self._transport = ThreadPoolExecutor(max_workers=workers)
        context = mp.get_context("spawn")
        try:
            for index in range(workers):
                parent, child = context.Pipe()
                process = context.Process(name=f"{name}-{index+1}", target=_serve_worker,
                                          args=(child, work, initializer, initargs))
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self._channels.append((process, parent))
        except BaseException:
            self.close(abort=True)
            raise
        self._turn = cycle(enumerate(self._channels))
        self.pids = tuple(process.pid for process, _ in self._channels)

    def submit(self, job, *, prepare=None):
        # Both callers consume in submission order and keep at most one job per pipe.
        index, (process, connection) = next(self._turn)
        if prepare is not None:
            job = prepare(index)
        return self._transport.submit(_exchange, process, connection, job)

    def map_chunks(self, jobs, chunksize):
        jobs = iter(jobs)
        chunks = iter(lambda: tuple(islice(jobs, chunksize)), ())
        pending = deque(self.submit(chunk) for chunk in islice(chunks, len(self._channels)))
        while pending:
            loaded = pending.popleft().result()
            chunk = next(chunks, None)
            if chunk is not None:
                pending.append(self.submit(chunk))
            yield from loaded

    def close(self, *, abort=False):
        if abort:
            for process, _ in self._channels:
                process.terminate()
        self._transport.shutdown(cancel_futures=abort)
        for process, connection in self._channels:
            connection.close()
            process.join()
            process.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, trace):
        self.close(abort=exc_type is not None)


def _aligned_entry_bytes(arrays, start: int = 0) -> int:
    used = start
    for source in arrays.values():
        if isinstance(source, DictionaryArray):
            used = (used + 63) // 64 * 64 + source.values.nbytes
            used = (used + 63) // 64 * 64 + source.codes.nbytes
        else:
            used = (used + 63) // 64 * 64 + source.nbytes
    return used


def _store_array_into(arena, capacity: int, used_bytes: int, source):
    offset = (used_bytes + 63) // 64 * 64
    end = offset + source.nbytes
    if end > capacity:
        raise ValueError("immutable training pool exceeds shared cache capacity")
    target = np.ndarray(source.shape, dtype=source.dtype, buffer=arena, offset=offset)
    target[...] = source
    target.flags.writeable = False
    return target, (offset, source.shape, source.dtype.str), end


def _pack_arrays_into(arena, capacity: int, used_bytes: int, arrays):
    stored, specs = {}, {}
    for name, source in arrays.items():
        if isinstance(source, DictionaryArray):
            value = DictionaryArray.__new__(DictionaryArray)
            value.values, values_spec, used_bytes = _store_array_into(arena, capacity, used_bytes, source.values)
            value.codes, codes_spec, used_bytes = _store_array_into(arena, capacity, used_bytes, source.codes)
            value.nbytes = source.nbytes
            specs[name] = ("dictionary", values_spec, codes_spec)
        else:
            value, spec, used_bytes = _store_array_into(arena, capacity, used_bytes, source)
            specs[name] = ("array", spec)
        stored[name] = value
    return stored, specs, used_bytes


class RetainedArena:
    """Owned memfd backing compact arrays retained in CompactGameCache between rounds."""

    def __init__(self, descriptor: int, arena: mmap.mmap, used_bytes: int):
        self.descriptor = descriptor
        self.arena = arena
        self.used_bytes = used_bytes
        self.closed = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.arena.close()
        finally:
            os.close(self.descriptor)


class SharedReadonlyPrefetch:
    """One shared training pool, bounded ordered batches, committed RNG only."""

    def __init__(
        self,
        index,
        drawer,
        workers,
        *,
        progress=None,
        value_auxiliary=None,
        reuse_cached: bool = False,
        retained_arena: RetainedArena | None = None,
        loader_workers: int | None = None,
    ):
        if workers <= 0:
            raise ValueError("shared prefetch requires positive workers")
        if loader_workers is not None and (type(loader_workers) is not int or loader_workers <= 0):
            raise ValueError("loader_workers must be a positive integer")
        if not reuse_cached and retained_arena is not None:
            raise ValueError("retained_arena requires reuse_cached=True")
        self.cache, self.drawer, self.workers = index.cache, drawer, workers
        self.loader_workers = workers if loader_workers is None else loader_workers
        self.auxiliary = self.cache.continuation_auxiliary
        self.progress_targets = self.cache.progress_targets
        self.descriptor = None
        self.arena = None
        self.used_bytes = 0
        self.specifications = {}
        self.pending = deque()
        self.pool = None
        self.sent_specifications = []
        self.spec_bytes_sent = 0
        self.specs_sent = 0
        self.spec_cache_hits = 0
        self.loader_worker_pids: tuple[int, ...] = ()
        self.train_worker_pids: tuple[int, ...] = ()
        self.reused_games = 0
        self.decoded_games = 0
        self.closed = False
        self.remaining = 0
        games = index.split_games("train")
        if not reuse_cached and self.cache.entries:
            raise ValueError("shared training data must be built before sampling")
        reusable = {}
        entry = None
        started = time.perf_counter()
        try:
            if reuse_cached:
                train_keys = {game.key for game in games}
                while self.cache._entries:
                    key, cached = self.cache._entries.popitem(last=False)
                    if key in train_keys:
                        reusable[key] = cached
                cached = None
                self.cache._bytes = 0
            self.descriptor = _anonymous_file(self.cache.max_bytes)
            self.arena = mmap.mmap(self.descriptor, self.cache.max_bytes)
            missing = []
            number = 0
            for game in games:
                entry = reusable.pop(game.key, None)
                if entry is None:
                    missing.append(game)
                    continue
                if _aligned_entry_bytes(entry[0], self.used_bytes) > self.cache.max_bytes:
                    entry = None
                    raise ValueError("immutable training pool exceeds shared cache capacity")
                self._store_existing(game.key, entry)
                entry = None
                self.reused_games += 1
                number += 1
                if progress and (number % 1000 == 0 or number == len(games)):
                    progress({"games": number, "total_games": len(games),
                              "reused_games": self.reused_games, "decoded_games": self.decoded_games,
                              "payload_bytes": self.cache.bytes, "arena_bytes": self.used_bytes,
                              "seconds": time.perf_counter()-started})
            reusable.clear()
            if retained_arena is not None:
                retained_arena.close()
                retained_arena = None
            if missing:
                load_pool_size = self.loader_workers
                chunksize = min(32, max(1, len(missing) // (load_pool_size * 4)))
                with _OrderedWorkerPool(load_pool_size, _load_chunk, name="replay-loader") as loaders:
                    self.loader_worker_pids = loaders.pids
                    jobs = ((game, self.auxiliary, self.progress_targets) for game in missing)
                    for loaded in loaders.map_chunks(jobs, chunksize):
                        self._store(loaded)
                        self.decoded_games += 1
                        number += 1
                        if progress and (number % 1000 == 0 or number == len(games)):
                            progress({"games": number, "total_games": len(games),
                                      "reused_games": self.reused_games, "decoded_games": self.decoded_games,
                                      "payload_bytes": self.cache.bytes, "arena_bytes": self.used_bytes,
                                      "seconds": time.perf_counter()-started})
            arena_path = f"/proc/{os.getpid()}/fd/{self.descriptor}"
            self.pool = _OrderedWorkerPool(workers, _prepare_batch, name="training-prefetch",
                initializer=_worker_init,
                initargs=(arena_path, self.cache.max_bytes, self.auxiliary, self.progress_targets, value_auxiliary))
            self.sent_specifications = [OrderedDict() for _ in range(workers)]
            self.train_worker_pids = self.pool.pids
        except BaseException:
            entry = None
            reusable.clear()
            self.close()
            if retained_arena is not None:
                retained_arena.close()
            raise
        self.warmup_seconds = time.perf_counter()-started

    def _store_existing(self, key, entry):
        arrays, metadata, size = entry
        stored, specs, self.used_bytes = _pack_arrays_into(self.arena, self.cache.max_bytes, self.used_bytes, arrays)
        self.specifications[key] = pickle.dumps((specs, metadata), protocol=5)
        self.cache._entries[key] = (stored, metadata, size)
        self.cache._bytes += size
        self.cache.peak_bytes = max(self.cache.peak_bytes, self.cache._bytes)
        self.cache.peak_entries = max(self.cache.peak_entries, self.cache.entries)

    def _store(self, loaded):
        key, arrays, metadata, size, raw_bytes, load_seconds, encode_seconds = loaded
        stored, specs, self.used_bytes = _pack_arrays_into(self.arena, self.cache.max_bytes, self.used_bytes, arrays)
        self.specifications[key] = pickle.dumps((specs, metadata), protocol=5)
        self.cache._entries[key] = (stored, metadata, size)
        self.cache._bytes += size
        self.cache.misses += 1
        self.cache.decode_count += 1
        self.cache.decoded_bytes += size
        self.cache.raw_decoded_bytes += raw_bytes
        self.cache.load_seconds += load_seconds
        self.cache.encode_seconds += encode_seconds
        self.cache.peak_bytes = max(self.cache.peak_bytes, self.cache._bytes)
        self.cache.peak_entries = max(self.cache.peak_entries, self.cache.entries)

    def start(self, rng, steps):
        self.rng = DeterministicRng.restore(rng.snapshot())
        self.remaining = steps
        for _ in range(min(self.workers, steps)):
            self._submit()

    def _sample_specs(self, worker, samples):
        cache = self.sent_specifications[worker]
        result = []
        for sample in samples:
            key = (int(sample.metadata["round_index"]), int(sample.metadata["game_id"]))
            cached = cache.get(key)
            if cached is None:
                cached = self.specifications[key]
                cache[key] = cached
                self.spec_bytes_sent += len(cached)
                self.specs_sent += 1
                if len(cache) > 1024:
                    cache.popitem(last=False)
                specification = cached
            else:
                cache.move_to_end(key)
                self.spec_cache_hits += 1
                specification = None
            result.append((key, specification, sample.index))
        return result

    def _submit(self):
        drawn = self.drawer(self.rng)

        def prepare(worker):
            return (self._sample_specs(worker, drawn.samples),
                    None if drawn.value_samples is None else self._sample_specs(worker, drawn.value_samples))

        task = self.pool.submit(None, prepare=prepare)
        self.pending.append((drawn, self.rng.snapshot(), task))
        self.remaining -= 1

    def next(self):
        drawn, committed_rng, task = self.pending[0]
        batch, value_batch, labels, worker_seconds, pid = task.result()
        self.pending.popleft()
        if self.remaining:
            self._submit()
        return drawn, committed_rng, batch, value_batch, labels, worker_seconds, pid

    def _close_own_arena(self) -> None:
        arena, descriptor = self.arena, self.descriptor
        self.arena = None
        self.descriptor = None
        try:
            if arena is not None:
                arena.close()
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def close(self, *, retain_bytes: int = 0) -> RetainedArena | None:
        if type(retain_bytes) is not int or retain_bytes < 0:
            raise ValueError("retain_bytes must be a non-negative integer")
        if self.closed:
            return None
        self.closed = True
        if self.pool is not None:
            self.pool.close(abort=any(not task.done() for _, _, task in self.pending))
            self.pool = None
        self.pending.clear()
        self.specifications.clear()
        if self.arena is None or retain_bytes == 0 or not self.cache._entries:
            self.cache._entries.clear()
            self.cache._bytes = 0
            self._close_own_arena()
            return None
        if self.used_bytes <= retain_bytes:
            retained = RetainedArena(self.descriptor, self.arena, self.used_bytes)
            self.arena = None
            self.descriptor = None
            return retained
        # When compacting below the full arena size, drop the oldest rounds first
        # (smallest (round_index, game_id)) rather than random last-sampled order
        # so games surviving into the next sliding window are retained.
        ordered_keys = sorted(self.cache._entries)
        per_entry = {
            key: (_aligned_entry_bytes(self.cache._entries[key][0], 0) + 63) // 64 * 64
            for key in ordered_keys
        }
        compact_capacity = sum(per_entry.values())
        evicted = None
        for key in ordered_keys:
            if compact_capacity <= retain_bytes:
                break
            evicted = self.cache._entries.pop(key)
            self.cache._bytes -= evicted[2]
            compact_capacity -= per_entry[key]
        evicted = None
        if not self.cache._entries:
            self._close_own_arena()
            return None
        compact_fd = None
        compact_arena = None
        compact_used = 0
        arrays = None
        stored = None
        try:
            compact_fd = _anonymous_file(compact_capacity)
            compact_arena = mmap.mmap(compact_fd, compact_capacity)
            for key in list(self.cache._entries):
                arrays, metadata, size = self.cache._entries[key]
                stored, _, compact_used = _pack_arrays_into(compact_arena, compact_capacity, compact_used, arrays)
                self.cache._entries[key] = (stored, metadata, size)
                arrays = None
                stored = None
        except BaseException:
            arrays = None
            stored = None
            self.cache._entries.clear()
            self.cache._bytes = 0
            try:
                if compact_arena is not None:
                    compact_arena.close()
            finally:
                if compact_fd is not None:
                    os.close(compact_fd)
            self._close_own_arena()
            raise
        self._close_own_arena()
        return RetainedArena(compact_fd, compact_arena, compact_used)
