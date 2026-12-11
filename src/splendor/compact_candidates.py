"""Lossless compact transport for canonical 82-D action candidate features.

The native encoder fills a dense ``[rows, width, 82]`` float32 region even when
only a small prefix of each row is live.  This module replaces that transfer
with per-row uint16 counts and one uint8 code per live feature.  Each column has
a fixed, precomputed canonical float32 lookup table; encoding is an exact
inverse lookup and decoding gathers the original float32 bit patterns.

Only canonical native candidate values are accepted.  There is deliberately no
generic dictionary or arbitrary-float fallback: an unexpected value raises
instead of silently broadening the hot path.  Candidate masks must be prefix
valid, as produced by the NumPy collator and the native batch encoder.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import torch

from .features import FEATURE_SCHEMA


COMPACT_CANDIDATE_VERSION: Final[int] = 2
_ACTION_DIM: Final[int] = FEATURE_SCHEMA.action_dim
CANDIDATE_FEATURE_DIM: Final[int] = _ACTION_DIM
_TOKEN_SCALES: Final[tuple[float, ...]] = (4.0, 4.0, 4.0, 4.0, 4.0, 5.0)
_TOKEN_COUNT_MAX: Final[int] = 15
_CARD_POINTS_MAX: Final[int] = 15
_CARD_COST_MAX: Final[int] = 15
_CARD_GOLD_MAX: Final[int] = 127
_NOBLE_COUNT_MAX: Final[int] = 15
_LUT_ENTRIES: Final[int] = _CARD_GOLD_MAX + 1


def _scaled(scale: float, maximum: int) -> np.ndarray:
    return (np.arange(maximum + 1, dtype=np.float64) / np.float64(scale)).astype(np.float32)


def _binary() -> np.ndarray:
    return np.asarray((0.0, 1.0), dtype=np.float32)


def _build_lut() -> tuple[np.ndarray, tuple[int, ...], tuple[np.ndarray, ...]]:
    columns: list[np.ndarray] = []
    columns.extend([_binary() for _ in range(4)])
    columns.extend([_binary() for _ in range(9)])
    columns.extend([_binary() for _ in range(2)])
    columns.extend([_binary() for _ in range(3)])
    for _ in range(3):
        columns.extend([_scaled(scale, _TOKEN_COUNT_MAX) for scale in _TOKEN_SCALES])

    columns.extend([_binary(), _binary()])
    columns.extend([_binary() for _ in range(3)])
    columns.extend([_binary() for _ in range(5)])
    columns.extend([_binary() for _ in range(2)])
    columns.append(_scaled(5.0, _CARD_POINTS_MAX))
    columns.extend([_scaled(7.0, _CARD_COST_MAX) for _ in range(5)])
    columns.extend([_scaled(7.0, _CARD_COST_MAX) for _ in range(5)])
    columns.extend([_scaled(7.0, _CARD_COST_MAX) for _ in range(5)])
    columns.append(_scaled(14.0, _CARD_GOLD_MAX))

    columns.append(_binary())
    columns.append(_scaled(3.0, _NOBLE_COUNT_MAX))
    columns.extend([_scaled(4.0, _NOBLE_COUNT_MAX) for _ in range(5)])
    columns.extend([_scaled(4.0, _NOBLE_COUNT_MAX) for _ in range(5)])
    columns.extend([_scaled(4.0, _NOBLE_COUNT_MAX) for _ in range(5)])
    if len(columns) != _ACTION_DIM:
        raise AssertionError(f"candidate LUT has {len(columns)} columns, expected {_ACTION_DIM}")

    lut = np.zeros((_ACTION_DIM, _LUT_ENTRIES), dtype=np.float32)
    sizes: list[int] = []
    bit_tables: list[np.ndarray] = []
    for column, values in enumerate(columns):
        if values.ndim != 1 or values.size > _LUT_ENTRIES:
            raise AssertionError("candidate LUT column is malformed")
        if np.unique(values).size != values.size:
            raise AssertionError("candidate LUT column contains duplicate values")
        lut[column, : values.size] = values
        sizes.append(int(values.size))
        bit_tables.append(np.ascontiguousarray(values.view(np.uint32)))
    return lut, tuple(sizes), tuple(bit_tables)


CANONICAL_CANDIDATE_LUT, _COLUMN_SIZES, _COLUMN_BITS = _build_lut()
_COLUMN_INDEX = np.arange(_ACTION_DIM, dtype=np.int64)


def dense_candidate_nbytes(rows: int, width: int) -> int:
    """Dense candidate feature plus mask bytes in the pre-compact staging path."""

    if rows < 0 or width < 0:
        raise ValueError("rows and width must be nonnegative")
    return rows * width * (_ACTION_DIM * 4 + 1)


def max_compact_candidate_nbytes(rows: int, width: int) -> int:
    """Upper bound for a reusable pinned host or device compact buffer."""

    if rows <= 0 or width < 0 or width > np.iinfo(np.uint16).max:
        raise ValueError("rows must be positive and width must fit in uint16")
    return _align(rows * 2, 4) + rows * width * _ACTION_DIM


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def canonical_candidate_lut(device: str | torch.device = "cpu") -> torch.Tensor:
    """Return the fixed ``[82, 128]`` code-to-float32 lookup table."""

    return torch.from_numpy(CANONICAL_CANDIDATE_LUT.copy()).to(torch.device(device))


@dataclass(frozen=True, slots=True)
class CompactCandidateStats:
    rows: int
    width: int
    valid_candidates: int
    compact_bytes: int
    dense_feature_bytes: int
    dense_mask_bytes: int

    @property
    def dense_candidate_bytes(self) -> int:
        return self.dense_feature_bytes + self.dense_mask_bytes

    @property
    def bytes_saved(self) -> int:
        return self.dense_candidate_bytes - self.compact_bytes

    @property
    def reduction_fraction(self) -> float:
        dense = self.dense_candidate_bytes
        return 0.0 if dense == 0 else self.bytes_saved / dense

    def to_dict(self) -> dict[str, int | float]:
        return {
            "rows": self.rows,
            "width": self.width,
            "valid_candidates": self.valid_candidates,
            "compact_bytes": self.compact_bytes,
            "dense_feature_bytes": self.dense_feature_bytes,
            "dense_mask_bytes": self.dense_mask_bytes,
            "dense_candidate_bytes": self.dense_candidate_bytes,
            "bytes_saved": self.bytes_saved,
            "reduction_fraction": self.reduction_fraction,
        }


@dataclass(frozen=True, slots=True)
class CompactCandidatePayload:
    """Compact candidate bytes plus host-side decode metadata."""

    storage: torch.Tensor
    nbytes: int
    rows: int
    width: int
    valid_candidates: int
    counts_offset: int
    codes_offset: int

    @property
    def data(self) -> torch.Tensor:
        return self.storage[: self.nbytes]

    @property
    def stats(self) -> CompactCandidateStats:
        return CompactCandidateStats(
            rows=self.rows,
            width=self.width,
            valid_candidates=self.valid_candidates,
            compact_bytes=self.nbytes,
            dense_feature_bytes=self.rows * self.width * _ACTION_DIM * 4,
            dense_mask_bytes=self.rows * self.width,
        )

    def to(
        self,
        device: str | torch.device | None = None,
        *,
        out: torch.Tensor | None = None,
        non_blocking: bool | None = None,
    ) -> "CompactCandidatePayload":
        """Copy only the used byte prefix to ``out`` or a new device tensor."""

        if out is None:
            if device is None:
                return self
            out = torch.empty(self.nbytes, dtype=torch.uint8, device=torch.device(device))
        else:
            if out.dtype != torch.uint8 or out.ndim != 1:
                raise ValueError("out must be a one-dimensional uint8 tensor")
            if out.numel() < self.nbytes:
                raise ValueError("out is smaller than the compact payload")
            if device is not None and torch.device(device) != out.device:
                raise ValueError("device disagrees with out")
        if non_blocking is None:
            non_blocking = self.storage.is_pinned() and out.device.type == "cuda"
        out[: self.nbytes].copy_(self.data, non_blocking=non_blocking)
        return replace(self, storage=out)


def _host_bytes(storage: torch.Tensor, nbytes: int) -> np.ndarray:
    if storage.dtype != torch.uint8 or storage.ndim != 1:
        raise ValueError("out must be a one-dimensional uint8 tensor")
    if storage.device.type != "cpu" or not storage.is_contiguous():
        raise ValueError("out must be a contiguous CPU tensor")
    if storage.numel() < nbytes:
        raise ValueError("out is smaller than the compact payload")
    result = storage.numpy()
    if not result.flags.writeable:
        raise ValueError("out must be writable")
    return result


def _valid_prefix(mask: np.ndarray) -> np.ndarray:
    rows, width = mask.shape
    counts = np.count_nonzero(mask, axis=1).astype(np.int64, copy=False)
    expected = np.arange(width, dtype=np.int64)[None, :] < counts[:, None]
    if not np.array_equal(mask, expected):
        raise ValueError("candidate_mask row must be a valid prefix")
    if counts.size and int(counts.max()) > np.iinfo(np.uint16).max:
        raise ValueError("candidate count exceeds uint16")
    return counts


def _encode_valid_features(features: np.ndarray) -> np.ndarray:
    valid = np.ascontiguousarray(features)
    bits = valid.view(np.uint32)
    codes = np.empty((valid.shape[0], _ACTION_DIM), dtype=np.uint8)
    for column in range(_ACTION_DIM):
        table = _COLUMN_BITS[column]
        position = np.searchsorted(table, bits[:, column])
        safe = np.minimum(position, table.size - 1)
        matched = (position < table.size) & (table[safe] == bits[:, column])
        if not matched.all():
            bad = int(np.flatnonzero(~matched)[0])
            value = np.asarray(valid[bad, column]).view(np.uint32).item()
            raise ValueError(
                f"noncanonical candidate feature column={column} "
                f"float={valid[bad, column]!r} bits={value}"
            )
        codes[:, column] = position.astype(np.uint8, copy=False)
    return codes


def encode_compact_candidates(
    candidate_features: np.ndarray,
    candidate_mask: np.ndarray,
    *,
    out: torch.Tensor | None = None,
    pin_memory: bool | None = None,
) -> CompactCandidatePayload:
    """Encode canonical native candidates without per-batch sorting.

    Invalid slots are skipped.  The source may be a strided NumPy view of the
    owner's packed staging buffer; only the live prefix is copied and coded.
    """

    features = np.asarray(candidate_features)
    if features.dtype != np.float32:
        raise TypeError("candidate_features must already be float32")
    if features.ndim != 3 or features.shape[2] != _ACTION_DIM:
        raise ValueError(
            f"candidate_features must have shape (rows, width, {_ACTION_DIM}), "
            f"got {features.shape}"
        )
    rows, width = features.shape[:2]
    if rows <= 0:
        raise ValueError("candidate batch must have at least one row")
    if width > np.iinfo(np.uint16).max:
        raise ValueError("candidate width exceeds uint16")
    mask = np.asarray(candidate_mask)
    if mask.shape != (rows, width):
        raise ValueError(f"candidate_mask must have shape {(rows, width)}")
    if mask.dtype != np.bool_:
        if mask.dtype != np.uint8:
            raise TypeError("candidate_mask must be bool or uint8")
        mask = mask.astype(np.bool_, copy=False)
    counts = _valid_prefix(mask)
    valid_candidates = int(counts.sum())
    codes = _encode_valid_features(features[mask])

    counts_offset = 0
    codes_offset = _align(rows * 2, 4)
    nbytes = codes_offset + valid_candidates * _ACTION_DIM
    if out is None:
        if pin_memory is None:
            pin_memory = torch.cuda.is_available()
        storage = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin_memory)
    else:
        storage = out
    host = _host_bytes(storage, nbytes)
    host[:nbytes] = 0
    host[: rows * 2] = np.frombuffer(counts.astype("<u2").tobytes(), dtype=np.uint8)
    host[codes_offset:nbytes] = np.frombuffer(codes.tobytes(), dtype=np.uint8)
    return CompactCandidatePayload(
        storage=storage,
        nbytes=nbytes,
        rows=rows,
        width=width,
        valid_candidates=valid_candidates,
        counts_offset=counts_offset,
        codes_offset=codes_offset,
    )


def decode_compact_candidates(
    payload: CompactCandidatePayload,
    destination: torch.Tensor,
    destination_mask: torch.Tensor | None = None,
    *,
    lut: torch.Tensor | None = None,
) -> None:
    """Rebuild exact FP32 candidates into a fixed/strided destination view.

    ``destination`` may have more rows than ``payload.rows`` to cover batch
    bucket padding.  Rows beyond the payload are zeroed with a false mask.
    """

    data = payload.data
    if destination.ndim != 3 or destination.shape[2] != _ACTION_DIM:
        raise ValueError(f"destination last dimension must be {_ACTION_DIM}")
    if destination.shape[0] < payload.rows or destination.shape[1] != payload.width:
        raise ValueError(
            f"destination must be at least ({payload.rows}, {payload.width}, {_ACTION_DIM})"
        )
    if destination.dtype != torch.float32:
        raise TypeError("destination must be float32")
    if destination.device != data.device:
        raise ValueError("destination and compact payload must be on the same device")
    rows = destination.shape[0]
    if destination_mask is not None:
        if destination_mask.shape != (rows, payload.width):
            raise ValueError(
                f"destination_mask must have shape {(rows, payload.width)}"
            )
        if destination_mask.device != destination.device:
            raise ValueError("destination_mask is on a different device")
        if destination_mask.dtype not in (torch.bool, torch.uint8):
            raise TypeError("destination_mask must be bool or uint8")
    if lut is None:
        lut = canonical_candidate_lut(destination.device)
    if lut.shape != (_ACTION_DIM, _LUT_ENTRIES) or lut.dtype != torch.float32:
        raise ValueError(f"lut must be float32 with shape {(_ACTION_DIM, _LUT_ENTRIES)}")
    if lut.device != destination.device:
        raise ValueError("lut is on a different device")

    counts = data.narrow(0, payload.counts_offset, payload.rows * 2).view(torch.uint16)
    counts = torch.cat((
        counts.to(torch.int64),
        torch.zeros(rows - payload.rows, dtype=torch.int64, device=destination.device),
    ))
    codes = data.narrow(
       0, payload.codes_offset, payload.valid_candidates * _ACTION_DIM
    ).view(torch.uint8).reshape(payload.valid_candidates, _ACTION_DIM)

    destination.zero_()
    if destination_mask is not None:
        columns = torch.arange(payload.width, dtype=torch.int64, device=destination.device)
        exact_mask = columns.unsqueeze(0) < counts.unsqueeze(1)
        destination_mask.copy_(exact_mask.to(destination_mask.dtype))

    if payload.valid_candidates:
        row_indices = torch.repeat_interleave(
            torch.arange(payload.rows, dtype=torch.int64, device=destination.device),
            counts[: payload.rows],
            output_size=payload.valid_candidates,
        )
        row_offsets = torch.cumsum(counts[: payload.rows], dim=0) - counts[: payload.rows]
        slot_indices = (
            torch.arange(payload.valid_candidates, dtype=torch.int64, device=destination.device)
            - row_offsets[row_indices]
        )
        column_indices = torch.arange(_ACTION_DIM, dtype=torch.int64, device=destination.device)
        values = lut[column_indices.unsqueeze(0), codes.to(torch.int64)]
        destination[row_indices, slot_indices] = values


__all__ = [
    "CANONICAL_CANDIDATE_LUT",
    "CANDIDATE_FEATURE_DIM",
    "COMPACT_CANDIDATE_VERSION",
    "CompactCandidatePayload",
    "CompactCandidateStats",
    "canonical_candidate_lut",
    "decode_compact_candidates",
    "dense_candidate_nbytes",
    "encode_compact_candidates",
    "max_compact_candidate_nbytes",
]
