"""Native PyTorch CUDA/CPU executor for downloaded Kirameki ONNX models.

Reads the SHA-256 verified Kirameki `.onnx` protobuf directly with Python's
standard library (no `onnx` or `onnxruntime` package required), folds all
constant subgraphs including weight-only INT8 dequantization once at startup,
and executes the exact network graph in PyTorch with optional `torch.compile`
and static-bucket CUDA Graphs plus GPU-side legal-action gather and softmax.
"""
from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .search_inference import _tf32_enabled, normalize_precision


# ---------------------------------------------------------------------------
# Minimal ONNX protobuf reader (stdlib-only, verified against opset 17 graphs)
# ---------------------------------------------------------------------------

_ONNX_TO_TORCH_DTYPE: dict[int, torch.dtype] = {
    1: torch.float32,   # FLOAT
    2: torch.uint8,     # UINT8
    3: torch.int8,      # INT8
    5: torch.int16,     # INT16
    6: torch.int32,     # INT32
    7: torch.int64,     # INT64
    9: torch.bool,      # BOOL
    10: torch.float16,  # FLOAT16
    11: torch.float64,  # DOUBLE
}

_ONNX_TO_NUMPY_DTYPE: dict[int, np.dtype] = {
    1: np.dtype("<f4"),
    2: np.dtype("u1"),
    3: np.dtype("i1"),
    5: np.dtype("<i2"),
    6: np.dtype("<i4"),
    7: np.dtype("<i8"),
    9: np.dtype("?"),
    10: np.dtype("<f2"),
    11: np.dtype("<f8"),
}


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _signed64(value: int) -> int:
    return value - (1 << 64) if value >= (1 << 63) else value


def _parse_fields(buf: memoryview) -> list[tuple[int, int, Any]]:
    pos = 0
    end = len(buf)
    fields: list[tuple[int, int, Any]] = []
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:
            val = buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            val = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type: {wire_type}")
        fields.append((field_num, wire_type, val))
    return fields


def _unpack_repeated_varints(fields: list[tuple[int, int, Any]], field_num: int) -> list[int]:
    values: list[int] = []
    for fn, wt, raw in fields:
        if fn != field_num:
            continue
        if wt == 0:
            values.append(_signed64(raw))
        elif wt == 2:
            pos = 0
            end = len(raw)
            while pos < end:
                item, pos = _read_varint(raw, pos)
                values.append(_signed64(item))
        else:
            raise ValueError(f"unexpected wire type {wt} for repeated varint field {field_num}")
    return values


def _unpack_repeated_floats(fields: list[tuple[int, int, Any]], field_num: int) -> list[float]:
    values: list[float] = []
    for fn, wt, raw in fields:
        if fn != field_num:
            continue
        if wt == 5:
            values.append(struct.unpack("<f", raw)[0])
        elif wt == 2:
            count = len(raw) // 4
            values.extend(struct.unpack(f"<{count}f", raw))
    return values


def _unpack_repeated_doubles(fields: list[tuple[int, int, Any]], field_num: int) -> list[float]:
    values: list[float] = []
    for fn, wt, raw in fields:
        if fn != field_num:
            continue
        if wt == 1:
            values.append(struct.unpack("<d", raw)[0])
        elif wt == 2:
            count = len(raw) // 8
            values.extend(struct.unpack(f"<{count}d", raw))
    return values


def _parse_tensor_proto(buf: memoryview) -> tuple[str, torch.Tensor]:
    fields = _parse_fields(buf)
    dims = _unpack_repeated_varints(fields, 1)
    data_type = 0
    name = ""
    raw_data: memoryview | None = None
    for fn, wt, val in fields:
        if fn == 2 and wt == 0:
            data_type = int(val)
        elif fn == 8 and wt == 2:
            name = bytes(val).decode("utf-8")
        elif fn == 9 and wt == 2:
            raw_data = val
    if data_type not in _ONNX_TO_NUMPY_DTYPE:
        raise ValueError(f"unsupported ONNX TensorProto data_type={data_type} for {name!r}")
    np_dtype = _ONNX_TO_NUMPY_DTYPE[data_type]
    if raw_data is not None:
        arr = np.frombuffer(raw_data, dtype=np_dtype).copy().reshape(dims)
    elif data_type == 1:
        arr = np.asarray(_unpack_repeated_floats(fields, 4), dtype=np_dtype).reshape(dims)
    elif data_type in (2, 3, 5, 6, 9):
        arr = np.asarray(_unpack_repeated_varints(fields, 5), dtype=np_dtype).reshape(dims)
    elif data_type == 7:
        arr = np.asarray(_unpack_repeated_varints(fields, 7), dtype=np_dtype).reshape(dims)
    elif data_type == 11:
        arr = np.asarray(_unpack_repeated_doubles(fields, 10), dtype=np_dtype).reshape(dims)
    else:
        raise ValueError(f"missing tensor payload for {name!r} (data_type={data_type})")
    return name, torch.from_numpy(arr)


def _parse_attribute(buf: memoryview) -> tuple[str, Any]:
    fields = _parse_fields(buf)
    name = ""
    attr_type = 0
    for fn, wt, val in fields:
        if fn == 1 and wt == 2:
            name = bytes(val).decode("utf-8")
        elif fn == 20 and wt == 0:
            attr_type = int(val)
    if attr_type == 1:  # FLOAT
        for fn, wt, val in fields:
            if fn == 2 and wt == 5:
                return name, float(struct.unpack("<f", val)[0])
    if attr_type == 2:  # INT
        for fn, wt, val in fields:
            if fn == 3 and wt == 0:
                return name, _signed64(val)
    if attr_type == 3:  # STRING
        for fn, wt, val in fields:
            if fn == 4 and wt == 2:
                return name, bytes(val).decode("utf-8")
    if attr_type == 4:  # TENSOR
        for fn, wt, val in fields:
            if fn == 5 and wt == 2:
                _, tensor = _parse_tensor_proto(val)
                return name, tensor
    if attr_type == 6:  # FLOATS
        return name, tuple(_unpack_repeated_floats(fields, 7))
    if attr_type == 7:  # INTS
        return name, tuple(_unpack_repeated_varints(fields, 8))
    if attr_type == 8:  # STRINGS
        return name, tuple(bytes(val).decode("utf-8") for fn, wt, val in fields if fn == 9 and wt == 2)
    raise ValueError(f"unsupported ONNX AttributeProto type={attr_type} name={name!r}")


@dataclass(frozen=True, slots=True)
class _OnnxNode:
    op_type: str
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _ParsedGraph:
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    initializers: dict[str, torch.Tensor]
    nodes: tuple[_OnnxNode, ...]


def _parse_onnx_graph(path: Path) -> _ParsedGraph:
    raw = memoryview(path.read_bytes())
    graph_buf: memoryview | None = None
    for fn, wt, val in _parse_fields(raw):
        if fn == 7 and wt == 2:
            graph_buf = val
            break
    if graph_buf is None:
        raise ValueError(f"ONNX model has no GraphProto: {path}")

    gfields = _parse_fields(graph_buf)
    initializers: dict[str, torch.Tensor] = {}
    nodes: list[_OnnxNode] = []
    inputs: list[str] = []
    outputs: list[str] = []

    def value_info_name(buf: memoryview) -> str:
        for fn, wt, val in _parse_fields(buf):
            if fn == 1 and wt == 2:
                return bytes(val).decode("utf-8")
        return ""

    for fn, wt, val in gfields:
        if wt != 2:
            continue
        if fn == 5:
            tname, tensor = _parse_tensor_proto(val)
            initializers[tname] = tensor
        elif fn == 11:
            inputs.append(value_info_name(val))
        elif fn == 12:
            outputs.append(value_info_name(val))
        elif fn == 1:
            nfields = _parse_fields(val)
            n_in: list[str] = []
            n_out: list[str] = []
            n_name = ""
            n_op = ""
            n_attrs: dict[str, Any] = {}
            for nfn, nwt, nval in nfields:
                if nwt != 2:
                    continue
                if nfn == 1:
                    n_in.append(bytes(nval).decode("utf-8"))
                elif nfn == 2:
                    n_out.append(bytes(nval).decode("utf-8"))
                elif nfn == 3:
                    n_name = bytes(nval).decode("utf-8")
                elif nfn == 4:
                    n_op = bytes(nval).decode("utf-8")
                elif nfn == 5:
                    aname, aval = _parse_attribute(nval)
                    n_attrs[aname] = aval
            nodes.append(_OnnxNode(n_op, n_name, tuple(n_in), tuple(n_out), n_attrs))

    real_inputs = tuple(name for name in inputs if name not in initializers)
    return _ParsedGraph(
        inputs=real_inputs,
        outputs=tuple(outputs),
        initializers=initializers,
        nodes=tuple(nodes),
    )


# ---------------------------------------------------------------------------
# Constant folding & PyTorch execution of the 40 Kirameki ONNX ops
# ---------------------------------------------------------------------------

def _as_int_list(value: Any) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return [int(value.item())]
        return [int(v) for v in value.reshape(-1).tolist()]
    return [int(value)]


def _as_int(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return int(value)


def _onnx_div(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not a.is_floating_point() and not b.is_floating_point():
        return torch.div(a, b, rounding_mode="trunc")
    return a / b


def _onnx_mod(a: torch.Tensor, b: torch.Tensor, fmod: int) -> torch.Tensor:
    if fmod:
        return torch.fmod(a, b)
    return torch.remainder(a, b)


def _onnx_slice(
    data: torch.Tensor,
    starts: list[int],
    ends: list[int],
    axes: list[int] | None,
    steps: list[int] | None,
) -> torch.Tensor:
    rank = data.ndim
    if axes is None:
        axes = list(range(len(starts)))
    if steps is None:
        steps = [1] * len(starts)
    slices = [slice(None)] * rank
    for axis, start, end, step in zip(axes, starts, ends, steps, strict=True):
        dim = axis if axis >= 0 else axis + rank
        size = data.shape[dim]
        if step == 1:
            s = max(0, min(size, start + size if start < 0 else start))
            e = max(0, min(size, end + size if end < 0 else end))
            slices[dim] = slice(s, e, 1)
        elif step > 0:
            s = max(0, min(size, start + size if start < 0 else start))
            e = max(0, min(size, end + size if end < 0 else end))
            slices[dim] = slice(s, e, step)
        else:
            # Negative step slicing
            s = start + size if start < 0 else start
            e = end + size if end < 0 else end
            s = max(-1, min(size - 1, s))
            e = max(-1, min(size - 1, e))
            idx = torch.arange(s, e, step, device=data.device, dtype=torch.long)
            data = data.index_select(dim, idx)
            continue
    return data[tuple(slices)]


def _onnx_gather(data: torch.Tensor, indices: torch.Tensor, axis: int) -> torch.Tensor:
    rank = data.ndim
    dim = axis if axis >= 0 else axis + rank
    if indices.ndim == 0 and indices.device.type == "cpu":
        i = int(indices.item())
        if i < 0:
            i += data.shape[dim]
        return data.select(dim, i)
    idx = indices.to(dtype=torch.long)
    if idx.device != data.device:
        idx = idx.to(data.device)
    if idx.device.type == "cpu" and (idx < 0).any():
        idx = torch.where(idx < 0, idx + data.shape[dim], idx)
    if idx.ndim == 0:
        return torch.index_select(data, dim, idx.reshape(1)).squeeze(dim)
    if idx.ndim == 1:
        return torch.index_select(data, dim, idx)
    flat = torch.index_select(data, dim, idx.reshape(-1))
    new_shape = data.shape[:dim] + idx.shape + data.shape[dim + 1 :]
    return flat.reshape(new_shape)


def _onnx_onehot(
    indices: torch.Tensor,
    depth: int,
    values: torch.Tensor,
    axis: int,
) -> torch.Tensor:
    idx = indices.to(dtype=torch.long)
    idx = torch.where(idx < 0, idx + depth, idx)
    oh = F.one_hot(idx, num_classes=depth).to(dtype=values.dtype)
    off_val = values[0]
    on_val = values[1]
    out = oh * (on_val - off_val) + off_val
    rank = out.ndim
    target_axis = axis if axis >= 0 else axis + rank
    if target_axis != rank - 1:
        perm = list(range(rank - 1))
        perm.insert(target_axis, rank - 1)
        out = out.permute(*perm)
    return out


def _to_device_graph_safe(t: torch.Tensor, target_dev: torch.device) -> torch.Tensor:
    if t.device == target_dev:
        return t
    if target_dev.type == "cuda" and t.device.type == "cpu" and t.numel() == 1:
        return torch.full(t.shape, t.item(), dtype=t.dtype, device=target_dev)
    return t.to(target_dev)


def _align_binary(a: torch.Tensor, b: torch.Tensor, target_dev: torch.device) -> tuple[Any, Any]:
    if a.device == b.device:
        return a, b
    return _to_device_graph_safe(a, target_dev), _to_device_graph_safe(b, target_dev)


def _eval_node(
    node: _OnnxNode,
    env: dict[str, Any],
    *,
    device: torch.device,
    shape_only_names: set[str],
) -> tuple[Any, ...]:
    op = node.op_type
    attrs = node.attrs
    ins = [env[name] if name else None for name in node.inputs]
    out_dev = torch.device("cpu") if (node.outputs and node.outputs[0] in shape_only_names) else device

    if op == "Constant":
        return (attrs["value"],)
    if op == "Identity":
        return (ins[0],)

    # Shape-metadata path: keep pure-integer shape computations on CPU/Python
    # so CUDA Graph capture and torch.compile see static shapes with 0 syncs!
    if op == "Shape":
        return (torch.tensor(list(ins[0].shape), dtype=torch.int64, device="cpu"),)

    if op == "ConstantOfShape":
        shape = _as_int_list(ins[0])
        val_t: torch.Tensor = attrs.get("value", torch.tensor([0.0], dtype=torch.float32))
        fill = val_t.reshape(-1)[0].item()
        target_dev = torch.device("cpu") if node.outputs[0] in shape_only_names else device
        return (torch.full(shape, fill, dtype=val_t.dtype, device=target_dev),)

    if op == "Cast":
        target = _ONNX_TO_TORCH_DTYPE[int(attrs["to"])]
        return (ins[0].to(dtype=target),)

    if op == "Add":
        a, b = _align_binary(ins[0], ins[1], out_dev)
        return (a + b,)
    if op == "Sub":
        a, b = _align_binary(ins[0], ins[1], out_dev)
        return (a - b,)
    if op == "Mul":
        a, b = _align_binary(ins[0], ins[1], out_dev)
        return (a * b,)
    if op == "Div":
        a, b = _align_binary(ins[0], ins[1], out_dev)
        return (_onnx_div(a, b),)
    if op == "Mod":
        a, b = _align_binary(ins[0], ins[1], out_dev)
        return (_onnx_mod(a, b, int(attrs.get("fmod", 0))),)
    if op == "Neg":
        return (-ins[0],)
    if op == "Abs":
        return (torch.abs(ins[0]),)
    if op == "Sqrt":
        return (torch.sqrt(ins[0]),)
    if op == "Erf":
        return (torch.erf(ins[0]),)
    if op == "Tanh":
        return (torch.tanh(ins[0]),)
    if op == "Round":
        return (torch.round(ins[0]),)
    if op == "Not":
        return (torch.logical_not(ins[0]),)
    if op == "And":
        a, b = _align_binary(ins[0], ins[1], out_dev)
        return (torch.logical_and(a, b) if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) else a & b,)
    if op == "Equal":
        a, b = _align_binary(ins[0], ins[1], out_dev)
        return (a == b,)
    if op == "Greater":
        a, b = _align_binary(ins[0], ins[1], out_dev)
        return (a > b,)
    if op == "Where":
        c, x, y = ins[0], ins[1], ins[2]
        c = c if c.device == out_dev else c.to(out_dev)
        x = x if x.device == out_dev else x.to(out_dev)
        y = y if y.device == out_dev else y.to(out_dev)
        return (torch.where(c, x, y),)
    if op == "Clip":
        lo = ins[1] if len(ins) > 1 else None
        hi = ins[2] if len(ins) > 2 else None
        if lo is not None and lo.device != ins[0].device:
            lo = lo.to(ins[0].device)
        if hi is not None and hi.device != ins[0].device:
            hi = hi.to(ins[0].device)
        return (torch.clamp(ins[0], min=lo, max=hi),)

    if op == "MatMul":
        return (torch.matmul(ins[0], ins[1]),)
    if op == "Gemm":
        a, b = ins[0], ins[1]
        c = ins[2] if len(ins) > 2 else None
        if int(attrs.get("transA", 0)):
            a = a.transpose(-1, -2)
        if int(attrs.get("transB", 0)):
            b = b.transpose(-1, -2)
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        out = torch.matmul(a, b)
        if alpha != 1.0:
            out = out * alpha
        if c is not None:
            out = out + (c if beta == 1.0 else c * beta)
        return (out,)

    if op == "Einsum":
        return (torch.einsum(attrs["equation"], *ins),)

    if op == "LayerNormalization":
        x, scale, bias = ins[0], ins[1], ins[2]
        axis = int(attrs.get("axis", -1))
        eps = float(attrs.get("epsilon", 1e-5))
        norm_shape = tuple(x.shape[axis:])
        return (F.layer_norm(x, norm_shape, weight=scale, bias=bias, eps=eps),)

    if op == "Softmax":
        axis = int(attrs.get("axis", -1))
        return (F.softmax(ins[0], dim=axis),)

    if op == "Transpose":
        perm = attrs.get("perm")
        if perm is None:
            perm = tuple(reversed(range(ins[0].ndim)))
        return (ins[0].permute(*perm),)

    if op == "Reshape":
        shape = _as_int_list(ins[1])
        allowzero = int(attrs.get("allowzero", 0))
        if not allowzero:
            in_shape = ins[0].shape
            shape = [in_shape[i] if s == 0 else s for i, s in enumerate(shape)]
        return (ins[0].reshape(shape),)

    if op == "Unsqueeze":
        axes = _as_int_list(ins[1]) if len(ins) > 1 else list(attrs["axes"])
        out_rank = ins[0].ndim + len(axes)
        norm_axes = sorted(a if a >= 0 else a + out_rank for a in axes)
        out = ins[0]
        for a in norm_axes:
            out = out.unsqueeze(a)
        return (out,)

    if op == "Squeeze":
        if len(ins) > 1 and ins[1] is not None:
            axes = _as_int_list(ins[1])
        elif "axes" in attrs:
            axes = list(attrs["axes"])
        else:
            return (ins[0].squeeze(),)
        rank = ins[0].ndim
        norm_axes = sorted((a if a >= 0 else a + rank for a in axes), reverse=True)
        out = ins[0]
        for a in norm_axes:
            out = out.squeeze(a)
        return (out,)

    if op == "Concat":
        axis = int(attrs["axis"])
        target_dev = torch.device("cpu") if node.outputs[0] in shape_only_names else device
        tensors = [t if t.device == target_dev else t.to(target_dev) for t in ins]
        return (torch.cat(tensors, dim=axis),)

    if op == "Slice":
        starts = _as_int_list(ins[1])
        ends = _as_int_list(ins[2])
        axes = _as_int_list(ins[3]) if len(ins) > 3 and ins[3] is not None else None
        steps = _as_int_list(ins[4]) if len(ins) > 4 and ins[4] is not None else None
        return (_onnx_slice(ins[0], starts, ends, axes, steps),)

    if op == "Gather":
        axis = int(attrs.get("axis", 0))
        return (_onnx_gather(ins[0], ins[1], axis),)

    if op == "GatherElements":
        axis = int(attrs.get("axis", 0))
        dim = axis if axis >= 0 else axis + ins[0].ndim
        idx = ins[1].to(dtype=torch.long, device=ins[0].device)
        return (torch.gather(ins[0], dim, idx),)

    if op == "Expand":
        shape = _as_int_list(ins[1])
        in_shape = list(ins[0].shape)
        if len(in_shape) < len(shape):
            in_shape = [1] * (len(shape) - len(in_shape)) + in_shape
        elif len(shape) < len(in_shape):
            shape = [1] * (len(in_shape) - len(shape)) + shape
        target = [max(a, b) for a, b in zip(in_shape, shape, strict=True)]
        return (ins[0].expand(*target),)

    if op == "Split":
        axis = int(attrs.get("axis", 0))
        if len(ins) > 1 and ins[1] is not None:
            splits = _as_int_list(ins[1])
            return tuple(torch.split(ins[0], splits, dim=axis))
        if "split" in attrs:
            return tuple(torch.split(ins[0], list(attrs["split"]), dim=axis))
        return tuple(torch.chunk(ins[0], len(node.outputs), dim=axis))

    if op == "OneHot":
        axis = int(attrs.get("axis", -1))
        depth = _as_int(ins[1])
        return (_onnx_onehot(ins[0], depth, ins[2], axis),)

    if op == "ReduceMax":
        axes = list(attrs["axes"]) if "axes" in attrs else (_as_int_list(ins[1]) if len(ins) > 1 else None)
        keepdims = bool(int(attrs.get("keepdims", 1)))
        if not axes:
            return (torch.amax(ins[0], keepdim=keepdims),)
        return (torch.amax(ins[0], dim=tuple(axes), keepdim=keepdims),)

    if op == "ReduceMean":
        axes = list(attrs["axes"]) if "axes" in attrs else (_as_int_list(ins[1]) if len(ins) > 1 else None)
        keepdims = bool(int(attrs.get("keepdims", 1)))
        if not axes:
            return (torch.mean(ins[0], keepdim=keepdims),)
        return (torch.mean(ins[0], dim=tuple(axes), keepdim=keepdims),)

    if op == "ReduceSum":
        axes = list(attrs["axes"]) if "axes" in attrs else (_as_int_list(ins[1]) if len(ins) > 1 else None)
        keepdims = bool(int(attrs.get("keepdims", 1)))
        if not axes:
            return (torch.sum(ins[0], keepdim=keepdims),)
        return (torch.sum(ins[0], dim=tuple(axes), keepdim=keepdims),)

    raise NotImplementedError(f"unsupported Kirameki ONNX op: {op} ({node.name})")


def _find_shape_only_tensors(
    active_nodes: Sequence[_OnnxNode],
    const_names: set[str],
    output_names: Sequence[str],
) -> set[str]:
    """Identify tensors derived purely from `Shape` and constants (never state values).

    These tensors depend only on batch size `B` and live purely on CPU, so
    `Reshape`/`Expand`/`Slice`/`ConstantOfShape` read Python ints directly with
    zero GPU->CPU or CPU->GPU copies during CUDA Graph capture or `torch.compile`.
    """
    output_set = set(output_names)
    shape_derived: set[str] = set()
    for node in active_nodes:
        if node.op_type == "Shape":
            for out in node.outputs:
                if out and out not in output_set:
                    shape_derived.add(out)
        elif node.op_type == "ConstantOfShape":
            val_t = node.attrs.get("value", torch.tensor([0.0], dtype=torch.float32))
            if (not val_t.is_floating_point()
                    and all((not inp or inp in const_names or inp in shape_derived) for inp in node.inputs)):
                for out in node.outputs:
                    if out and out not in output_set:
                        shape_derived.add(out)
            continue
        elif node.inputs and all((not inp or inp in const_names or inp in shape_derived) for inp in node.inputs):
            for out in node.outputs:
                if out and out not in output_set:
                    shape_derived.add(out)
    return shape_derived


class KiramekiOnnxModule(nn.Module):
    """Constant-folded PyTorch module faithfully executing a Kirameki ONNX graph."""

    def __init__(self, onnx_path: Path | str) -> None:
        super().__init__()
        self.onnx_path = Path(onnx_path)
        graph = _parse_onnx_graph(self.onnx_path)
        if len(graph.inputs) != 1:
            raise ValueError(f"expected single state input, got {graph.inputs}")
        self.input_name = graph.inputs[0]
        self.output_names = graph.outputs

        # Constant-fold every subgraph independent of the dynamic input (this
        # pre-dequantizes all weight-only INT8 tensors once at startup).
        const_env: dict[str, torch.Tensor] = dict(graph.initializers)
        active_nodes: list[_OnnxNode] = []
        for node in graph.nodes:
            if node.op_type == "Constant":
                const_env[node.outputs[0]] = node.attrs["value"]
                continue
            if all((not inp or inp in const_env) for inp in node.inputs):
                vals = _eval_node(node, const_env, device=torch.device("cpu"), shape_only_names=set())
                for out_name, val in zip(node.outputs, vals, strict=True):
                    const_env[out_name] = val.contiguous() if isinstance(val, torch.Tensor) else val
            else:
                active_nodes.append(node)

        self.shape_only_names = _find_shape_only_tensors(active_nodes, set(const_env), self.output_names)

        # Keep only constants actually referenced by active nodes or outputs.
        needed_consts: set[str] = set()
        for node in active_nodes:
            for inp in node.inputs:
                if inp and inp in const_env:
                    needed_consts.add(inp)
        for out in self.output_names:
            if out in const_env:
                needed_consts.add(out)

        # Distinguish host-side metadata constants from GPU compute constants.
        meta_arg_positions: dict[str, set[int]] = {
            "Reshape": {1}, "Expand": {1}, "ConstantOfShape": {0},
            "Slice": {1, 2, 3, 4}, "Unsqueeze": {1}, "Squeeze": {1},
            "Split": {1}, "ReduceSum": {1}, "OneHot": {1},
        }
        consumers: dict[str, list[tuple[_OnnxNode, int]]] = {}
        for node in active_nodes:
            for idx, inp in enumerate(node.inputs):
                if inp:
                    consumers.setdefault(inp, []).append((node, idx))

        self._host_consts: dict[str, torch.Tensor] = {}
        self._buf_map: dict[str, str] = {}
        for idx, name in enumerate(sorted(needed_consts)):
            tensor = const_env[name]
            uses = consumers.get(name, [])
            used_on_host = any(
                pos in meta_arg_positions.get(cnode.op_type, ())
                or all(o in self.shape_only_names for o in cnode.outputs)
                for cnode, pos in uses
            )
            used_on_gpu = (name in self.output_names) or any(
                pos not in meta_arg_positions.get(cnode.op_type, ())
                and not all(o in self.shape_only_names for o in cnode.outputs)
                for cnode, pos in uses
            )
            if used_on_host:
                self._host_consts[name] = tensor.cpu().contiguous()
            if used_on_gpu:
                buf_name = f"_kbuf_{idx}"
                self.register_buffer(buf_name, tensor.contiguous())
                self._buf_map[name] = buf_name

        # Compute liveness so dead intermediate tensors are released promptly.
        last_use: dict[str, int] = {}
        for step, node in enumerate(active_nodes):
            for inp in node.inputs:
                if inp:
                    last_use[inp] = step
        protected = set(self.output_names) | set(self._host_consts) | set(self._buf_map) | {self.input_name}
        release_after: list[tuple[str, ...]] = []
        for step, node in enumerate(active_nodes):
            to_drop = tuple(
                inp for inp in set(node.inputs)
                if inp and inp not in protected and last_use.get(inp) == step
            )
            release_after.append(to_drop)

        self._nodes = tuple(active_nodes)
        self._release_after = tuple(release_after)
        self.folded_constants_count = len(const_env)
        self.active_node_count = len(active_nodes)
        self._shape_gpu_cache: dict[tuple[int, str], torch.Tensor] = {}

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gpu_env: dict[str, Any] = {}
        buffers = self._buffers
        for orig_name, buf_name in self._buf_map.items():
            gpu_env[orig_name] = buffers[buf_name]
        host_env: dict[str, Any] = dict(self._host_consts)
        gpu_env[self.input_name] = state
        device = state.device
        shape_only = self.shape_only_names
        batch_size = int(state.shape[0])
        meta_positions = {
            "Reshape": {1}, "Expand": {1}, "ConstantOfShape": {0},
            "Slice": {1, 2, 3, 4}, "Unsqueeze": {1}, "Squeeze": {1},
            "Split": {1}, "ReduceSum": {1}, "OneHot": {1},
        }

        for node, drop in zip(self._nodes, self._release_after, strict=True):
            is_host_node = bool(node.outputs) and all(o in shape_only for o in node.outputs)
            if is_host_node:
                env = host_env
                if node.op_type == "Shape":
                    src = gpu_env.get(node.inputs[0], host_env.get(node.inputs[0]))
                    vals = (torch.tensor(list(src.shape), dtype=torch.int64, device="cpu"),)
                else:
                    vals = _eval_node(node, env, device=torch.device("cpu"), shape_only_names=shape_only)
                for out_name, val in zip(node.outputs, vals, strict=True):
                    host_env[out_name] = val
            else:
                node_ins = {}
                mpos = meta_positions.get(node.op_type, ())
                for pos, inp in enumerate(node.inputs):
                    if not inp:
                        continue
                    if pos in mpos and inp in host_env:
                        node_ins[inp] = host_env[inp]
                    elif inp in gpu_env:
                        node_ins[inp] = gpu_env[inp]
                    else:
                        t = host_env[inp]
                        if device.type == "cuda" and pos not in mpos:
                            cache_key = (batch_size, inp)
                            cached = self._shape_gpu_cache.get(cache_key)
                            if cached is None or cached.device != device:
                                cached = t.to(device)
                                self._shape_gpu_cache[cache_key] = cached
                            t = cached
                        node_ins[inp] = t
                vals = _eval_node(node, node_ins, device=device, shape_only_names=shape_only)
                for out_name, val in zip(node.outputs, vals, strict=True):
                    gpu_env[out_name] = val
            for dead in drop:
                gpu_env.pop(dead, None)
                host_env.pop(dead, None)

        logits = gpu_env[self.output_names[0]]
        value = gpu_env[self.output_names[1]]
        return logits, value

    def specialize_for_batch(self, batch_size: int, device: torch.device) -> nn.Module:
        """Build a flat, zero-graph-break nn.Module specialized to static batch size `B`.

        Resolves all shape/slice/reshape/expand/scalar-gather metadata once at
        capture time so `torch.compile(..., fullgraph=True)` fuses the entire
        network into a single Triton-optimized graph with zero Python dict or
        host-sync overhead.
        """
        dummy = torch.zeros((batch_size, 316), dtype=torch.float32, device=device)
        gpu_env: dict[str, torch.Tensor] = {}
        buffers = self._buffers
        for orig_name, buf_name in self._buf_map.items():
            gpu_env[orig_name] = buffers[buf_name]
        host_env: dict[str, torch.Tensor] = dict(self._host_consts)
        gpu_env[self.input_name] = dummy
        shape_only = self.shape_only_names
        meta_positions = {
            "Reshape": {1}, "Expand": {1}, "ConstantOfShape": {0},
            "Slice": {1, 2, 3, 4}, "Unsqueeze": {1}, "Squeeze": {1},
            "Split": {1}, "ReduceSum": {1}, "OneHot": {1},
        }

        const_tensors: dict[str, torch.Tensor] = {}
        name_to_var: dict[str, str] = {self.input_name: "v_in"}
        var_counter = 0

        def get_var(orig: str, tensor: torch.Tensor) -> str:
            nonlocal var_counter
            if orig in name_to_var:
                return name_to_var[orig]
            v = f"c_{var_counter}"
            var_counter += 1
            const_tensors[v] = tensor.detach().to(device=device).contiguous()
            name_to_var[orig] = v
            return v

        def new_var(orig: str) -> str:
            nonlocal var_counter
            v = f"v_{var_counter}"
            var_counter += 1
            name_to_var[orig] = v
            return v

        lines: list[str] = ["def forward(self, v_in):"]

        for node in self._nodes:
            is_host_node = bool(node.outputs) and all(o in shape_only for o in node.outputs)
            if is_host_node:
                if node.op_type == "Shape":
                    src = gpu_env.get(node.inputs[0], host_env.get(node.inputs[0]))
                    vals = (torch.tensor(list(src.shape), dtype=torch.int64, device="cpu"),)
                else:
                    vals = _eval_node(node, host_env, device=torch.device("cpu"), shape_only_names=shape_only)
                for out_name, val in zip(node.outputs, vals, strict=True):
                    host_env[out_name] = val
                continue

            # Evaluate concretely to track shapes for downstream Shape ops
            node_ins: dict[str, Any] = {}
            mpos = meta_positions.get(node.op_type, ())
            for pos, inp in enumerate(node.inputs):
                if not inp:
                    continue
                if pos in mpos and inp in host_env:
                    node_ins[inp] = host_env[inp]
                elif inp in gpu_env:
                    node_ins[inp] = gpu_env[inp]
                else:
                    t = host_env[inp]
                    node_ins[inp] = t.to(device) if (device.type == "cuda" and pos not in mpos) else t
            vals = _eval_node(node, node_ins, device=device, shape_only_names=shape_only)
            for out_name, val in zip(node.outputs, vals, strict=True):
                gpu_env[out_name] = val

            op = node.op_type
            attrs = node.attrs
            in_t = [node_ins[inp] if inp else None for inp in node.inputs]
            iv = [
                (get_var(inp, in_t[pos]) if (inp and pos not in mpos and inp in node_ins) else None)
                for pos, inp in enumerate(node.inputs)
            ]
            ov = [new_var(o) for o in node.outputs]

            if op == "Identity":
                lines.append(f"    {ov[0]} = {iv[0]}")
            elif op == "ConstantOfShape":
                shape = tuple(_as_int_list(in_t[0]))
                val_t = attrs.get("value", torch.tensor([0.0], dtype=torch.float32))
                fill = val_t.reshape(-1)[0].item()
                lines.append(f"    {ov[0]} = torch.full({shape!r}, {fill!r}, dtype=torch.{str(val_t.dtype).split('.')[-1]}, device=v_in.device)")
            elif op == "Cast":
                dt = str(_ONNX_TO_TORCH_DTYPE[int(attrs["to"])]).split(".")[-1]
                lines.append(f"    {ov[0]} = {iv[0]}.to(dtype=torch.{dt})")
            elif op == "Add":
                lines.append(f"    {ov[0]} = {iv[0]} + {iv[1]}")
            elif op == "Sub":
                lines.append(f"    {ov[0]} = {iv[0]} - {iv[1]}")
            elif op == "Mul":
                lines.append(f"    {ov[0]} = {iv[0]} * {iv[1]}")
            elif op == "Div":
                if not in_t[0].is_floating_point() and not in_t[1].is_floating_point():
                    lines.append(f"    {ov[0]} = torch.div({iv[0]}, {iv[1]}, rounding_mode='trunc')")
                else:
                    lines.append(f"    {ov[0]} = {iv[0]} / {iv[1]}")
            elif op == "Mod":
                fn_mod = "torch.fmod" if int(attrs.get("fmod", 0)) else "torch.remainder"
                lines.append(f"    {ov[0]} = {fn_mod}({iv[0]}, {iv[1]})")
            elif op == "Neg":
                lines.append(f"    {ov[0]} = -{iv[0]}")
            elif op == "Abs":
                lines.append(f"    {ov[0]} = torch.abs({iv[0]})")
            elif op == "Sqrt":
                lines.append(f"    {ov[0]} = torch.sqrt({iv[0]})")
            elif op == "Erf":
                lines.append(f"    {ov[0]} = torch.erf({iv[0]})")
            elif op == "Tanh":
                lines.append(f"    {ov[0]} = torch.tanh({iv[0]})")
            elif op == "Round":
                lines.append(f"    {ov[0]} = torch.round({iv[0]})")
            elif op == "Not":
                lines.append(f"    {ov[0]} = torch.logical_not({iv[0]})")
            elif op == "And":
                lines.append(f"    {ov[0]} = torch.logical_and({iv[0]}, {iv[1]})")
            elif op == "Equal":
                lines.append(f"    {ov[0]} = torch.eq({iv[0]}, {iv[1]})")
            elif op == "Greater":
                lines.append(f"    {ov[0]} = torch.gt({iv[0]}, {iv[1]})")
            elif op == "Where":
                lines.append(f"    {ov[0]} = torch.where({iv[0]}, {iv[1]}, {iv[2]})")
            elif op == "Clip":
                lo = iv[1] if len(iv) > 1 and iv[1] is not None else "None"
                hi = iv[2] if len(iv) > 2 and iv[2] is not None else "None"
                lines.append(f"    {ov[0]} = torch.clamp({iv[0]}, min={lo}, max={hi})")
            elif op == "MatMul":
                lines.append(f"    {ov[0]} = torch.matmul({iv[0]}, {iv[1]})")
            elif op == "Gemm":
                a_expr = f"{iv[0]}.transpose(-1, -2)" if int(attrs.get("transA", 0)) else iv[0]
                b_expr = f"{iv[1]}.transpose(-1, -2)" if int(attrs.get("transB", 0)) else iv[1]
                alpha = float(attrs.get("alpha", 1.0))
                beta = float(attrs.get("beta", 1.0))
                expr = f"torch.matmul({a_expr}, {b_expr})"
                if alpha != 1.0:
                    expr = f"({expr} * {alpha!r})"
                if len(iv) > 2 and iv[2] is not None:
                    c_expr = iv[2] if beta == 1.0 else f"({iv[2]} * {beta!r})"
                    expr = f"{expr} + {c_expr}"
                lines.append(f"    {ov[0]} = {expr}")
            elif op == "Einsum":
                eq = attrs["equation"]
                args = ", ".join(iv)
                lines.append(f"    {ov[0]} = torch.einsum({eq!r}, {args})")
            elif op == "LayerNormalization":
                axis = int(attrs.get("axis", -1))
                eps = float(attrs.get("epsilon", 1e-5))
                norm_shape = tuple(in_t[0].shape[axis:])
                lines.append(f"    {ov[0]} = F.layer_norm({iv[0]}, {norm_shape!r}, weight={iv[1]}, bias={iv[2]}, eps={eps!r})")
            elif op == "Softmax":
                axis = int(attrs.get("axis", -1))
                lines.append(f"    {ov[0]} = F.softmax({iv[0]}, dim={axis})")
            elif op == "Transpose":
                perm = tuple(attrs.get("perm") or reversed(range(in_t[0].ndim)))
                lines.append(f"    {ov[0]} = {iv[0]}.permute({', '.join(map(str, perm))})")
            elif op == "Reshape":
                target_shape = tuple(vals[0].shape)
                lines.append(f"    {ov[0]} = {iv[0]}.reshape({target_shape!r})")
            elif op == "Unsqueeze":
                axes = _as_int_list(in_t[1]) if len(in_t) > 1 else list(attrs["axes"])
                out_rank = in_t[0].ndim + len(axes)
                norm_axes = sorted(a if a >= 0 else a + out_rank for a in axes)
                expr = iv[0]
                for a in norm_axes:
                    expr = f"{expr}.unsqueeze({a})"
                lines.append(f"    {ov[0]} = {expr}")
            elif op == "Squeeze":
                if len(in_t) > 1 and in_t[1] is not None:
                    axes = _as_int_list(in_t[1])
                elif "axes" in attrs:
                    axes = list(attrs["axes"])
                else:
                    axes = None
                if axes is None:
                    lines.append(f"    {ov[0]} = {iv[0]}.squeeze()")
                else:
                    rank = in_t[0].ndim
                    norm_axes = sorted((a if a >= 0 else a + rank for a in axes), reverse=True)
                    expr = iv[0]
                    for a in norm_axes:
                        expr = f"{expr}.squeeze({a})"
                    lines.append(f"    {ov[0]} = {expr}")
            elif op == "Concat":
                axis = int(attrs["axis"])
                lines.append(f"    {ov[0]} = torch.cat(({', '.join(iv)},), dim={axis})")
            elif op == "Slice":
                starts = _as_int_list(in_t[1])
                ends = _as_int_list(in_t[2])
                axes = _as_int_list(in_t[3]) if len(in_t) > 3 and in_t[3] is not None else list(range(len(starts)))
                steps = _as_int_list(in_t[4]) if len(in_t) > 4 and in_t[4] is not None else [1] * len(starts)
                rank = in_t[0].ndim
                slice_parts = [":"] * rank
                neg_step = False
                for axis, st, en, sp in zip(axes, starts, ends, steps, strict=True):
                    dim = axis if axis >= 0 else axis + rank
                    size = in_t[0].shape[dim]
                    if sp <= 0:
                        neg_step = True
                        break
                    s = max(0, min(size, st + size if st < 0 else st))
                    e = max(0, min(size, en + size if en < 0 else en))
                    slice_parts[dim] = f"{s}:{e}" if sp == 1 else f"{s}:{e}:{sp}"
                if neg_step:
                    lines.append(f"    {ov[0]} = _onnx_slice({iv[0]}, {starts!r}, {ends!r}, {axes!r}, {steps!r})")
                else:
                    lines.append(f"    {ov[0]} = {iv[0]}[{', '.join(slice_parts)}]")
            elif op == "Gather":
                axis = int(attrs.get("axis", 0))
                dim = axis if axis >= 0 else axis + in_t[0].ndim
                idx_t = in_t[1]
                if node.inputs[1] in host_env and idx_t.ndim == 0:
                    i = int(idx_t.item())
                    if i < 0:
                        i += in_t[0].shape[dim]
                    lines.append(f"    {ov[0]} = {iv[0]}.select({dim}, {i})")
                else:
                    idx_v = get_var(node.inputs[1], idx_t.to(dtype=torch.long))
                    lines.append(f"    {ov[0]} = _onnx_gather({iv[0]}, {idx_v}, {axis})")
            elif op == "GatherElements":
                axis = int(attrs.get("axis", 0))
                dim = axis if axis >= 0 else axis + in_t[0].ndim
                lines.append(f"    {ov[0]} = torch.gather({iv[0]}, {dim}, {iv[1]}.to(dtype=torch.long))")
            elif op == "Expand":
                target = tuple(vals[0].shape)
                lines.append(f"    {ov[0]} = {iv[0]}.expand({target!r})")
            elif op == "Split":
                axis = int(attrs.get("axis", 0))
                if len(in_t) > 1 and in_t[1] is not None:
                    splits = _as_int_list(in_t[1])
                    lines.append(f"    {', '.join(ov)} = torch.split({iv[0]}, {splits!r}, dim={axis})")
                elif "split" in attrs:
                    lines.append(f"    {', '.join(ov)} = torch.split({iv[0]}, {list(attrs['split'])!r}, dim={axis})")
                else:
                    lines.append(f"    {', '.join(ov)} = torch.chunk({iv[0]}, {len(ov)}, dim={axis})")
            elif op == "OneHot":
                axis = int(attrs.get("axis", -1))
                depth = _as_int(in_t[1])
                lines.append(f"    {ov[0]} = _onnx_onehot({iv[0]}, {depth}, {iv[2]}, {axis})")
            elif op in ("ReduceMax", "ReduceMean", "ReduceSum"):
                axes = list(attrs["axes"]) if "axes" in attrs else (_as_int_list(in_t[1]) if len(in_t) > 1 else None)
                keepdims = bool(int(attrs.get("keepdims", 1)))
                fn_red = {"ReduceMax": "torch.amax", "ReduceMean": "torch.mean", "ReduceSum": "torch.sum"}[op]
                if not axes:
                    lines.append(f"    {ov[0]} = {fn_red}({iv[0]}, keepdim={keepdims!r})")
                else:
                    lines.append(f"    {ov[0]} = {fn_red}({iv[0]}, dim={tuple(axes)!r}, keepdim={keepdims!r})")
            else:
                raise NotImplementedError(f"specialize_for_batch: unsupported op {op}")

        # Inject self.<const_var> lookups at top of function
        preamble = [f"    {cname} = self.{cname}" for cname in const_tensors]
        lines[1:1] = preamble
        out0 = name_to_var[self.output_names[0]]
        out1 = name_to_var[self.output_names[1]]
        lines.append(f"    return {out0}, {out1}")

        source = "\n".join(lines)
        ns: dict[str, Any] = {
            "torch": torch,
            "F": F,
            "_onnx_slice": _onnx_slice,
            "_onnx_gather": _onnx_gather,
            "_onnx_onehot": _onnx_onehot,
        }
        exec(compile(source, f"<kirameki_onnx_B{batch_size}>", "exec"), ns)
        forward_fn = ns["forward"]

        class _SpecializedKirameki(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                for cname, tensor in const_tensors.items():
                    self.register_buffer(cname, tensor)

            forward = forward_fn

        return _SpecializedKirameki().to(device).eval()


# ---------------------------------------------------------------------------
# Bucketed CUDA Graph + torch.compile evaluator with GPU legal-action softmax
# ---------------------------------------------------------------------------

def _segment_softmax_gpu(
    logits: torch.Tensor,
    legal_ids: torch.Tensor,
    counts: torch.Tensor,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather legal logits and compute numerically stable per-row softmax on GPU.

    Returns `(legal_logits, legal_priors)` both of shape `[M]`.
    """
    row_ids = torch.repeat_interleave(
        torch.arange(rows, device=logits.device, dtype=torch.long), counts
    )
    legal_logits = logits[row_ids, legal_ids.to(dtype=torch.long)]
    # Segment max via scatter_reduce (numerically identical to JS loop)
    row_max = torch.full((rows,), -float("inf"), device=logits.device, dtype=legal_logits.dtype)
    row_max.scatter_reduce_(0, row_ids, legal_logits, reduce="amax", include_self=True)
    shifted = torch.exp(legal_logits - row_max[row_ids])
    row_sum = torch.zeros((rows,), device=logits.device, dtype=legal_logits.dtype)
    row_sum.scatter_add_(0, row_ids, shifted)
    priors = shifted / row_sum[row_ids]
    return legal_logits, priors


@dataclass(slots=True)
class _CudaGraphBucket:
    batch_size: int
    static_state: torch.Tensor
    static_logits: torch.Tensor
    static_value: torch.Tensor
    graph: torch.cuda.CUDAGraph
    module: Any  # Keep specialized/compiled module buffers alive for graph lifetime!


@dataclass(slots=True)
class KiramekiTorchStats:
    batches: int = 0
    rows: int = 0
    padded_rows: int = 0
    max_rows: int = 0
    inference_seconds: float = 0.0
    compile_seconds: float = 0.0
    graph_captures: int = 0
    graph_replays: int = 0
    eager_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "batches": self.batches,
            "rows": self.rows,
            "padded_rows": self.padded_rows,
            "max_rows": self.max_rows,
            "inference_ms": self.inference_seconds * 1000.0,
            "compile_seconds": self.compile_seconds,
            "graph_captures": self.graph_captures,
            "graph_replays": self.graph_replays,
            "eager_calls": self.eager_calls,
        }


class KiramekiTorchEvaluator:
    """Fast bucketed PyTorch evaluator for Kirameki ONNX models (宝神 / 宝凰)."""

    def __init__(
        self,
        onnx_path: Path | str,
        *,
        device: str = "cuda",
        state_dim: int = 316,
        batch_buckets: Sequence[int] = (32, 64, 128, 256, 512, 1024),
        compile_mode: str | None = "cudagraph",
        precision: str = "float32",
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.device = torch.device(device)
        self.state_dim = int(state_dim)
        self.batch_buckets = tuple(sorted(set(int(b) for b in batch_buckets)))
        self.compile_mode = compile_mode
        self.precision = normalize_precision(precision)
        self.stats = KiramekiTorchStats()

        self.module = KiramekiOnnxModule(self.onnx_path).to(self.device).eval()
        self._compiled: dict[int, Any] = {}
        self._graphs: dict[int, _CudaGraphBucket] = {}
        self._use_cuda = self.device.type == "cuda"
        self._amp_dtype = (
            torch.bfloat16 if self.precision == "bfloat16"
            else torch.float16 if self.precision == "float16"
            else None
        )
        # Reusable pinned host staging buffers for zero-overhead H2D copies
        max_b = self.batch_buckets[-1] if self.batch_buckets else 256
        self._host_state = (
            torch.empty((max_b, self.state_dim), dtype=torch.float32, pin_memory=True)
            if self._use_cuda else None
        )
        self.host_state_numpy: np.ndarray | None = (
            self._host_state.numpy() if self._host_state is not None else None
        )
        self.max_staged_rows: int = max_b if self._host_state is not None else 0

    def _bucket_for(self, rows: int) -> int | None:
        if not self._use_cuda or not self.batch_buckets or self.compile_mode is None:
            return None
        for b in self.batch_buckets:
            if rows <= b:
                return b
        return None

    def _run_module_with_precision(
        self, mod: nn.Module, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.precision == "tf32":
            with _tf32_enabled():
                return mod(state)
        if self._amp_dtype is not None and self._use_cuda:
            with torch.autocast(device_type="cuda", dtype=self._amp_dtype):
                logits, value = mod(state)
            return logits.float(), value.float()
        return mod(state)

    def _run_forward_raw(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._run_module_with_precision(self.module, state)

    def _get_or_capture_bucket(self, bucket: int) -> _CudaGraphBucket:
        cached = self._graphs.get(bucket)
        if cached is not None:
            return cached
        started = time.perf_counter()
        static_state = torch.zeros((bucket, self.state_dim), dtype=torch.float32, device=self.device)

        specialized = self.module.specialize_for_batch(bucket, self.device)
        if self.compile_mode in ("inductor-cudagraph", "compiled-cudagraph"):
            compiled = self._compiled.get(bucket)
            if compiled is None:
                compiled = torch.compile(specialized, fullgraph=True, dynamic=False, mode="default")
                self._compiled[bucket] = compiled
            target_mod = compiled
        else:
            target_mod = specialized

        def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self._run_module_with_precision(target_mod, x)

        # Warmup on a side stream before CUDA Graph capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                fn(static_state)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            static_logits, static_value = fn(static_state)
        torch.cuda.synchronize(self.device)

        entry = _CudaGraphBucket(bucket, static_state, static_logits, static_value, graph, target_mod)
        self._graphs[bucket] = entry
        self.stats.graph_captures += 1
        self.stats.compile_seconds += time.perf_counter() - started
        return entry

    def warmup(self, buckets: Sequence[int] | None = None) -> float:
        if not self._use_cuda or self.compile_mode is None:
            return 0.0
        started = time.perf_counter()
        for bucket in (buckets if buckets is not None else self.batch_buckets):
            self._get_or_capture_bucket(int(bucket))
        return time.perf_counter() - started

    def _forward_gpu(self, states_np: np.ndarray | None, rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
        n = int(states_np.shape[0]) if states_np is not None else int(rows)
        bucket = self._bucket_for(n)
        if bucket is not None:
            entry = self._get_or_capture_bucket(bucket)
            assert self._host_state is not None
            if states_np is not None:
                self._host_state[:n].copy_(torch.from_numpy(states_np))
            entry.static_state[:n].copy_(self._host_state[:n], non_blocking=True)
            entry.graph.replay()
            self.stats.graph_replays += 1
            return entry.static_logits[:n], entry.static_value[:n], bucket

        self.stats.eager_calls += 1
        if states_np is None:
            assert self._host_state is not None
            t = self._host_state[:n].to(device=self.device, dtype=torch.float32, non_blocking=self._use_cuda)
        else:
            t = torch.from_numpy(states_np).to(device=self.device, dtype=torch.float32, non_blocking=self._use_cuda)
        logits, value = self._run_forward_raw(t)
        return logits, value, n

    @torch.inference_mode()
    def evaluate_raw(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Full `(logits[B, 3049], value[B])` evaluation for verification/tests."""
        states_np = np.ascontiguousarray(states, dtype=np.float32)
        if states_np.ndim != 2 or states_np.shape[1] != self.state_dim:
            raise ValueError(f"expected states shape [B, {self.state_dim}], got {states_np.shape}")
        started = time.perf_counter()
        rows = states_np.shape[0]
        logits, value, padded = self._forward_gpu(states_np)
        out_logits = logits.detach().cpu().numpy()
        out_value = value.detach().cpu().numpy()
        self.stats.inference_seconds += time.perf_counter() - started
        self.stats.batches += 1
        self.stats.rows += rows
        self.stats.padded_rows += padded
        self.stats.max_rows = max(self.stats.max_rows, rows)
        return out_logits, out_value

    def _finish_legal(
        self,
        logits: torch.Tensor,
        value: torch.Tensor,
        legal_np: np.ndarray,
        offsets_np: np.ndarray,
        rows: int,
        padded: int,
        return_logits: bool,
        started: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        counts_np = np.diff(offsets_np).astype(np.int64, copy=False)
        legal_t = torch.from_numpy(legal_np).to(device=self.device, non_blocking=self._use_cuda)
        counts_t = torch.from_numpy(counts_np).to(device=self.device, non_blocking=self._use_cuda)
        legal_logits, priors = _segment_softmax_gpu(logits, legal_t, counts_t, rows)
        chosen = legal_logits if return_logits else priors
        # Pack scores and values into one contiguous D2H transfer + single sync!
        m = int(chosen.shape[0])
        packed = torch.cat((chosen, value.reshape(rows))).detach().cpu().numpy()
        out_scores = packed[:m]
        out_values = packed[m:]
        self.stats.inference_seconds += time.perf_counter() - started
        self.stats.batches += 1
        self.stats.rows += rows
        self.stats.padded_rows += padded
        self.stats.max_rows = max(self.stats.max_rows, rows)
        return out_scores, out_values

    @torch.inference_mode()
    def evaluate_legal_staged(
        self,
        rows: int,
        legal_ids: np.ndarray,
        offsets: np.ndarray,
        *,
        return_logits: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate `rows` states already copied directly into `self.host_state_numpy[:rows]`."""
        if rows == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        started = time.perf_counter()
        legal_np = np.ascontiguousarray(legal_ids, dtype=np.int32)
        offsets_np = np.ascontiguousarray(offsets, dtype=np.int32)
        logits, value, padded = self._forward_gpu(None, rows=rows)
        return self._finish_legal(logits, value, legal_np, offsets_np, rows, padded, return_logits, started)

    @torch.inference_mode()
    def evaluate_legal(
        self,
        states: np.ndarray,
        legal_ids: np.ndarray,
        offsets: np.ndarray,
        *,
        return_logits: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run forward pass and gather/softmax legal actions on GPU.

        Returns `(priors_or_legal_logits[M], values[B])` as contiguous float32
        NumPy arrays, avoiding copying the full `[B, 3049]` logits tensor.
        """
        states_np = np.ascontiguousarray(states, dtype=np.float32)
        legal_np = np.ascontiguousarray(legal_ids, dtype=np.int32)
        offsets_np = np.ascontiguousarray(offsets, dtype=np.int32)
        rows = int(states_np.shape[0])
        if rows == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        started = time.perf_counter()

        # If rows exceeds largest bucket, chunk cleanly across max bucket.
        max_bucket = self.batch_buckets[-1] if (self._use_cuda and self.batch_buckets and self.compile_mode is not None) else 0
        if max_bucket and rows > max_bucket:
            out_scores = np.empty(legal_np.shape[0], dtype=np.float32)
            out_values = np.empty(rows, dtype=np.float32)
            for start in range(0, rows, max_bucket):
                stop = min(rows, start + max_bucket)
                l_start = int(offsets_np[start])
                l_stop = int(offsets_np[stop])
                sub_offsets = offsets_np[start : stop + 1] - l_start
                sub_scores, sub_values = self.evaluate_legal(
                    states_np[start:stop],
                    legal_np[l_start:l_stop],
                    sub_offsets,
                    return_logits=return_logits,
                )
                out_scores[l_start:l_stop] = sub_scores
                out_values[start:stop] = sub_values
            return out_scores, out_values

        logits, value, padded = self._forward_gpu(states_np)
        return self._finish_legal(logits, value, legal_np, offsets_np, rows, padded, return_logits, started)
