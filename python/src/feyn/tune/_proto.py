"""The protobuf wire format the Tune API uses for forward/backward and sampling.

Hand-written for the few messages involved (field numbers from the
server's schema), so feyn.tune needs no protobuf runtime:

    ForwardBackwardRequest {1 model_id, 2 seq_id, 3 data: Datum[], 4 loss_fn,
                            5 loss_fn_config: map<string,double>, 6 forward_only,
                            7 loss_fn_config_v2: map<string,{1 number | 2 text}>}
    Datum {1 model_input: Chunk[], 2 loss_fn_inputs: map<string,Tensor>}
    Chunk {1 encoded_text: {1 tokens: int32 LE bytes} | 2 image: {1 data, 2 format, 3 expected_tokens}}
    Tensor {1 dense: bytes, 3 dtype, 4 shape: int64[]}
    ForwardBackwardOutput {1 loss_fn_output_type, 2 loss_fn_outputs: ArrayRecord[],
                           3 metrics: map<string,double>}
    ArrayRecord {1 type_tag, 2 fields: map<string,BatchedTensor>, 3 num_datums}
    BatchedTensor {1 data, 2 offsets: int64 LE byte offsets, 3 dtype, 4 trailing_shape}
    SampleResponse {1 sequences: SampledSequence[], 2 prompt_logprobs: f32 bytes,
                    4 prompt_cache_hit_tokens}
    SampledSequence {1 stop_reason, 2 tokens: int32 bytes, 3 logprobs: f32 bytes}
"""

import math
import struct
import sys
from array import array
from collections.abc import Iterator
from typing import Any

from feyn.tune.types import (
    Datum,
    EncodedTextChunk,
    ForwardBackwardOutput,
    ImageChunk,
    SampledSequence,
    SampleResponse,
    StopReason,
    TensorData,
    TensorDtype,
)

CONTENT_TYPE = "application/x-protobuf"

DTYPE_FLOAT32, DTYPE_INT64, DTYPE_INT32, DTYPE_BFLOAT16 = 1, 2, 3, 4
_DTYPE_CODE = {"float32": "f", "int64": "q"}
_PROTO_DTYPE = {"float32": DTYPE_FLOAT32, "int64": DTYPE_INT64}
_STOP_REASONS: dict[int, StopReason] = {0: "stop", 1: "length"}

VARINT, I64, LEN, I32 = 0, 1, 2, 5


def _array_bytes(code: str, values: list[int] | list[float]) -> bytes:
    packed = array(code, values)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def _array_from(code: str, data: bytes) -> list[Any]:
    values = array(code)
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tolist()


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _tag(number: int, wire: int) -> bytes:
    return _varint(number << 3 | wire)


def _len_field(number: int, payload: bytes) -> bytes:
    return _tag(number, LEN) + _varint(len(payload)) + payload


def _str_field(number: int, value: str) -> bytes:
    return _len_field(number, value.encode()) if value else b""


def _int_field(number: int, value: int) -> bytes:
    return _tag(number, VARINT) + _varint(value) if value else b""


def _double_field(number: int, value: float) -> bytes:
    return _tag(number, I64) + struct.pack("<d", value)


def _tensor(td: TensorData) -> bytes:
    if td.dtype not in _DTYPE_CODE:
        raise ValueError(f"unsupported tensor dtype {td.dtype!r}")
    out = _len_field(1, _array_bytes(_DTYPE_CODE[td.dtype], list(td.data)))
    out += _int_field(3, _PROTO_DTYPE[td.dtype])
    if td.shape:
        out += _len_field(4, b"".join(_varint(dim) for dim in td.shape))
    return out


def _chunk(chunk: EncodedTextChunk | ImageChunk) -> bytes:
    if isinstance(chunk, ImageChunk):
        image = _len_field(1, chunk.data) + _str_field(2, chunk.format)
        if chunk.expected_tokens is not None:
            image += _tag(3, VARINT) + _varint(chunk.expected_tokens)
        return _len_field(2, image)
    return _len_field(1, _len_field(1, _array_bytes("i", chunk.tokens)))


def _datum(datum: Datum) -> bytes:
    out = b"".join(_len_field(1, _chunk(chunk)) for chunk in datum.model_input.chunks)
    for name, td in datum.loss_fn_inputs.items():
        out += _len_field(2, _str_field(1, name) + _len_field(2, _tensor(td)))
    return out


def encode_forward_backward(
    model_id: str,
    data: list[Datum],
    loss_fn: str,
    loss_fn_config: dict[str, float | str] | None = None,
    seq_id: int | None = None,
    forward_only: bool = False,
) -> bytes:
    out = _str_field(1, model_id) + _int_field(2, seq_id or 0)
    out += b"".join(_len_field(3, _datum(datum)) for datum in data)
    out += _str_field(4, loss_fn)
    for key, value in (loss_fn_config or {}).items():
        if isinstance(value, str):
            out += _len_field(7, _str_field(1, key) + _len_field(2, _str_field(2, value)))
        else:
            out += _len_field(5, _str_field(1, key) + _double_field(2, float(value)))
            out += _len_field(7, _str_field(1, key) + _len_field(2, _double_field(1, float(value))))
    return out + _int_field(6, int(forward_only))


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def _fields(buf: bytes) -> Iterator[tuple[int, int, int | bytes]]:
    pos = 0
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == VARINT:
            value, pos = _read_varint(buf, pos)
        elif wire == I64:
            value, pos = buf[pos : pos + 8], pos + 8
        elif wire == LEN:
            size, pos = _read_varint(buf, pos)
            value, pos = buf[pos : pos + size], pos + size
        elif wire == I32:
            value, pos = buf[pos : pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield number, wire, value


def _as_int(value: int | bytes) -> int:
    if isinstance(value, bytes):
        raise TypeError("expected a varint protobuf field")
    return value


def _as_bytes(value: int | bytes) -> bytes:
    if isinstance(value, int):
        raise TypeError("expected a length-delimited protobuf field")
    return value


def _int64s(wire: int, value: int | bytes) -> list[int]:
    if wire == VARINT:
        return [_signed(_as_int(value))]
    packed = _as_bytes(value)
    out: list[int] = []
    pos = 0
    while pos < len(packed):
        item, pos = _read_varint(packed, pos)
        out.append(_signed(item))
    return out


def _signed(value: int) -> int:
    return value - (1 << 64) if value >= 1 << 63 else value


def _float(wire: int, value: bytes) -> float:
    return struct.unpack("<d" if wire == I64 else "<f", value)[0]


def _map_entry(buf: bytes) -> tuple[str, int, int | bytes]:
    key, wire, value = "", VARINT, 0
    for number, w, v in _fields(buf):
        if number == 1:
            key = _as_bytes(v).decode()
        elif number == 2:
            wire, value = w, v
    return key, wire, value


def _batched(buf: bytes) -> tuple[list[list[float] | list[int]], TensorDtype, list[int]]:
    data, offsets, dtype, trailing = b"", b"", DTYPE_FLOAT32, []
    for number, wire, value in _fields(buf):
        if number == 1:
            data = _as_bytes(value)
        elif number == 2:
            offsets = _as_bytes(value)
        elif number == 3:
            dtype = _as_int(value)
        elif number == 4:
            trailing += _int64s(wire, value)
    flat: list[float] | list[int]
    name: TensorDtype
    if dtype == DTYPE_FLOAT32:
        flat, size, name = _array_from("f", data), 4, "float32"
    elif dtype == DTYPE_INT64:
        flat, size, name = _array_from("q", data), 8, "int64"
    elif dtype == DTYPE_INT32:
        flat, size, name = _array_from("i", data), 4, "int64"
    elif dtype == DTYPE_BFLOAT16:
        flat = [struct.unpack("<f", struct.pack("<I", bits << 16))[0] for bits in _array_from("H", data)]
        size, name = 2, "float32"
    else:
        raise ValueError(f"unsupported tensor dtype {dtype}")
    bounds = _array_from("q", offsets)
    per_datum = [flat[bounds[i] // size : bounds[i + 1] // size] for i in range(len(bounds) - 1)]
    return per_datum, name, trailing


def decode_forward_backward_output(buf: bytes) -> ForwardBackwardOutput:
    type_tag = ""
    metrics: dict[str, float] = {}
    records: list[bytes] = []
    for number, wire, value in _fields(buf):
        if number == 1:
            type_tag = _as_bytes(value).decode()
        elif number == 2:
            records.append(_as_bytes(value))
        elif number == 3:
            key, w, v = _map_entry(_as_bytes(value))
            metrics[key] = _float(w, _as_bytes(v)) if v else 0.0
    outputs: list[dict[str, TensorData]] = []
    for record in records:
        fields: dict[str, tuple[list[list[float] | list[int]], TensorDtype, list[int]]] = {}
        num_datums = 0
        for number, _, value in _fields(record):
            if number == 2:
                key, _, tensor = _map_entry(_as_bytes(value))
                fields[key] = _batched(_as_bytes(tensor))
            elif number == 3:
                num_datums = _as_int(value)
        if not num_datums and fields:
            num_datums = len(next(iter(fields.values()))[0])
        for i in range(num_datums):
            datum: dict[str, TensorData] = {}
            for key, (per_datum, dtype, trailing) in fields.items():
                values = per_datum[i]
                inner = math.prod(trailing) if trailing else 1
                datum[key] = TensorData(values, dtype, [len(values) // inner if inner else 0, *trailing])
            outputs.append(datum)
    return ForwardBackwardOutput(type_tag.rsplit(":", 1)[-1] or "ArrayRecord", outputs, metrics)


def decode_sample_response(buf: bytes) -> SampleResponse:
    sequences: list[SampledSequence] = []
    prompt_logprobs: list[float | None] | None = None
    cache_hits = 0
    for number, _, value in _fields(buf):
        if number == 1:
            stop, tokens, logprobs = 0, [], None
            for n, _, v in _fields(_as_bytes(value)):
                if n == 1:
                    stop = _as_int(v)
                elif n == 2:
                    tokens = _array_from("i", _as_bytes(v))
                elif n == 3:
                    logprobs = _array_from("f", _as_bytes(v))
            sequences.append(SampledSequence(_STOP_REASONS.get(stop, "stop"), tokens, logprobs))
        elif number == 2 and value:
            prompt_logprobs = [None if math.isnan(lp) else lp for lp in _array_from("f", _as_bytes(value))]
        elif number == 4:
            cache_hits = _as_int(value)
    return SampleResponse(sequences, prompt_logprobs, cache_hits)
