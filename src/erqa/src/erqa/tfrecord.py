"""Read ``tf.train.Example`` records from a TFRecord file without TensorFlow.

Only what ERQA needs: uncompressed files, and ``bytes_list`` and ``int64_list``
features. Record checksums are not verified here because the adapter checks the
SHA-256 of the whole file first.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    """Yield (field number, value) of a protobuf message."""
    pos = 0
    while pos < len(data):
        tag, pos = _varint(data, pos)
        wire_type = tag & 7
        if wire_type == 0:
            value, pos = _varint(data, pos)
        elif wire_type == 2:
            size, pos = _varint(data, pos)
            value = data[pos : pos + size]
            pos += size
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        yield tag >> 3, value


def _feature(data: bytes) -> list:
    """Values of a ``tf.train.Feature`` (bytes_list = 1, int64_list = 3)."""
    values: list = []
    for kind, body in _fields(data):
        if kind == 1:
            values.extend(value for _, value in _fields(body))
        elif kind == 3:
            for _, value in _fields(body):
                if isinstance(value, int):
                    values.append(value)
                else:  # packed
                    pos = 0
                    while pos < len(value):
                        item, pos = _varint(value, pos)
                        values.append(item)
        else:
            raise ValueError(f"unsupported feature kind {kind}")
    return values


def parse_example(record: bytes) -> dict[str, list]:
    """Return the features of a serialized ``tf.train.Example``."""
    features: dict[str, list] = {}
    for _, body in _fields(record):  # Example.features
        for _, entry in _fields(body):  # Features.feature map entries
            item = dict(_fields(entry))
            features[item[1].decode("utf-8")] = _feature(item.get(2, b""))
    return features


def read_records(data: bytes) -> Iterator[bytes]:
    pos = 0
    while pos < len(data):
        (size,) = struct.unpack_from("<Q", data, pos)
        start = pos + 12  # 8-byte length and 4-byte checksum
        if start + size + 4 > len(data):
            raise ValueError("truncated TFRecord file")
        yield data[start : start + size]
        pos = start + size + 4
