"""Reader for Audacity 3.x ``.aup3`` projects.

An ``.aup3`` file is a SQLite database. Audio lives in the ``sampleblocks``
table; the project structure lives in ``project`` as two binary blobs, ``dict``
and ``doc``, written by Audacity's ``ProjectSerializer``. The blobs encode what
older Audacity versions wrote as XML.

Wire format, reverse-engineered from ``ProjectSerializer.cpp`` and verified
against projects written by Audacity 3.7.8::

    dict : stream of FT_Name records mapping a uint16 field id -> field name
    doc  : stream of typed records referring to those ids

Field type byte, in enum order::

    0  FT_CharSize   uint8  bytes per character for following strings
    1  FT_StartTag   uint16 id
    2  FT_EndTag     uint16 id
    3  FT_String     uint16 id, uint32 byte length, encoded text
    4  FT_Int        uint16 id, int32
    5  FT_Bool       uint16 id, uint8
    6  FT_Long       uint16 id, int32
    7  FT_LongLong   uint16 id, int64
    8  FT_SizeT      uint16 id, uint32
    9  FT_Float      uint16 id, float32, int32 digits
    10 FT_Double     uint16 id, float64, int32 digits
    11 FT_Data       uint32 byte length, payload
    12 FT_Raw        uint32 byte length, payload
    13 FT_Push       (no payload) save char size
    14 FT_Pop        (no payload) restore char size
    15 FT_Name       uint16 id, uint16 byte length, encoded name

Note that ``FT_CharSize`` carries a single byte and ``FT_SizeT`` a 32-bit value,
both of which differ from what the enum names suggest.
"""

from __future__ import annotations

import sqlite3
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

(FT_CharSize, FT_StartTag, FT_EndTag, FT_String, FT_Int, FT_Bool, FT_Long,
 FT_LongLong, FT_SizeT, FT_Float, FT_Double, FT_Data, FT_Raw, FT_Push,
 FT_Pop, FT_Name) = range(16)

#: Audacity ``sampleformat`` codes -> (numpy dtype, divisor to reach [-1, 1]).
SAMPLE_FORMATS = {
    262159: ("<f4", 1.0),          # float32
    196610: ("<i4", 2 ** 31),      # int24 stored in int32
    131073: ("<i2", 2 ** 15),      # int16
}


@dataclass
class Node:
    """One element of the reconstructed project tree."""

    tag: str
    attrs: dict[str, Any] = field(default_factory=dict)
    children: list["Node"] = field(default_factory=list)

    def find(self, tag: str) -> list["Node"]:
        return [c for c in self.children if c.tag == tag]

    def first(self, tag: str) -> "Node | None":
        got = self.find(tag)
        return got[0] if got else None


def _decode(raw: bytes, charsize: int) -> str:
    return raw.decode("utf-16-le" if charsize == 2 else "utf-8", "replace")


def parse_dict(blob: bytes) -> dict[int, str]:
    """Map field ids to field names."""
    names: dict[int, str] = {}
    i, charsize = 0, 2
    while i < len(blob):
        kind = blob[i]
        i += 1
        if kind == FT_CharSize:
            charsize = blob[i]
            i += 1
        elif kind == FT_Name:
            fid, nbytes = struct.unpack_from("<HH", blob, i)
            i += 4
            names[fid] = _decode(blob[i:i + nbytes], charsize)
            i += nbytes
        else:
            raise ValueError(f"unexpected field type {kind} at dict offset {i - 1}")
    return names


def parse_doc(blob: bytes, names: dict[int, str]) -> Node:
    """Rebuild the project tree from the binary document blob."""
    root = Node("ROOT")
    stack = [root]
    charsize = [2]
    i = 0
    while i < len(blob):
        kind = blob[i]
        i += 1
        if kind == FT_CharSize:
            charsize[0] = blob[i]
            i += 1
        elif kind == FT_StartTag:
            fid = struct.unpack_from("<H", blob, i)[0]
            i += 2
            node = Node(names.get(fid, str(fid)))
            stack[-1].children.append(node)
            stack.append(node)
        elif kind == FT_EndTag:
            i += 2
            if len(stack) > 1:
                stack.pop()
        elif kind == FT_String:
            fid, nbytes = struct.unpack_from("<HI", blob, i)
            i += 6
            stack[-1].attrs[names.get(fid, str(fid))] = _decode(blob[i:i + nbytes], charsize[0])
            i += nbytes
        elif kind in (FT_Int, FT_Long):
            fid, val = struct.unpack_from("<Hi", blob, i)
            i += 6
            stack[-1].attrs[names.get(fid, str(fid))] = val
        elif kind == FT_Bool:
            fid, val = struct.unpack_from("<HB", blob, i)
            i += 3
            stack[-1].attrs[names.get(fid, str(fid))] = bool(val)
        elif kind == FT_LongLong:
            fid, val = struct.unpack_from("<Hq", blob, i)
            i += 10
            stack[-1].attrs[names.get(fid, str(fid))] = val
        elif kind == FT_SizeT:
            fid, val = struct.unpack_from("<HI", blob, i)
            i += 6
            stack[-1].attrs[names.get(fid, str(fid))] = val
        elif kind == FT_Float:
            fid, val, _digits = struct.unpack_from("<Hfi", blob, i)
            i += 10
            stack[-1].attrs[names.get(fid, str(fid))] = val
        elif kind == FT_Double:
            fid, val, _digits = struct.unpack_from("<Hdi", blob, i)
            i += 14
            stack[-1].attrs[names.get(fid, str(fid))] = val
        elif kind in (FT_Data, FT_Raw):
            nbytes = struct.unpack_from("<I", blob, i)[0]
            i += 4 + nbytes
        elif kind == FT_Push:
            charsize.insert(0, charsize[0])
        elif kind == FT_Pop:
            if len(charsize) > 1:
                charsize.pop(0)
        else:
            raise ValueError(f"unexpected field type {kind} at doc offset {i - 1}")
    return root


def read_project(path: str) -> tuple[Node, dict[int, tuple[int, bytes]]]:
    """Return the project tree and ``{blockid: (sampleformat, raw bytes)}``."""
    con = sqlite3.connect(path)
    try:
        blob_dict, blob_doc = con.execute("select dict, doc from project").fetchone()
        tree = parse_doc(blob_doc, parse_dict(blob_dict))
        blocks = {
            bid: (fmt, raw)
            for bid, fmt, raw in con.execute(
                "select blockid, sampleformat, samples from sampleblocks"
            )
        }
    finally:
        con.close()
    return tree, blocks


def block_samples(blocks: dict[int, tuple[int, bytes]], blockid: int) -> np.ndarray:
    """Decode one sample block to float64 in [-1, 1]."""
    fmt, raw = blocks[blockid]
    if fmt not in SAMPLE_FORMATS:
        raise ValueError(f"unsupported Audacity sampleformat {fmt}")
    dtype, divisor = SAMPLE_FORMATS[fmt]
    return np.frombuffer(raw, dtype=np.dtype(dtype)).astype(np.float64) / divisor
