# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Numeric variables of a MATLAB v7.3 MAT-file (HDF5), read without h5py.

``scipy.io.loadmat`` refuses v7.3 files; Octave 8.4 (and so Dynare under Octave) reads them, e.g. Dynare's test data
``occbin/filter/dataobsfile.mat``.  This reader covers what MATLAB writes for numeric arrays: the superblock of version 0 or 1,
groups as symbol tables (B-tree version 1, local heap), version 1 object headers (with continuation blocks), version 3 data
layouts (compact, contiguous, chunked with shuffle and deflate) and structs of such arrays.  Anything else (cells, strings, object references,
newer layouts) is not read: the variable is left out of the result, and a file with no readable variable is an error.  Returned arrays have MATLAB's dimensions (HDF5 stores them in reverse order).
"""
from __future__ import annotations

import struct
import numpy as np

__all__ = ["read_mat73", "is_mat73"]

_SIG = b"\x89HDF\r\n\x1a\n"


def is_mat73(path) -> bool:
    with open(path, "rb") as f:
        head = f.read(512 + 8)
    return head[:5] == b"MATLA" and b"MAT-file, Platform" in head[:128] and head[512:520] == _SIG


class _Unsupported(Exception):
    pass


class _File:
    def __init__(self, data: bytes):
        self.d = data
        base = data.find(_SIG)
        if base < 0:
            raise ValueError("not an HDF5 file")
        self.base = base
        ver = data[base + 8]
        if ver not in (0, 1):
            raise _Unsupported(f"HDF5 superblock version {ver}")
        self.so, self.sl = data[base + 13], data[base + 14]
        if (self.so, self.sl) != (8, 8):
            raise _Unsupported("HDF5 files with other than 8-byte offsets and lengths")
        p = base + 24 if ver == 0 else base + 28       # version 1 has 4 more bytes (indexed storage K) after the flags
        _b, _free, _eof, _drv = struct.unpack_from("<4Q", data, p)
        self.base_addr = _b                          # the file offset of the superblock (the user block is 512 bytes in MATLAB files)
        self.root = self._entry(p + 32)

    def u(self, fmt, off):
        return struct.unpack_from(fmt, self.d, off)

    def _entry(self, off):
        name_off, hdr, cache = struct.unpack_from("<QQI", self.d, off)
        scratch = off + 24
        return dict(name=name_off, hdr=self.base_addr + hdr, cache=cache, scratch=scratch)

    # ---- object headers (version 1)
    def messages(self, hdr):
        d = self.d
        if d[hdr] != 1:
            raise _Unsupported(f"object header version {d[hdr]}")
        nmsg, = struct.unpack_from("<H", d, hdr + 2)
        size, = struct.unpack_from("<I", d, hdr + 8)
        blocks = [(hdr + 16, size)]
        out = []
        while blocks and len(out) < nmsg + 64:
            off, ln = blocks.pop(0)
            end = off + ln
            while off + 8 <= end:
                t, sz, fl = struct.unpack_from("<HHB", d, off)
                body = off + 8
                if t == 0x10:                                   # continuation
                    co, cl = struct.unpack_from("<QQ", d, body)
                    blocks.append((self.base_addr + co, cl))
                elif t != 0:
                    out.append((t, d[body:body + sz]))
                off = body + sz
        return out

    # ---- groups
    def children(self, hdr):
        """{name: object header address} of the group whose object header is at ``hdr`` (symbol table)."""
        for t, body in self.messages(hdr):
            if t == 0x11:
                bt, hp = struct.unpack_from("<QQ", body, 0)
                break
        else:
            return None
        heap = self.base_addr + hp
        if self.d[heap:heap + 4] != b"HEAP":
            raise _Unsupported("local heap")
        seg = self.base_addr + struct.unpack_from("<Q", self.d, heap + 24)[0]
        out = {}
        self._walk_group(self.base_addr + bt, seg, out)
        return out

    def _walk_group(self, node, seg, out):
        d = self.d
        if d[node:node + 4] != b"TREE":
            raise _Unsupported("group B-tree")
        typ, level, used = struct.unpack_from("<BBH", d, node + 4)
        p = node + 24 + 8                                       # skip the first key
        for _ in range(used):
            child, = struct.unpack_from("<Q", d, p)
            child += self.base_addr
            if level > 0:
                self._walk_group(child, seg, out)
            else:
                if d[child:child + 4] != b"SNOD":
                    raise _Unsupported("symbol node")
                n, = struct.unpack_from("<H", d, child + 6)
                for k in range(n):
                    e = self._entry(child + 8 + 40 * k)
                    s = seg + e["name"]
                    out[d[s:d.index(b"\0", s)].decode("utf-8", "replace")] = e["hdr"]
            p += 16

    # ---- datasets
    def dataset(self, hdr):
        shape = dtype = layout = None
        cls, filters, empty = None, [], False
        for t, body in self.messages(hdr):
            if t == 0x01:
                ver = body[0]
                nd = body[1]
                if ver == 1:
                    shape = struct.unpack_from(f"<{nd}Q", body, 8)
                elif ver == 2:
                    shape = struct.unpack_from(f"<{nd}Q", body, 4)
                else:
                    raise _Unsupported("dataspace version")
            elif t == 0x03:
                dtype = self._dtype(body)
            elif t == 0x08:
                layout = body
            elif t == 0x0C:
                a = self._attr(body)
                if a and a[0] == "MATLAB_class":
                    cls = a[1]
                empty |= bool(a) and a[0] == "MATLAB_empty"
            elif t == 0x0B:
                filters = self._filters(body)
        if shape is None or dtype is None or layout is None:
            raise _Unsupported("not a dataset")
        if cls not in (None, "double", "single", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "logical"):
            raise _Unsupported(f"MATLAB class {cls}")
        n = int(np.prod(shape, dtype=np.int64)) if shape else 1
        raw = self._read_chunks(layout, shape, dtype, filters) if layout[:2] == b"\x03\x02" else self._read_layout(layout, shape, dtype)
        arr = np.frombuffer(raw, dtype=dtype, count=n).reshape(shape if shape else ())
        if empty:                                               # the values are the dimensions of the empty array
            return np.zeros(tuple(int(k) for k in arr.ravel()))
        if cls == "logical":
            arr = arr.astype(bool)
        return arr.T if arr.ndim >= 2 else arr.reshape(-1, 1) if arr.ndim == 1 else arr.reshape(1, 1)

    @staticmethod
    def _dtype(body):
        cv, b0 = body[0], body[1]
        klass, ver = cv & 15, cv >> 4
        size, = struct.unpack_from("<I", body, 4)
        order = ">" if b0 & 1 else "<"
        if klass == 0:
            signed = bool(b0 & 8)
            return np.dtype(f"{order}{'i' if signed else 'u'}{size}")
        if klass == 1:
            return np.dtype(f"{order}f{size}")
        raise _Unsupported(f"datatype class {klass}")

    def _attr(self, body):
        ver = body[0]
        if ver != 1:
            return None
        nl, tl, sl = struct.unpack_from("<HHH", body, 2)
        p = 8
        name = body[p:p + nl].split(b"\0")[0].decode()
        p += ((nl + 7) // 8) * 8
        p += ((tl + 7) // 8) * 8
        p += ((sl + 7) // 8) * 8
        data = body[p:]
        try:
            return name, data.split(b"\0")[0].decode()
        except UnicodeDecodeError:
            return name, None

    # ---- chunked storage (larger arrays): version 1 B-tree of chunks, with the filters shuffle and deflate
    @staticmethod
    def _filters(body):
        if body[0] != 1:
            raise _Unsupported("filter pipeline version")
        p, out = 8, []
        for _ in range(body[1]):
            fid, nl, _fl, nv = struct.unpack_from("<4H", body, p)
            p += 8 + (nl + 7) // 8 * 8 + 4 * (nv + nv % 2)
            if fid not in (1, 2):
                raise _Unsupported(f"filter {fid}")
            out.append(fid)
        return out

    def _read_chunks(self, lay, shape, dtype, filters):
        nd = lay[2] - 1
        addr, = struct.unpack_from("<Q", lay, 3)
        dims = struct.unpack_from(f"<{nd}I", lay, 11)
        out = np.zeros(shape, dtype)
        if addr != 0xFFFFFFFFFFFFFFFF:
            self._walk_chunks(self.base_addr + addr, nd, dims, dtype, filters, out)
        return out.tobytes()

    def _walk_chunks(self, node, nd, dims, dtype, filters, out):
        import zlib
        d = self.d
        if d[node:node + 4] != b"TREE" or d[node + 4] != 1:
            raise _Unsupported("chunk B-tree")
        level, used = struct.unpack_from("<BH", d, node + 5)
        key = 8 + 8 * (nd + 1)
        p = node + 24
        for _ in range(used):
            size, mask = struct.unpack_from("<II", d, p)
            at = struct.unpack_from(f"<{nd}Q", d, p + 8)
            child = self.base_addr + struct.unpack_from("<Q", d, p + key)[0]
            p += key + 8
            if level:
                self._walk_chunks(child, nd, dims, dtype, filters, out)
                continue
            raw = d[child:child + size]
            for i in range(len(filters) - 1, -1, -1):
                if mask >> i & 1:
                    continue
                if filters[i] == 1:
                    raw = zlib.decompress(raw)
                else:
                    raw = np.frombuffer(raw, np.uint8).reshape(dtype.itemsize, -1).T.tobytes()
            c = np.frombuffer(raw, dtype, int(np.prod(dims))).reshape(dims)
            to = tuple(slice(a, min(a + k, n)) for a, k, n in zip(at, dims, out.shape))
            out[to] = c[tuple(slice(0, s.stop - s.start) for s in to)]

    def _read_layout(self, lay, shape, dtype):
        ver = lay[0]
        if ver != 3:
            raise _Unsupported(f"data layout version {ver}")
        klass = lay[1]
        n = int(np.prod(shape, dtype=np.int64)) if shape else 1
        total = n * dtype.itemsize
        if klass == 0:
            sz, = struct.unpack_from("<H", lay, 2)
            return bytes(lay[4:4 + sz])
        if klass == 1:
            addr, sz = struct.unpack_from("<QQ", lay, 2)
            if addr == 0xFFFFFFFFFFFFFFFF:
                return bytes(total)
            a = self.base_addr + addr
            return self.d[a:a + total]
        raise _Unsupported(f"data layout class {klass}")


def _struct(f, hdr, deep=0):
    """The numeric fields of a struct (a group), nested structs as dicts; None if there is nothing readable."""
    kids = f.children(hdr) if deep < 8 else None
    out = {}
    for name, h in (kids or {}).items():
        try:
            out[name] = f.dataset(h)
        except _Unsupported:
            sub = _struct(f, h, deep + 1) if f.children(h) is not None else None
            if sub:
                out[name] = sub
    return out or None


def read_mat73(path, structs=False) -> dict:
    """{name: ndarray} of the numeric variables of the v7.3 MAT-file (MATLAB's dimensions); ``structs``: also structs, as dicts of their numeric
    fields (fields that hold text, cells or struct arrays are left out)."""
    with open(path, "rb") as f:
        data = f.read()
    f = _File(data)
    kids = f.children(f.root["hdr"])
    if kids is None:
        raise ValueError(f"{path}: not a MATLAB v7.3 file (no root group)")
    out = {}
    for name, hdr in kids.items():
        if name.startswith("#"):
            continue
        try:
            out[name] = f.dataset(hdr)
        except _Unsupported:
            sub = _struct(f, hdr) if structs and f.children(hdr) is not None else None
            if sub:
                out[name] = sub
            continue
    if not out:
        raise ValueError(f"{path}: no numeric variable could be read from this v7.3 MAT-file")
    return out


def loadmat_any(path, squeeze_me=False, structs=False, **kw) -> dict:
    """``scipy.io.loadmat`` for the data files Dynare reads, and the numeric variables of a v7.3 file (:func:`read_mat73`) where scipy
    refuses it (``squeeze_me`` as scipy's; the other keywords apply to the older formats only)."""
    from scipy.io import loadmat
    try:
        return loadmat(str(path), squeeze_me=squeeze_me, **kw)
    except NotImplementedError as exc:
        if "HDF" not in str(exc) and not is_mat73(path):
            raise
        d = read_mat73(path, structs)
        return {k: (np.squeeze(v) if squeeze_me and not isinstance(v, dict) else v) for k, v in d.items()}
