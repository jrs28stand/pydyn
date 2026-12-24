# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``savemat`` for MAT-files of format 5 with the same bytes as ``scipy.io.savemat`` and a faster path for the many small real
numeric arrays of the results files (``oo_``, ``M_``, ``options_``: ~160,000 arrays in one file for some models).

scipy writes every array through a dozen small numpy-structured-array writes and a seek back to patch the element size.  Here a
plain real numeric ``ndarray`` is assembled with ``struct`` and written with one ``write``, and a plain ``dict`` (a 1x1
struct) gets its header the same way; everything else (struct arrays, cells,
chars, complex, logical, sparse, objects, top-level variables, compression) goes through scipy's own writer, so the file is the
one scipy writes except for the 124-byte description in the header, which carries the time in both.  Only the exact
``scipy.io.savemat(file, d, do_compression=False, oned_as=..., long_field_names=...)`` call that pydyn makes is supported
(format 5, ``appendmat``, unicode strings)."""
from __future__ import annotations

import struct
import sys

import numpy as np
from scipy.io import savemat as _scipy_savemat

try:
    from scipy.io.matlab import _mio5 as _m5
    from scipy.io.matlab._mio import _open_file_context
    from scipy.io.matlab._miobase import matdims
    from scipy.io.matlab._mio5_params import NP_TO_MTYPES, NP_TO_MXTYPES
    _OK = sys.byteorder == "little" and issubclass(_m5.VarWriter5, object)
except Exception:                                    # a scipy without these private names: scipy's own writer
    _OK = False

_FAST_KINDS = frozenset("fiu")
_PACK_HDR = struct.Struct("<II").pack
_PACK_FLAGS = struct.Struct("<IIII").pack
_MI_MATRIX, _MI_INT8, _MI_INT32, _MI_UINT32 = 14, 1, 5, 6
_MX_STRUCT = 2
_EMPTY_NAME = struct.pack("<II", _MI_INT8, 0)        # the small-data element of an empty name: tag 1, 4 zero bytes (count 0)
_HEADS: dict = {}                                    # (dtype, shape, oned_as) -> the bytes before and after the numbers of an array
_DIM_PACK = {n: struct.Struct(f"<{n}i").pack for n in range(2, 9)}

if _OK:
    class _FastVarWriter5(_m5.VarWriter5):
        def write(self, arr):
            if type(arr) is dict and arr and self._var_name in ("", b"") and not self._var_is_global and self._write_dict(arr):
                return
            if (type(arr) is np.ndarray and arr.dtype.kind in _FAST_KINDS and arr.dtype.isnative and not self._var_is_global
                    and self._var_name in ("", b"") and self.oned_as in ("row", "column")):
                kept = _HEADS.get((arr.dtype.str, arr.shape, self.oned_as))
                if kept is not None:                         # an array of this type and shape has been written: all but its numbers
                    self._var_name = ""
                    self.file_stream.write(b"".join((kept[0], arr.tobytes(order="F"), kept[1])))
                    return
                dstr = arr.dtype.str[1:]
                mclass = NP_TO_MXTYPES.get(dstr)
                if mclass is not None and arr.size * arr.itemsize < 2 ** 31:
                    dims = matdims(arr, self.oned_as)
                    nd = len(dims)
                    pack = _DIM_PACK.get(nd)
                    if pack is not None:
                        bc = arr.size * arr.itemsize
                        mdtype = NP_TO_MTYPES[dstr]
                        raw = arr.tobytes(order="F")
                        if bc <= 4:
                            tag, pad = _PACK_HDR((bc << 16) + mdtype, 0)[:4], b"\x00" * (4 - bc)
                        else:
                            tag, pad = _PACK_HDR(mdtype, bc), b"\x00" * (8 - bc % 8) if bc % 8 else b""
                        dbc = 4 * nd
                        dim = _PACK_HDR(_MI_INT32, dbc) + pack(*dims) + (b"\x00" * (8 - dbc % 8) if dbc % 8 else b"")
                        head = _PACK_FLAGS(_MI_UINT32, 8, mclass, 0) + dim + _EMPTY_NAME + tag
                        head = _PACK_HDR(_MI_MATRIX, len(head) + bc + len(pad)) + head
                        if len(_HEADS) >= 4096:
                            _HEADS.clear()
                        _HEADS[arr.dtype.str, arr.shape, self.oned_as] = head, pad
                        self._var_name = ""
                        self.file_stream.write(b"".join((head, raw, pad)))
                        return
            super().write(arr)

        def _write_dict(self, d):
            """A non-empty dict as a 1x1 struct, without building the structured array and its description; False (nothing written)
            for a field name that scipy would skip, warn about or refuse."""
            longest = 0
            for k in d:
                if type(k) is not str or not k or k[0] in "_0123456789" or not k.isascii():
                    return False
                if len(k) > longest:
                    longest = len(k)
            length = longest + 1
            if length > (64 if self.long_field_names else 32):
                return False
            names = b"".join(k.encode().ljust(length, b"\x00") for k in d)
            nb = len(names)
            if nb <= 4:
                names = _PACK_HDR((nb << 16) + _MI_INT8, 0)[:4] + names + b"\x00" * (4 - nb)
            else:
                names = _PACK_HDR(_MI_INT8, nb) + names + (b"\x00" * (8 - nb % 8) if nb % 8 else b"")
            start = self.file_stream.tell()
            self.file_stream.write(_PACK_HDR(_MI_MATRIX, 0) + _PACK_FLAGS(_MI_UINT32, 8, _MX_STRUCT, 0)
                                   + _PACK_HDR(_MI_INT32, 8) + _DIM_PACK[2](1, 1) + _EMPTY_NAME
                                   + _PACK_HDR((4 << 16) + _MI_INT32, length) + names)
            self._var_name = ""
            for v in d.values():
                self.write(v)
            self.update_matrix_tag(start)
            return True

    class _FastMatFile5Writer(_m5.MatFile5Writer):
        def put_variables(self, mdict, write_header=None):
            if self.do_compression:
                return super().put_variables(mdict, write_header)
            if write_header is None:
                write_header = self.file_stream.tell() == 0
            if write_header:
                self.write_file_header()
            self._matrix_writer = _FastVarWriter5(self)
            for name, var in mdict.items():
                if name == "__function_workspace__":
                    name = ""
                elif name[0] == "_":
                    import warnings
                    warnings.warn(f"Starting field name with a underscore ({name}) is ignored", _m5.MatWriteWarning, stacklevel=2)
                    continue
                self._matrix_writer.write_top(var, name.encode("latin1"), name in self.global_vars)


def savemat(file_name, mdict, appendmat=True, long_field_names=False, do_compression=False, oned_as="row"):
    """``scipy.io.savemat(file_name, mdict, format='5', ...)`` with the faster writer above."""
    if not _OK:
        return _scipy_savemat(file_name, mdict, appendmat=appendmat, long_field_names=long_field_names,
                              do_compression=do_compression, oned_as=oned_as)
    with _open_file_context(file_name, appendmat, "wb") as fs:
        _FastMatFile5Writer(fs, do_compression=do_compression, unicode_strings=True, long_field_names=long_field_names,
                            oned_as=oned_as).put_variables(mdict)
