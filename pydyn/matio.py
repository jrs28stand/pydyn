# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``savemat`` for MAT-files of format 5 with the same bytes as ``scipy.io.savemat`` and a faster path for the many small real
numeric arrays of the results files (``oo_``, ``M_``, ``options_``: ~160,000 arrays in one file for some models).

scipy writes every array through a dozen small numpy-structured-array writes and a seek back to patch the element size.  Here a
plain real numeric ``ndarray`` is assembled with ``struct`` and written with one ``write``; everything else (structs, cells,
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
_EMPTY_NAME = struct.pack("<II", _MI_INT8, 0)        # the small-data element of an empty name: tag 1, 4 zero bytes (count 0)
_DIM_PACK = {n: struct.Struct(f"<{n}i").pack for n in range(2, 9)}

if _OK:
    class _FastVarWriter5(_m5.VarWriter5):
        def write(self, arr):
            if (type(arr) is np.ndarray and arr.dtype.kind in _FAST_KINDS and arr.dtype.isnative and not self._var_is_global
                    and self._var_name in ("", b"") and self.oned_as in ("row", "column")):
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
                            data = _PACK_HDR((bc << 16) + mdtype, 0)[:4] + raw + b"\x00" * (4 - bc)
                        else:
                            data = _PACK_HDR(mdtype, bc) + raw + (b"\x00" * (8 - bc % 8) if bc % 8 else b"")
                        dbc = 4 * nd
                        dim = _PACK_HDR(_MI_INT32, dbc) + pack(*dims) + (b"\x00" * (8 - dbc % 8) if dbc % 8 else b"")
                        body = _PACK_FLAGS(_MI_UINT32, 8, mclass, 0) + dim + _EMPTY_NAME + data
                        self._var_name = ""
                        self.file_stream.write(_PACK_HDR(_MI_MATRIX, len(body)) + body)
                        return
            super().write(arr)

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
