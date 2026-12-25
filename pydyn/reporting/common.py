"""Shared helpers of pydyn's report builder: option handling, MATLAB printing rules, dates and series.

Ports of matlab/reporting/{addCommasToCellStr, getMaxRange}.m (Dynare 7.2, Copyright (C) 2013-2025 Dynare Team, GPL-3.0-or-later).
"""
from __future__ import annotations

import numpy as np

from ..dates import Date
from ..dseries import DSeries, dates_of
from ..matlab import Cell, DatesV, MatlabError, Unsupported, _sprintf

#: Places where Dynare 7.2's report builder looks wrong and no ruling has been given yet: pydyn does as Dynare in both modes.
#: A key taken out of this set gives the default mode the corrected behaviour.
AS_DYNARE = {
    "report_writecsv_file_name",          # writeCSV writes dynare_series.csv into the current folder, not <dir>/<name>.csv
    "report_compile_errors_ignored",      # under Octave with showOutput, a failed LaTeX run is reported as a success
    "report_vspace_ends_section",         # addVspace in a section of several columns drops every later element
    "report_data_table_title_dropped",    # a table filled with addData does not print its title
    "report_latex_page_path",             # a latex page is \input with the directory prefixed, which fails when compiling
    "create_sur_report_column_names",     # create_sur_report passes column_names to addTable and stops
    "report_graph_without_options",       # a graph added without any option cannot be written
    "report_fan_chart_renames_series",    # a fan chart renames the series it draws (the caller's dseries) to 1, 2, ...
}


def as_dynare(key):
    return key in AS_DYNARE


def fail(msg):
    raise MatlabError(msg)


def check(cond, msg):
    """MATLAB's assert."""
    if not cond:
        raise MatlabError(msg)


def fmt(spec, *args):
    """sprintf of numbers and strings as Octave prints them (%d of a non-integer switches format, NaN, Inf)."""
    return _sprintf(spec, [np.float64(a) if isinstance(a, (int, float)) and not isinstance(a, bool) else a for a in args], True)


def empty(v):
    """isempty()."""
    if v is None:
        return True
    if isinstance(v, str):
        return v == ""
    if isinstance(v, Cell):
        return len(v.items) == 0
    if isinstance(v, DatesV):
        return v.ndat == 0
    if isinstance(v, DSeries):
        return v.nobs == 0 or v.vobs == 0
    if isinstance(v, (list, tuple, dict)):
        return len(v) == 0
    return np.size(v) == 0


def islogical(v):
    return isinstance(v, (bool, np.bool_)) or (isinstance(v, np.ndarray) and v.dtype == bool and v.size == 1)


def isnumber(v):
    """isfloat() of MATLAB (every number is a double; a logical or a string is not)."""
    if isinstance(v, (bool, np.bool_, str)):
        return False
    if isinstance(v, (int, float, np.integer, np.floating)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "fiu"
    return isinstance(v, (list, tuple)) and all(isnumber(x) for x in v)


def isint(v):
    if not isnumber(v) or empty(v):
        return False
    a = np.asarray(v, float)
    return bool(np.all(a == np.round(a)))


def scalar_int(v):
    return int(np.asarray(v, float).reshape(-1)[0])


def vector(v):
    return [] if empty(v) else [float(x) for x in np.asarray(v, float).reshape(-1)]


def cellstr(v):
    """A list of str from a str, a list or a cell array; None when it is not one."""
    if isinstance(v, str):
        return [v]
    if isinstance(v, Cell):
        v = v.items
    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
        return list(v)
    if isinstance(v, np.ndarray) and v.size == 0:
        return []
    return None


def num2str(x):
    from ..matlab import BUILTINS
    out = BUILTINS["num2str"](None, [np.float64(x)], 1)
    return out if isinstance(out, str) else out[0]


# ------------------------------------------------------------------------------------------------------------ dates
def to_dates(v):
    """A dates object from a dates object, a Date, a date string or a list of those; None when ``v`` is none of them."""
    if isinstance(v, DatesV):
        return v
    if isinstance(v, str):
        return DatesV(Date.parse(v).freq, [Date.parse(v).time]) if Date.is_date(v) else None
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (str, Date, DatesV)) for x in v):
        parts = [to_dates(x) for x in v]
        if any(p is None for p in parts) or len({p.freq for p in parts}) != 1:
            return None
        return DatesV(parts[0].freq, np.concatenate([p.time for p in parts]))
    ds = dates_of(v)
    if ds:
        return DatesV(ds[0].freq, [d.time for d in ds])
    return None


def date_range(first, last):
    """``first:last`` of dates, e.g. ``date_range('2007Q1', '2009Q4')``."""
    a, b = to_dates(first), to_dates(last)
    check(a is not None and b is not None and a.ndat == 1 and b.ndat == 1, "date_range: two dates are needed")
    check(a.freq == b.freq, "dates:colon:ArgCheck: Input arguments must have common frequency.")
    check(a.time[0] <= b.time[0], "dates:colon:ArgCheck: First date must preceed the second one.")
    return DatesV(a.freq, np.arange(a.time[0], b.time[0] + 1))


def strings(d):
    return d.strings()


def on_dates(ds, dd):
    """``ds(dd)`` for a consecutive range of dates."""
    return ds.ml_index([dd])


def same_dates(a, b):
    """``all(a == b)``."""
    check(a.freq == b.freq, "dates:eq:ArgCheck: Input arguments must have common frequency!")
    return a.ndat == b.ndat and bool(np.all(a.time == b.time)) or (a.ndat == 1 and bool(np.all(b.time == a.time[0])))


def series_dates(ds):
    return DatesV(ds.init.freq, ds.init.time + np.arange(ds.nobs))


def max_range(series):
    """getMaxRange.m: from the first date of any series to the last."""
    lo = hi = freq = None
    for s in series:
        if not isinstance(s.data, DSeries) or s.data.nobs == 0:
            continue
        f, a = s.data.init.freq, s.data.init.time
        b = a + s.data.nobs - 1
        if lo is None:
            lo, hi, freq = a, b, f
        else:
            check(f == freq, "dates:min:ArgCheck: All dates must have the same frequency!")
            lo, hi = min(lo, a), max(hi, b)
    check(lo is not None, "dates:colon:ArgCheck: In an expression like A:B, A and B must be one element dates objects.")
    return DatesV(freq, np.arange(lo, hi + 1))


# ------------------------------------------------------------------------------------------------------ option tables
class Options:
    """The name/value pairs of a Dynare reporting class: ``DEFAULTS`` are its public properties, matched without regard to case
    (as ``strcmpi(optNames, name)``).  Python calls give them as keywords, the .mod file as name/value pairs."""
    DEFAULTS: dict = {}
    UNKNOWN = "%s is not a recognized option."
    PAIRS = "options must be supplied in name/value pairs."

    def _set_options(self, pairs, kw):
        for k, v in self.DEFAULTS.items():
            setattr(self, k, list(v) if isinstance(v, list) else v)
        if len(pairs) % 2:
            fail(self.PAIRS)
        items = list(zip(pairs[::2], pairs[1::2])) + list(kw.items())
        lower = {k.lower(): k for k in self.DEFAULTS}
        for name, value in items:
            if not isinstance(name, str) or name.lower() not in lower:
                fail(self.UNKNOWN % name)
            setattr(self, lower[name.lower()], value)

    def _need(self, names, test, what, prefix):
        for n in names:
            check(test(getattr(self, n)), f"{prefix}: {n} {what}")
