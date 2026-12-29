# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# keep compiled-model cache files produced by the tests out of the user's own cache folder
import os  # noqa: E402
import tempfile  # noqa: E402

os.environ.setdefault("PYDYN_CACHE_DIR", tempfile.mkdtemp(prefix="pydyn-test-cache-"))


def _korder_available() -> bool:
    try:
        import pydyn
        pydyn.korder.load_library()
        return True
    except FileNotFoundError:
        return False


def pytest_report_header(config):
    state = "found" if _korder_available() else "NOT BUILT: second- and third-order tests will be skipped"
    return f"pydyn k-order library: {state}"


def pytest_sessionstart(session):
    # Tests of orders 2 and 3 skip when the compiled library is missing. Set PYDYN_REQUIRE_KORDER=1
    # (as a validation run should) to make its absence an error instead of a silent gap.
    if os.environ.get("PYDYN_REQUIRE_KORDER", "0") == "1" and not _korder_available():
        raise SystemExit("PYDYN_REQUIRE_KORDER=1 but korder/libpydyn_korder.so is not built "
                         "(run korder/build.sh <dynare source>)")


# ------------------------------------------------------------------------------------------------ Octave mode
# pydyn's default is the numpy/OpenBLAS path (PYDYN_OCTAVE_EXACT off). Tests that assert agreement with Octave 8.4 to the last
# bit (or tolerances that only hold with Octave's arithmetic) carry ``@pytest.mark.octave_exact`` (on the test, or as the module's
# ``pytestmark``): they run in Octave mode (pydyn.reflapack.octave_exact) and are skipped when the reference BLAS/LAPACK are missing.
# A module-level mark switches the mode before the module's fixtures are built.
import pytest  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "octave_exact: run in Octave mode (Octave 8.4's arithmetic, pydyn.reflapack); "
                                       "skipped without the reference BLAS/LAPACK")


def _octave_mode(request, node):
    if node.get_closest_marker("octave_exact") is None:
        return None
    from pydyn import reflapack
    if not reflapack.available():
        pytest.skip("Octave mode: the reference BLAS/LAPACK (pydyn.reflapack) are not available")
    return reflapack.octave_exact(True)


@pytest.fixture(autouse=True, scope="module")
def _octave_mode_module(request):
    ctx = _octave_mode(request, request.node)
    if ctx is None:
        yield
        return
    with ctx:
        yield


@pytest.fixture(autouse=True)
def _octave_mode_function(request):
    ctx = _octave_mode(request, request.node)
    if ctx is None:
        yield
        return
    with ctx:
        yield


# ------------------------------------------------------------------------------------------------ Dynare's density grid
@pytest.fixture(scope="module")
def dynare_density_grid():
    """The default mode corrects ``kernel-density-grid-shift``, so its density curves are not Octave's.  Modules whose references hold
    densities take Dynare's grid (this one bug, no other) and go on comparing every field: ``pytestmark = pytest.mark.usefixtures(...)``.
    The correction itself: tests/test_kernel_density_grid.py."""
    from pydyn import posterior
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(posterior, "_grid_steps", lambda ng, replicate, run=None: ng)
        yield


# ------------------------------------------------------------------------------------------------ Dynare's order-3 autocovariances
@pytest.fixture(scope="module")
def dynare_order3_autocovariances():
    """The default corrects ``pruned-order3-autocovariances``, so the order-3 autocovariances are not Octave's.  Modules whose references
    hold them leave out this one correction: ``pytestmark`` or ``usefixtures``.  The correction itself:
    tests/test_bug_pruned_order3_autocovariances.py."""
    from pydyn import pruned_moments
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pruned_moments, "use_complete", lambda omitted, Var_y, replicate: False)
        yield
