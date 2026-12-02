# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's Metropolis files (``<fname>/metropolis``), ``load_mh_file``, ``mh_recover`` and the ``_posterior_draws`` files, against
Dynare 7.2 under Octave 8.4 (``tests/data/mh_files/octave``, written by the same ``mhf.mod``).

``mhf.mod``: fs2000 from a given mode (``mode_in.mat``), two chains; a run of 19 draws, ``load_mh_file`` with 22 more (the last
file of 10 draws is completed, files 3 to 5 follow), then the second chain's files 3 to 5 are deleted and ``mh_recover`` rebuilds
them (``MaxNumberOfBytes`` makes a file hold 10 draws; 41 draws per chain: the last file holds one), with ``moments_varendo`` on 3
draws of the posterior (``mhf_posterior_draws1.mat``).  ``chk.mat``: what the file's last lines compute (``set_parameters_locally``
on a draw, ``oo_.posterior.metropolis.mean`` and ``Variance``).
"""
from __future__ import annotations

import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

DATA = Path(__file__).parent / "data" / "mh_files"
REF = DATA / "octave"
NAME = "mhf"


def _prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / "mhf.mod", folder)
    shutil.copy(DATA / "mode_in.mat", folder)
    shutil.copy(Path(__file__).parent / "data" / "ad" / "fsdat_simul.m", folder)
    return folder / "mhf.mod"


def _run(folder, **kw):
    mod = _prepare(folder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(mod), **kw)
    return folder


@pytest.fixture(scope="module")
def run_default(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("mh_default"))


@pytest.fixture(scope="module")
def run_bugs(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("mh_bugs"), replicate_dynare_bugs=True)


def _mat(path):
    return loadmat(str(path), squeeze_me=False, struct_as_record=True)


def _same(a, b, path, atol, skip=()):
    """Same structure, same names in the same order, same values (numbers to ``atol``)."""
    if isinstance(a, np.ndarray) and a.dtype.names:
        assert isinstance(b, np.ndarray) and b.dtype.names == a.dtype.names, f"{path}: fields {a.dtype.names} / {b.dtype.names}"
        assert a.shape == b.shape, f"{path}: shape {a.shape} / {b.shape}"
        for i in range(a.size):
            for n in a.dtype.names:
                if f"{path}.{n}" not in skip:
                    _same(a[n].flat[i], b[n].flat[i], f"{path}.{n}", atol, skip)
        return
    if isinstance(a, np.ndarray) and a.dtype == object:
        assert a.shape == b.shape, f"{path}: shape {a.shape} / {b.shape}"
        for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())):
            _same(x, y, f"{path}[{i}]", atol, skip)
        return
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{path}: shape {a.shape} / {b.shape}"
    if a.dtype.kind in "US":
        assert a.tolist() == b.tolist(), path
        return
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{path}: NaN pattern"
    with np.errstate(invalid="ignore"):
        ok = np.isnan(a) | (a == b) | (np.abs(a - b) <= atol * (1 + np.abs(a)))
    assert ok.all(), f"{path}: max difference {np.max(np.abs(a - b)[~ok])}"


CHAIN_FILES = sorted(p.name for p in REF.glob("mhf_mh?_blck?.mat"))
HISTORY = sorted(p.name for p in REF.glob("mhf_mh_history_?.mat"))


def test_the_reference_has_the_expected_files():
    assert len(CHAIN_FILES) == 10 and len(HISTORY) == 3


@pytest.mark.parametrize("fname", CHAIN_FILES)
def test_chain_files_equal_octaves(run_default, fname):
    """x2, logpo2, the generator states (``LastSeeds`` per file) and the counters of every ``mh<k>_blck<b>.mat``: written in the
    chunks ``MaxNumberOfBytes`` gives, by the fresh run, the ``load_mh_file`` run and the recovery."""
    a, b = _mat(run_default / "mhf" / "metropolis" / fname), _mat(REF / fname)
    assert [k for k in a if not k.startswith("__")] == [k for k in b if not k.startswith("__")]
    for k in b:
        if not k.startswith("__"):
            _same(a[k], b[k], k, 1e-9 if k != "logpo2" else 1e-8)


@pytest.mark.parametrize("fname", HISTORY)
def test_history_files_equal_octaves_but_for_function_evaluations(run_default, fname):
    """``record`` of the mh-history files (sessions, ``MhDraws``, seeds, last parameters, the recovered chain's counters ...):
    ``FunctionEvalPerIteration`` of a recovered chain is the one field Dynare 7.2 gets wrong (see the next tests)."""
    a, b = _mat(run_default / "mhf" / "metropolis" / fname), _mat(REF / fname)
    assert float(np.ravel(a["version"])[-1]) == float(np.ravel(b["version"])[-1]) == 2
    _same(a["record"], b["record"], "record", 1e-9, skip=("record.FunctionEvalPerIteration",))


def test_function_evaluations_per_iteration_are_corrected_by_default(run_default):
    """Dynare stores the acceptance ratio in ``record.FunctionEvalPerIteration`` of the chains ``mh_recover`` finds complete or
    rebuilds; RWMH evaluates the posterior once per iteration, so pydyn writes 1 for both chains."""
    rec = _mat(run_default / "mhf" / "metropolis" / "mhf_mh_history_2.mat")["record"][0, 0]
    assert np.allclose(rec["FunctionEvalPerIteration"], 1.0)
    octave = _mat(REF / "mhf_mh_history_2.mat")["record"][0, 0]
    assert not np.allclose(octave["FunctionEvalPerIteration"], 1.0)


@pytest.mark.parametrize("fname", HISTORY)
def test_history_files_with_replicate_dynare_bugs_equal_octaves(run_bugs, fname):
    a, b = _mat(run_bugs / "mhf" / "metropolis" / fname), _mat(REF / fname)
    _same(a["record"], b["record"], "record", 1e-9)


def test_metropolis_log_equals_octaves_but_for_the_dates(run_default):
    def lines(p):
        return [re.sub(r"\d\d-\w\w\w-\d{4} \d\d:\d\d:\d\d(\.\d+)?", "DATE", x) for x in Path(p).read_text().splitlines()]
    assert lines(run_default / "mhf" / "metropolis" / "metropolis.log") == lines(REF / "metropolis.log")


def test_posterior_draws_file_equals_octaves(run_default):
    """``pdraws`` (the draws and their decision rules) and ``estim_params_`` of ``select_posterior_draws``."""
    a = _mat(run_default / "mhf" / "metropolis" / "mhf_posterior_draws1.mat")
    b = _mat(REF / "mhf_posterior_draws1.mat")
    assert [k for k in a if not k.startswith("__")] == [k for k in b if not k.startswith("__")] == ["pdraws", "estim_params_"]
    _same(a["pdraws"], b["pdraws"], "pdraws", 1e-8)
    _same(a["estim_params_"], b["estim_params_"], "estim_params_", 0.0)


def test_set_parameters_locally_equals_octaves(run_default):
    """``M2 = set_parameters_locally(M_, par.pdraws{2,1})``: ``M2.Sigma_e`` and ``M2.params``."""
    a, b = _mat(run_default / "chk.mat"), _mat(REF / "chk.mat")
    for k in ("sig_check", "par_check"):
        _same(a[k], b[k], k, 1e-12)


def _mean_of_kept_draws(folder):
    """The mean of the draws GetPosteriorMeanVariance keeps: after ``mh_drop * 41 = 20.5`` draws per chain (the 22nd draw on)."""
    x = []
    for b in (1, 2):
        d = np.vstack([_mat(folder / "mhf" / "metropolis" / f"mhf_mh{k}_blck{b}.mat")["x2"] for k in range(1, 6)])
        assert d.shape[0] == 41
        x.append(d[21:])
    return np.vstack(x).mean(axis=0)


def test_posterior_mean_is_the_mean_of_the_kept_draws_and_dynares_bug_is_reproduced(run_default, run_bugs):
    """The last file of each chain holds a single draw: Dynare's ``sum(x2)'`` of a 1 x n matrix is the sum over the parameters,
    added to every element of ``oo_.posterior.metropolis.mean`` (README, "Dynare bugs pydyn corrects")."""
    ref = _mat(REF / "chk.mat")["mean_check"].ravel()
    fixed = _mat(run_default / "chk.mat")["mean_check"].ravel()
    bug = _mat(run_bugs / "chk.mat")["mean_check"].ravel()
    assert np.allclose(bug, ref, rtol=1e-9, atol=1e-12)
    assert np.allclose(fixed, _mean_of_kept_draws(run_default), rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(ref - fixed)) > 0.1
    _same(_mat(run_bugs / "chk.mat")["var_check"], _mat(REF / "chk.mat")["var_check"], "Variance", 1e-9)


def test_pydyn_does_not_overwrite_the_files_of_another_program(tmp_path):
    """A Metropolis file that pydyn did not write (Dynare's own) is neither overwritten nor deleted."""
    mod = _prepare(tmp_path)
    (tmp_path / "mhf" / "metropolis").mkdir(parents=True)
    foreign = tmp_path / "mhf" / "metropolis" / "mhf_mh1_blck1.mat"
    foreign.write_bytes(b"not pydyn's")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match="was not written by pydyn"):
            pydyn.dynare(str(mod))
    assert foreign.read_bytes() == b"not pydyn's"


def test_tarb_iterations_count_one_function_evaluation():
    """posterior_sampler_iteration.m: ``neval = 1`` for every TaRB iteration, whatever the block optimisations evaluate."""
    from pydyn import mh_files, samplers

    class Fake:
        method = samplers.TARB
        neval = np.full((2, 3), 345.0)

    assert np.array_equal(mh_files._neval(Fake), np.ones((2, 3)))
    Fake.method = samplers.RWMH
    assert np.array_equal(mh_files._neval(Fake), Fake.neval)


SMALL = DATA / "octave_small"


def _small_mod(folder, mb, monkeypatch, **kw):
    """mhf.mod with ``options_.MaximumNumberOfMegaBytes = mb`` before the last estimation and ``MAX_mega_bytes`` (the size of a
    posterior_draws file) set to two and a half draws of ``n`` parameters (and no decision rules when ``mb`` is small)."""
    from pydyn import mh_files

    mod = _prepare(folder)
    if mb is not None:
        txt = mod.read_text()
        key = "estimation(order=1, datafile='fsdat_simul', nobs=192, mode_compute=0, mode_file='mode_in', loglinear, mh_replic=41"
        mod.write_text(txt.replace(key, f"options_.MaximumNumberOfMegaBytes={mb};\n" + key))
    ref = _mat(REF / "mhf_posterior_draws1.mat")["pdraws"]
    dr = ref[0, 1]
    drsize = 8 * sum(int(np.prod(dr[n].flat[0].shape)) for n in dr.dtype.names) / 1048576
    drawsize = (0.0 if mb is not None else drsize) + 9 * 8 / 1048576
    monkeypatch.setattr(mh_files, "POSTERIOR_DRAWS_FILE_MB", 2.5 * drawsize)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(mod), **kw)


def test_posterior_draws_in_several_files_each_draw_is_in_its_row(tmp_path, monkeypatch):
    """With more than one file Dynare's ``pdraws(i,1)`` (``i``: the draw's number, ``linee`` is meant) misplaces the draws of every
    file after the first; pydyn writes ``pdraws(linee,1)``.  Octave's draws (``octave_small``): two files, 2 and 1 draws."""
    ref = [_mat(SMALL / f"mhf_posterior_draws{k}.mat")["pdraws"] for k in (1, 2)]
    _small_mod(tmp_path, 0.001, monkeypatch)
    f1, f2 = (_mat(tmp_path / "mhf" / "metropolis" / f"mhf_posterior_draws{k}.mat")["pdraws"] for k in (1, 2))
    assert f1.shape == (2, 1) and f2.shape == (1, 1)
    _same(f1, ref[0], "file1", 1e-9)
    _same(f2[0, 0], ref[1][2, 0], "file2", 1e-9)


def test_posterior_draws_in_several_files_with_replicate_dynare_bugs_equal_octaves(tmp_path, monkeypatch):
    """``replicate_dynare_bugs=True``: the second file's cell array grows to row 3 (``pdraws(3,1)`` of a 1-row cell) and the cells in
    between are empty, as Octave's file is."""
    _small_mod(tmp_path, 0.001, monkeypatch, replicate_dynare_bugs=True)
    for k in (1, 2):
        _same(_mat(tmp_path / "mhf" / "metropolis" / f"mhf_posterior_draws{k}.mat")["pdraws"],
              _mat(SMALL / f"mhf_posterior_draws{k}.mat")["pdraws"], f"file{k}", 1e-9)


def test_posterior_draws_with_decision_rules_in_several_files_stop_under_replicate_dynare_bugs(tmp_path, monkeypatch):
    """Dynare 7.2 stops (``xparam1(1): out of bound 0``) where ``set_parameters_locally`` reads the empty ``pdraws{linee,1}``."""
    with pytest.raises(Exception, match=r"xparam1\(1\): out of bound 0"):
        _small_mod(tmp_path, None, monkeypatch, replicate_dynare_bugs=True)
    _small_mod(tmp_path / "fixed", None, monkeypatch)
    f1, f2 = (_mat(tmp_path / "fixed" / "mhf" / "metropolis" / f"mhf_posterior_draws{k}.mat")["pdraws"] for k in (1, 2))
    assert f1.shape == (2, 2) and f2.shape == (1, 2)
    ref = _mat(REF / "mhf_posterior_draws1.mat")["pdraws"]
    _same(f2[0, 1], ref[2, 1], "dr3", 1e-8)
