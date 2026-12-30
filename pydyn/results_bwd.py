# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Behaviour follows Dynare 7.2 (matlab/backward/simul_backward_model.m, simul_backward_nonlinear_model.m,
# simul_backward_linear_model.m, matlab/+backward_model/initialize.m; Copyright (C) 2012-2025 Dynare Team,
# GPL-3.0-or-later).
"""``simul_backward_model`` and friends on the live workspace of :mod:`pydyn.results`."""
from __future__ import annotations

import re

import numpy as np

from .dynare_bugs import dynare_bug
from . import backward as _bw
from . import dseries as _ds
from . import matlab as _ml
from .matlab import Cell, MatlabError, Struct, Unsupported, farr, _F


def _R():
    from . import results
    return results


def _pfmod():
    import importlib
    return importlib.import_module(__package__ + ".perfect_foresight")


def _lower_cholesky(Sigma, tiny):
    """get_lower_cholesky_covariance.m."""
    pos = np.flatnonzero(np.sqrt(np.diag(Sigma)) != 0)
    C = np.zeros_like(Sigma)
    sub = Sigma[np.ix_(pos, pos)]
    try:
        C[np.ix_(pos, pos)] = np.linalg.cholesky(sub)
    except np.linalg.LinAlgError:
        C[np.ix_(pos, pos)] = np.linalg.cholesky(sub + tiny * np.eye(len(pos)))
    return C


def _empty(v):
    return isinstance(v, np.ndarray) and v.size == 0


class BackwardMixin:
    """Methods of :class:`pydyn.results.Results` for the simulation of backward-looking models."""

    # ------------------------------------------------------------------------------ the functions
    def fn_simul_backward_model(self, args, nargout):
        """``[simulation, errorflag] = simul_backward_model(initialconditions, samplesize, innovations)``."""
        if len(args) < 2 or len(args) > 3:
            raise MatlabError("Invalid call to simul_backward_model")
        m = self.model
        if m.info["maximum_lead"]:
            raise MatlabError(f"Model defined in {self.name}.mod is not backward or static.")
        if not m.info["maximum_lag"]:
            raise Unsupported("simul_backward_model of a static model (simul_static_model)", "function")
        sim, oo, flag = self._simul_backward(args[0], args[1], args[2] if len(args) > 2 else None, name="simul_backward_model",
                                             need_dseries_innovations=True)
        self.set_global("oo_", oo)
        return [sim, np.bool_(flag)][:max(nargout, 1)]

    def _dynamic_set_auxiliary_series(self, ds):
        """``<model>.dynamic_set_auxiliary_series(ds, M_.params)`` (written by the preprocessor only when the model has auxiliary
        variables): the series of the auxiliary variables, from the equations in the JSON of the preprocessor."""
        import json
        from . import pac_estimate as _pe
        m = self.model
        endo = list(m.endo_names)
        auxn = {endo[a["endo_index"] - 1] for a in m.raw.get("aux_vars", []) if a.get("type") != 6}
        if not auxn:
            return ds
        try:
            jm = json.loads((m.json_dir / "modfile.json").read_text())["model"]
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            raise Unsupported(f"the JSON output of the preprocessor is not available ({exc})", "file") from None
        if isinstance(jm, dict):
            jm = [jm]
        eqs = [(e["lhs"], e["rhs"]) for e in jm if not e.get("tags") and e["lhs"] in auxn]
        try:
            return _pe.set_auxiliary_series(ds, eqs, list(m.param_names), self._params())
        except _pe.PacEstimateError as exc:
            raise MatlabError(str(exc)) from None

    def fn_shock_decomposition_backward(self, args, nargout):
        """``decomposition = shock_decomposition_backward(simulations, initialconditions, shocklist[, endograph[, use_shock_groups]])``
        (backward_model.shock_decomposition.m): the contribution of each shock (or group of shocks) to the endogenous variables
        of a simulation of a backward model, as a n_endo x n_shocks x n_periods array; shocks are removed one at a time, from
        the last of the list to the first, and the simulation is rerun with the remaining ones."""
        from . import smoother as _sm
        if not 3 <= len(args) <= 5:
            raise MatlabError("Invalid call to shock_decomposition_backward")
        sims, init, shocklist = args[0], args[1], args[2]
        endograph = args[3] if len(args) > 3 else Cell([], (0, 0))
        use_groups = args[4] if len(args) > 4 else "default"
        if not (isinstance(sims, _ds.DSeries) and isinstance(init, _ds.DSeries)):
            raise MatlabError("shock_decomposition_backward: the first two arguments must be dseries objects")
        if not isinstance(shocklist, Cell) or not all(isinstance(x, str) for x in shocklist.items):
            raise MatlabError("shock_decomposition_backward: the shock list must be a cell array of names")
        if isinstance(endograph, np.ndarray) and endograph.size == 0:
            endograph = Cell([], (0, 0))
        if not isinstance(endograph, Cell) or not all(isinstance(x, str) for x in endograph.items):
            raise MatlabError("shock_decomposition_backward: the variables of the graphs must be a cell array of names")
        if not isinstance(use_groups, str):
            raise MatlabError("shock_decomposition_backward: use_shock_groups must be a string")
        m = self.model
        exo, endo = list(m.exo_names), list(m.endo_names)
        shocks = list(shocklist.items)
        nper = sims.nobs - init.nobs
        simfirst = sims.init + init.nobs
        innov = sims.extract(exo)
        keep = [k for k in range(innov.nobs) if innov.init + k >= simfirst]
        innov = _ds.DSeries(innov.data[keep, :], exo, innov.init + keep[0]) if keep else innov
        dec = np.full((len(endo), len(shocks), nper), np.nan)
        sims = self._dynamic_set_auxiliary_series(sims)
        for i in range(len(shocks) - 1, -1, -1):
            if shocks[i] in exo:
                zero = [shocks[i]]
            else:
                try:
                    groups = _sm.shock_groups(m, use_groups)
                except _sm.SmootherError:
                    raise MatlabError("Unknown shock_groups block: " + use_groups) from None
                if shocks[i] not in groups:
                    raise MatlabError("Unknown shock group: " + shocks[i])
                zero = groups[shocks[i]]
            innov = innov.copy()
            for z in zero:
                innov.data[:, innov.names.index(z)] = 0.0
            new, oo, _ = self._simul_backward(init, _F(nper), innov, name="simul_backward_model", need_dseries_innovations=True)
            self.set_global("oo_", oo)
            new = self._dynamic_set_auxiliary_series(new)
            a, b = sims.extract(endo), new.extract(endo)
            dec[:, i, :] = (a.data[init.nobs:, :] - b.data[init.nobs:, :]).T
            sims = new
        self._shock_decomp_backward_graphs(list(endograph.items), shocks, dec, simfirst)
        return [_R().mat(dec)]

    def _shock_decomp_backward_graphs(self, endograph, shocks, dec, simfirst):
        """The stacked bar figures and the TeX loader of backward_model.shock_decomposition.m (unless nograph)."""
        m = self.model
        fmt = self.opt("plot_shock_decomp.graph_format", self.opt("graph_format", "eps"))
        fmts = [fmt] if isinstance(fmt, str) else [str(f) for f in (fmt.items if isinstance(fmt, Cell) else fmt)]
        tex = self.opt_flag("TeX") and "eps" in fmts
        if self.opt_flag("nograph"):
            return
        g = self.gfx
        lines = []
        if tex:
            import datetime
            lines += ["% TeX eps-loader file generated by Dynare's backward_model.shock_decomposition.m.\n",
                      "% " + datetime.datetime.now().strftime("%d-%b-%Y %H:%M:%S") + "\n", " \n"]
        x = np.array([simfirst.time + k for k in range(dec.shape[2])], float)
        gdir = f"{self.name}/graphs"
        # the default colour cycle (which goes on beyond its ten, pydyn.gfx), or the list chosen
        from . import palettes
        palettes.shock_group_hint(m, len(shocks))
        scheme, look = self._palette_scheme(), {}
        if scheme.changed:
            def cycle(n):
                import matplotlib.pyplot as plt
                first = plt.rcParams["axes.prop_cycle"].by_key()["color"]
                return palettes.series_colours(n, [palettes.to_rgb(c) for c in first])
            got = scheme.assign(shocks, base=cycle, hatch_from=0)
            look = {"colours": [got[str(s)][0] for s in shocks], "hatches": [got[str(s)][1] for s in shocks]}
        for v in endograph:
            g.figure("Shock decomposition for " + v)
            j = list(m.endo_names).index(v) if v in m.endo_names else None
            if j is None:
                raise MatlabError(f"shock_decomposition_backward: unknown variable {v}")
            g.bar(x, dec[j, :, :].T, **look)
            g.legend(shocks)
            g.saveas(f"{gdir}/{self.name}_shock_decomp_backward_{v}", fmts)
            if tex:
                lines += ["\\begin{figure}[H]\n", "\\centering \n",
                          f"\\includegraphics[width=0.8\\textwidth]{{{self.name}/graphs/{self.name}_shock_decomp_backward_{v}}}\n",
                          f"\\label{{Fig:shock_decomp_backward:{v}}}\n",
                          f"\\caption{{Shock decomposition of backward model: {v}.}}\n", "\\end{figure}\n", " \n"]
        if tex:
            lines += [" \n", "% End of TeX file.\n"]
            g.write_text(f"{gdir}/{self.name}_shock_decomp_backward.tex", "".join(lines))

    def fn_simul_backward_nonlinear_model(self, args, nargout):
        return self._explicit(args, nargout, "simul_backward_nonlinear_model", linear=False)

    def fn_simul_backward_linear_model(self, args, nargout):
        return self._explicit(args, nargout, "simul_backward_linear_model", linear=True)

    def _explicit(self, args, nargout, name, linear):
        """``[simulations, oo_, errorflag] = f(initialconditions, samplesize, options_, M_, oo_, innovations)``: the structs
        are values; the globals are left as they are."""
        if len(args) < 5 or len(args) > 6:
            raise MatlabError(f"Invalid call to {name}")
        if not all(isinstance(a, Struct) for a in args[2:5]):
            raise MatlabError(f"{name}: the third to fifth arguments must be options_, M_ and oo_")
        m = self.model
        if m.info["maximum_lead"] or not m.info["maximum_lag"]:
            raise MatlabError(f"Model defined in {self.name}.mod is not backward.")
        saved = {k: self.I.globals[k] for k in ("M_", "options_", "oo_")}
        try:
            for k, v in zip(("options_", "M_", "oo_"), args[2:5]):
                self.set_global(k, v)
            innov = args[5] if len(args) > 5 else None
            sim, oo, flag = self._simul_backward(args[0], args[1], innov, name=name, force_linear=linear,
                                                 need_dseries_innovations=False)
        finally:
            for k, v in saved.items():
                self.I.globals[k] = v
        return [sim, oo, np.bool_(flag)][:max(nargout, 1)]

    # ------------------------------------------------------------------------------ dseries files
    def dseries_method(self, ds, name, args):
        """``ts.save(basename[, format])``: Dynare's default format is ``'mat'`` (INIT__, FREQ__, NAMES__, TEX__, OPS__, TAGS__,
        DATA__).  The file goes through ``save`` (same sandbox: the folder of the .mod file, plain names)."""
        if name != "save":
            raise Unsupported(f"dseries method {name}", "dseries")
        if len(args) > 2 or not all(isinstance(a, str) for a in args):
            raise MatlabError("dseries::save: invalid arguments")
        base = args[0] if args else "dynare_series"
        fmt = args[1] if len(args) > 1 else "mat"
        if fmt != "mat":
            raise Unsupported(f"dseries save in the format '{fmt}' (only 'mat' is written)", "file")
        from .matlab import Cell
        n = len(ds.names)
        tags = Struct(**{k: Cell([np.zeros((0, 0)) if x is None else x for x in v], (n, 1)) for k, v in ds.tags.items()})
        tmp = {"INIT__": str(ds.init), "FREQ__": _F(ds.init.freq), "NAMES__": Cell(list(ds.names), (len(ds.names), 1)),
               "TEX__": Cell(list(ds.tex), (len(ds.names), 1)),
               "OPS__": Cell([np.zeros((0, 0)) for _ in ds.names], (len(ds.names), 1)), "TAGS__": tags,
               "DATA__": ds.data.copy()}
        sc = self.I.scope_stack[-1]
        old = {k: sc.vars.get(k) for k in tmp}
        try:
            sc.vars.update(tmp)
            self.fn_save([base + ".mat"] + list(tmp), 0)
        finally:
            for k, v in old.items():
                if v is None:
                    sc.vars.pop(k, None)
                else:
                    sc.vars[k] = v
        return np.zeros((0, 0))

    def fn_save_or_dseries(self, args, nargout):
        """``save(ts, basename[, format])`` is the dseries method; every other call is the workspace ``save``."""
        if args and isinstance(args[0], _ds.DSeries):
            _ds.HOST = self
            self.dseries_method(args[0], "save", list(args[1:]))
            return []
        return self.fn_save(args, nargout)

    # ------------------------------------------------------------------------------ files of the .mod file's folder
    def _folder_path(self, name, what):
        """A path given to delete/copyfile/mkdir: relative, no '..', no wildcards, inside the .mod file's folder (symlinks included)."""
        import os
        if not isinstance(name, str) or not name:
            raise Unsupported(f"{what}: computed or empty path arguments", "file")
        if name.startswith("/") or ".." in name.split("/") or any(c in name for c in "*?[]\\") or "\0" in name:
            raise Unsupported(f"{what}: {name!r} is not a plain relative path in the .mod file's folder", "file")
        base = self.model.json_dir.parents[2]
        path = base / name
        if not os.path.realpath(path).startswith(os.path.realpath(base) + os.sep):
            raise Unsupported(f"{what}: {name!r} leaves the .mod file's folder", "file")
        return base, path

    def _sibling_written_path(self, name, what):
        """``../<sibling folder>/file``: a file of a neighbouring test folder (the suite's var-expectations/4 reads and deletes
        ../3/weights.mat that /3 saved).  Only a plain relative path of exactly that form, and only for a file pydyn.dynare() wrote
        there (SHA-256 record of that folder), which the caller checks with ``_written_by_pydyn``; returns (folder, path) or None."""
        import os
        if not isinstance(name, str) or any(c in name for c in "*?[]\\\0") or name.startswith("/"):
            return None
        parts = name.split("/")
        if len(parts) < 3 or parts[0] != ".." or ".." in parts[1:] or "" in parts or parts[1] == ".":
            return None
        mod = self.model.json_dir.parents[2]
        folder = mod.parent / parts[1]
        path = folder.joinpath(*parts[2:])
        if not (folder.is_dir() and os.path.realpath(path).startswith(os.path.realpath(folder) + os.sep)):
            return None
        return folder, path

    def _written_by_pydyn(self, base, path):
        """True if the file exists, is a plain file and its SHA-256 is in the record of this run or of a sibling model of the folder
        (the rule of ``save``); returns (ok, rec_path, rec, key)."""
        import hashlib
        import json
        key = path.relative_to(base).as_posix()
        if not (path.is_file() and not path.is_symlink()):
            return False, None, None, key
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for rec_path in [self.model.json_dir.parents[1] / self._WRITTEN] + sorted(base.glob(f"*/{self._WRITTEN}")):
            try:
                rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
            except (OSError, json.JSONDecodeError):
                continue
            if rec.get(key) == digest:
                return True, rec_path, rec, key
        return False, None, None, key

    def fn_delete(self, args, nargout):
        """``delete file``: only a file pydyn.dynare() wrote (``save``, ``copyfile``, results files ...) and nobody changed since (the same
        record as the overwrite rule of ``save``); anything else is refused.  Paths are relative to the .mod file's folder."""
        import json
        if nargout or len(args) != 1 or not isinstance(args[0], str):
            raise Unsupported("delete with computed arguments or outputs", "file")
        fname = args[0]
        sib = self._sibling_written_path(fname, "delete")
        base, path = sib if sib else self._folder_path(fname, "delete")
        if not path.exists():
            self.warnings.append(f"delete: no such file or directory: {fname}")
            return []
        if not (path.is_file() and not path.is_symlink()):
            raise Unsupported(f"delete: {fname} is not a plain file", "file")
        ok, rec_path, rec, key = self._written_by_pydyn(base, path)
        if ok:
            path.unlink()
            rec.pop(key)
            rec_path.write_text(json.dumps(rec, indent=0))
            return []
        raise Unsupported(f"delete: {fname} was not written by pydyn.dynare(), or was changed since; it is not deleted", "file")

    # -------------------------------------------------------------------------------- text files: fopen / fprintf / fclose
    def _open_files(self):
        if not hasattr(self, "_fh"):
            self._fh = {}
        return self._fh

    def fn_fopen(self, args, nargout):
        """``fid = fopen(name, 'w'|'a')``: a text file of the .mod file's folder for writing (sandbox: the rule of ``save``: an
        existing file is truncated or extended only if pydyn.dynare() wrote it and nobody changed it since).  Reading files
        (mode 'r', the default) is refused: ``load``/``dseries`` read data."""
        if not 1 <= len(args) <= 2 or not all(isinstance(a, str) for a in args) or nargout > 2:
            raise Unsupported("fopen with computed arguments, an architecture or outputs other than the file id", "file")
        mode = args[1] if len(args) == 2 else "r"
        if mode.replace("t", "") not in ("w", "a"):
            raise Unsupported(f"fopen mode {mode!r}: only 'w' and 'a' are available (the .mod file's folder is not read by fopen)", "file")
        base, path = self._folder_path(args[0], "fopen")
        if not path.parent.is_dir():
            return [_F(-1), "No such file or directory"][:max(nargout, 1)]
        if path.exists():
            ok, _, _, _ = self._written_by_pydyn(base, path)
            if not ok:
                raise Unsupported(f"fopen: {args[0]} exists and was not written by pydyn.dynare(); it is not overwritten", "file")
        fh = self._open_files()
        fid = 3
        while fid in fh:
            fid += 1
        text = "" if mode.startswith("w") or not path.exists() else path.read_text()
        fh[fid] = {"path": path, "text": text}
        path.write_text(text)
        self.gfx.ledger.record(path)
        return [_F(float(fid)), ""][:max(nargout, 1)]

    def _flush_file(self, ent):
        ent["path"].write_text(ent["text"])
        self.gfx.ledger.record(ent["path"])

    def fn_fprintf(self, args, nargout):
        """``fprintf(fid, fmt, ...)`` to a file opened by fopen; to the screen (fid 1, 2 or no fid) it prints nothing."""
        import numbers
        fh = self._open_files()
        a = list(args)
        fid = None
        if a and not isinstance(a[0], str) and np.size(a[0]) == 1 and isinstance(np.asarray(a[0]).dtype.type(0), numbers.Number):
            fid, a = int(float(np.asarray(a[0]).ravel()[0])), a[1:]
        if fid is None or fid in (1, 2):                # the screen: nothing is printed (the arguments are evaluated)
            if nargout:
                raise Unsupported("fprintf: the number of bytes printed to the screen is not available (pydyn prints nothing)", "display")
            return []
        if not a:
            raise MatlabError("Invalid call to fprintf")
        text = _ml.BUILTINS["sprintf"](self.I, a, 1)
        text = str(text[0] if isinstance(text, list) else text)
        if fid not in fh:
            raise MatlabError("fprintf: invalid stream number = %d" % fid)
        fh[fid]["text"] += text
        self._flush_file(fh[fid])
        return [_F(float(len(text)))] if nargout else []

    def fn_fclose(self, args, nargout):
        fh = self._open_files()
        if len(args) != 1:
            raise Unsupported("fclose with a number of arguments other than one", "file")
        a = args[0]
        if isinstance(a, str):
            if a != "all":
                raise MatlabError("fclose: invalid stream specified")
            fh.clear()
        else:
            fid = int(float(np.asarray(a).ravel()[0]))
            if fid in (0, 1, 2):
                pass
            elif fid not in fh:
                raise MatlabError("fclose: invalid stream number = %d" % fid)
            else:
                del fh[fid]
        return [_F(0.0)] if nargout else []

    def fn_copyfile(self, args, nargout):
        """``copyfile(src, dst)``: one plain file of the .mod file's folder to a file (or into a folder) of the same folder.  An existing
        destination is overwritten only if pydyn.dynare() wrote it and nobody changed it since (the rule of ``save``)."""
        import json
        import shutil
        if len(args) != 2 or not all(isinstance(a, str) for a in args):
            raise Unsupported("copyfile with options or computed arguments", "file")
        base, src = self._folder_path(args[0], "copyfile")
        _, dst = self._folder_path(args[1].rstrip("/") or args[1], "copyfile")
        if not src.exists():
            if src.relative_to(base).parts[0] == self.name and nargout == 0:
                raise Unsupported(f"copyfile: {args[0]} does not exist (it is one of Dynare's own output files, such as the Metropolis-Hastings draws; "
                                  "pydyn does not write it)", "file")
            if nargout == 0:
                raise MatlabError("copyfile: no files to move")
            return [_F(0), "no files to move", "copyfile"][:max(nargout, 1)]
        if not (src.is_file() and not src.is_symlink()):
            raise Unsupported("copyfile of a folder", "file")
        if dst.is_dir():
            dst = dst / src.name
        if not dst.parent.is_dir():
            raise Unsupported("copyfile into a folder that does not exist", "file")
        if dst.exists():
            ok, _, _, _ = self._written_by_pydyn(base, dst)
            if not ok:
                raise Unsupported(f"copyfile: {dst.relative_to(base).as_posix()} exists and was not written by pydyn.dynare(); it is not overwritten", "file")
        shutil.copyfile(src, dst)
        self.gfx.ledger.record(dst)
        return [_F(1), "", ""][:max(nargout, 1)] if nargout else []

    def fn_datatomfile(self, args, nargout):
        """``datatomfile(file[, var_list[, names]])`` (Dynare's matlab/datatomfile.m): oo_.endo_simul of the listed variables as a data
        file ``<file>.m`` in the .mod file's folder; the sandbox rule of ``save`` applies to an existing file."""
        import os
        import time
        if nargout or not 1 <= len(args) <= 3 or not isinstance(args[0], str):
            raise Unsupported("datatomfile with outputs or computed arguments", "file")
        es = self.oo_.get("endo_simul") if hasattr(self.oo_, "get") else None
        if es is None or np.size(es) == 0:
            raise MatlabError("datatomfile: oo_.endo_simul is empty. Check why the simulation failed.")
        stem, ext = os.path.splitext(args[0])
        if ext not in ("", ".m"):
            raise MatlabError("You did not provide a .m file as name of the datafile.")
        base, path = self._folder_path(stem + ".m", "datatomfile")
        m = self.model
        n_orig = int(m.raw.get("orig_endo_nbr", m.n_endo))

        def names_of(v, what):
            if v is None or (isinstance(v, np.ndarray) and v.size == 0):
                return None
            if isinstance(v, str):
                return [v]
            if isinstance(v, Cell) and all(isinstance(x, str) for x in v.items):
                return list(v.items)
            raise Unsupported(f"datatomfile: {what} that is not a cell array of names", "file")
        var_list = names_of(args[1] if len(args) > 1 else None, "var_list") or list(m.endo_names[:n_orig])
        names = names_of(args[2], "names") if len(args) == 3 else var_list
        if len(names) != len(var_list):
            raise MatlabError("datatomfile:: Second and third arguments must have the same number of rows (variables)!")
        es = np.asarray(es, float)
        lines = [f"% Dataset generated by {self.name}.mod\n", time.strftime("%% %d-%b-%Y %H:%M:%S\n")]
        for nm, v in zip(names, var_list):
            if v not in m.endo_names:
                raise MatlabError("One of the specified variables does not exist")
            lines.append(f"{nm} = [\n\n")
            for x in es[list(m.endo_names).index(v), :]:
                lines.append(("%15.8g" % x if np.isfinite(x) else "%15s" % ("NaN" if np.isnan(x) else ("Inf" if x > 0 else "-Inf"))) + "\n")
            lines.append("];\n\n")
        if self.gfx.ledger is not None and not self.gfx.ledger.may_write(path):
            raise Unsupported(f"datatomfile: {path.name} exists and was not written by pydyn.dynare(); it is not overwritten", "file")
        path.write_text("".join(lines))
        self.gfx.ledger.record(path)
        return []

    def fn_mkdir(self, args, nargout):
        """``mkdir(folder)`` inside the .mod file's folder (parents are created, as in Octave); an existing folder is not an error."""
        if len(args) != 1 or not isinstance(args[0], str):
            raise Unsupported("mkdir with a parent argument or computed arguments", "file")
        _, path = self._folder_path(args[0], "mkdir")
        if path.exists() and not path.is_dir():
            raise Unsupported(f"mkdir: {args[0]!r} exists and is not a folder", "file")
        existed = path.is_dir()
        path.mkdir(parents=True, exist_ok=True)
        if not nargout:
            return []
        return [_F(1), "directory exists" if existed else "", "mkdir" if existed else ""][:nargout]

    def series_file(self, name):
        """``data(series=ts, ...)``: the dseries object of the MATLAB workspace is written to a MAT-file of pydyn's own output
        folder (``<name>/pydyn_series_<ts>.mat``: one vector per variable plus INIT__ and FREQ__, the layout of a dseries data
        file), so that the estimation, smoother and posterior code read it as any data file.  As makedataset.m, the variable is
        read when a command needs the data.  The file is replaced only if pydyn wrote it (the record of ``save``)."""
        import hashlib
        from .matio import savemat
        import json
        name = name[0] if isinstance(name, (list, tuple)) and len(name) == 1 else name
        text = "data(series=...)"
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise _R().ResultsError(f"{text}: series must be the name of a dseries variable")
        v = self.vars.get(name)
        if type(v) is _ml.Tainted:
            raise _R().ResultsError(f"{text}: the dseries {name} could not be computed by pydyn: {v.why}")
        if not isinstance(v, _ds.DSeries):
            raise _R().ResultsError(f"{text}: {name} has to be a dseries object")
        old = self.__dict__.setdefault("_series_written", {}).get(name)
        if old is not None and old[0] == (str(v.init), list(v.names)) and np.array_equal(old[1], v.data, equal_nan=True):
            return old[2]
        data = {n: v.data[:, i].reshape(-1, 1) for i, n in enumerate(v.names)}
        if len(data) != len(v.names):
            raise _R().ResultsError(f"{text}: the dseries {name} has repeated variable names")
        data["INIT__"] = str(v.init)
        data["FREQ__"] = float(v.init.freq)
        base = self.model.json_dir.parents[2]
        folder = self.model.json_dir.parents[1]
        path = folder / f"pydyn_series_{name}.mat"
        rec_path = folder / "pydyn_written_files.json"
        key = f"{folder.name}/{path.name}"
        try:
            rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            rec = {}
        if path.exists() and not (path.is_file() and not path.is_symlink()
                                  and rec.get(key) == hashlib.sha256(path.read_bytes()).hexdigest()):
            raise _R().ResultsError(f"{text}: {path.name} exists and was not written by pydyn.dynare(); it is not overwritten")
        folder.mkdir(parents=True, exist_ok=True)
        savemat(str(path), data, do_compression=False, oned_as="column")
        rec[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        rec_path.write_text(json.dumps(rec, indent=0))
        self._series_written[name] = ((str(v.init), list(v.names)), np.array(v.data, float), path.relative_to(base).as_posix())
        return self._series_written[name][2]

    def dseries_read(self, fname, init=None):
        """``dseries('file.mat')`` (a MAT-file of the .mod file's folder written by ``save``: INIT__, NAMES__, DATA__) and
        ``dseries('file.m')`` (a script of vectors; relative path, as for ``estimation(datafile=...)``): load_data.m.  ``init``
        is the first date forced by ``dseries(file, date)``."""
        from scipy.io import loadmat
        from .dates import Date
        if fname.startswith("/") or "\\" in fname or "\0" in fname:
            raise Unsupported("dseries('file') with an absolute path", "file")
        if fname.endswith(".m"):
            return self._dseries_read_m(fname, init)
        if ".." in fname or "/" in fname:
            raise Unsupported("dseries('file') with a path", "file")
        if fname.endswith(".csv"):
            from .semistructural.csvfile import read_csv
            return read_csv(self.model.json_dir.parents[2] / fname, init)
        if fname.endswith((".xlsx", ".xls")):
            return self._dseries_read_xls(fname, init)
        if not fname.endswith(".mat"):
            raise Unsupported(f"dseries('{fname}'): only MAT-files ('.mat'), '.csv' and '.xlsx' files and scripts ('.m') can be "
                              "read", "file")
        path = self.model.json_dir.parents[2] / fname
        if not path.is_file():
            raise MatlabError(f"dseries: file {fname} does not exist!")
        with open(path, "rb") as f:
            if f.read(1) == b"#":
                raise Unsupported(f"dseries('{fname}'): the file is in Octave's text format (what ts.save writes under Octave by "
                                  "default), which pydyn does not read: save it as a MAT-file (save_default_options('-v7') in "
                                  "Octave before ts.save) or as .csv", "file")
        try:
            d = loadmat(str(path), squeeze_me=False, chars_as_strings=True, struct_as_record=True)
            init0 = str(d["INIT__"].ravel()[0]) if d["INIT__"].dtype.kind in "US" else str(d["INIT__"])
            names = [str(x.ravel()[0]) if isinstance(x, np.ndarray) else str(x) for x in d["NAMES__"].ravel()]
            data = np.asarray(d["DATA__"], float)
            tex = [str(x.ravel()[0]) if isinstance(x, np.ndarray) else str(x) for x in d["TEX__"].ravel()] if "TEX__" in d else None
        except Exception as exc:  # noqa: BLE001
            raise Unsupported(f"dseries('{fname}'): the file is not a MAT-file written by dseries.save ({exc})", "file") from None
        tags = {}
        t = d.get("TAGS__")
        if t is not None and t.dtype.names:
            for k in t.dtype.names:
                cells = t[0, 0][k].ravel(order="F")
                if len(cells) != len(names):
                    raise Unsupported(f"dseries('{fname}'): the tag {k} does not have one value per variable", "file")
                tags[k] = [None if np.size(x) == 0 else str(x.ravel()[0]) if x.dtype.kind in "US" else np.array(x, float)
                           for x in cells]
        return _ds.DSeries(data, names, init if init is not None else Date.parse(init0),
                           tex if tex and len(tex) == len(names) else None, tags)

    def _dseries_read_xls(self, fname, init):
        """load_data.m for a spreadsheet: ``load_xls_file_data`` with ``options_.xls_sheet`` and ``options_.xls_range``."""
        from .dates import Date
        from .xlsread import read_xlsx, XlsError
        path = self.model.json_dir.parents[2] / fname
        if not path.is_file():
            raise Unsupported(f"dseries('{fname}'): the file does not exist", "file")
        opts = self.options_
        sheet, rng = (opts.get(k) for k in ("xls_sheet", "xls_range"))
        sheet = None if sheet is None or np.size(sheet) == 0 else sheet if isinstance(sheet, str) else float(np.ravel(sheet)[0])
        try:
            names, data, first = read_xlsx(path, sheet, rng if isinstance(rng, str) and rng else None, warn=True)
        except XlsError as exc:
            raise Unsupported(f"dseries('{fname}'): {exc}", "file") from None
        return _ds.DSeries(data, names, init if init is not None else first if first is not None else Date(1, 1))

    def _dseries_read_m(self, fname, init):
        """load_m_file_data.m for a script that only assigns numeric vectors (pydyn's data-file evaluator): the variables are
        the columns in the alphabetical order of Octave's ``who``; the script's INIT__/NAMES__/FREQ__/TEX__/OPS__/TAGS__
        (character data) are refused.  No variable may be a matrix (load_mat_file_data: 'All the variables must be vectors')."""
        from .dates import Date
        from .estimation import _MFile, EstimationError, split_m_metadata
        parts = fname.split("/")
        if "" in parts or any(c in fname for c in "*?[]"):
            raise Unsupported(f"dseries: {fname!r} is not a plain relative path", "file")
        path = (self.model.json_dir.parents[2] / fname)
        if not path.is_file():
            raise MatlabError(f"dseries: file {fname} does not exist!")
        try:
            text, fixed = split_m_metadata(path.read_text())
        except EstimationError as exc:
            raise Unsupported(f"dseries('{fname}'): {exc}", "file") from None
        try:
            values = _MFile(text).run()
        except EstimationError as exc:
            raise Unsupported(f"dseries('{fname}'): {exc}", "file") from None
        for k in values:
            if k.endswith("__"):
                raise Unsupported(f"dseries('{fname}'): the script sets {k}", "file")
        for k in ([k for k in fixed["NAMES__"] if k in values] if "NAMES__" in fixed else values):
            v = values[k]
            if v.ndim != 2 or min(v.shape) != 1:
                raise MatlabError("load_mat_file:: All the variables must be vectors (%s is not a vector)!" % k)
        file_init = None
        if "FREQ__" in fixed:
            fixed["FREQ__"] = str(fixed["FREQ__"])
        if "INIT__" in fixed:
            from .dates import DateError
            try:
                file_init = Date.parse(fixed["INIT__"])
            except DateError:
                raise MatlabError("load_mat_file_data: INIT__ cannot be interpreted as a date.") from None
        if "FREQ__" in fixed and (file_init if file_init is not None else Date(1, 1)).freq != int(fixed["FREQ__"]):
            raise MatlabError("load_mat_file_data: INIT__ and FREQ__ are not consistent!")
        names = sorted(values)
        if "NAMES__" in fixed:              # load_mat_file_data: the variables are those of NAMES__, in that order
            names = fixed["NAMES__"]
            absent = [k for k in names if k not in values]
            if absent:
                raise MatlabError(f"load_mat_file_data: NAMES__ lists {absent[0]}, which the file does not define")
        lens = {values[k].size for k in names}
        if len(lens) > 1:
            raise MatlabError("load_mat_file:: All the vectors (variables) in file must have the same number of rows (observations)!")
        data = np.column_stack([np.asarray(values[k], float).ravel(order="F") for k in names]) if names else np.zeros((0, 0))
        return _ds.DSeries(data, names, init if init is not None else (file_init if file_init is not None else Date(1, 1)))

    def _functions_backward(self):
        _ds.HOST = self
        return {"dseries": lambda args, nargout: _ds.make(args),
                "isdseries": lambda args, nargout: np.bool_(len(args) == 1 and isinstance(args[0], _ds.DSeries)),
                "copy": lambda args, nargout: (args[0].copy() if len(args) == 1 and isinstance(args[0], _ds.DSeries)
                                               else _ds._fail("copy: only a dseries can be copied")),
                "simul_backward_model": self.fn_simul_backward_model,
                "shock_decomposition_backward": self.fn_shock_decomposition_backward,
                "simul_backward_nonlinear_model": self.fn_simul_backward_nonlinear_model,
                "simul_backward_linear_model": self.fn_simul_backward_linear_model,
                "simul_static_model": self.fn_simul_static_model,
                "model_inversion": self.fn_model_inversion,
                "extended_path": self.fn_extended_path,
                "extended_path_mc": self.fn_extended_path_mc,
                "backward_model_irf": self.fn_backward_model_irf,
                "backward_model_forecast": self.fn_backward_model_forecast,
                "set_historical_values": self.fn_set_historical_values,
                "fopen": self.fn_fopen, "fprintf": self.fn_fprintf, "fclose": self.fn_fclose,
                "delete": self.fn_delete, "copyfile": self.fn_copyfile, "mkdir": self.fn_mkdir, "datatomfile": self.fn_datatomfile,
                "save": self.fn_save_or_dseries}

    # ------------------------------------------------------------------------------ the work
    def _simul_backward(self, initial, samplesize, innov, name, force_linear=None, need_dseries_innovations=True):
        _ds.HOST = self
        R = _R()
        pf = _pfmod()
        m = self.model
        info = m.info
        if m.n_exo_det:
            raise Unsupported(f"{name}: models with varexo_det", "function")
        T = _ml.scalar(samplesize, f"{name}: samplesize")
        if T != int(T) or T < 0:
            raise MatlabError(f"{name}: samplesize must be a non-negative integer")
        T = int(T)
        self.pull()
        self._pf_options()
        o = pf._resolve_options(m, False, {})
        linear = bool(self.opt_flag("linear")) if force_linear is None else force_linear
        if need_dseries_innovations and force_linear is None:
            linear = bool(self.opt_flag("linear"))
        params = m.params.copy()
        live = self._sim_live()
        ss = live["ss"]
        n, nx = m.n_endo, m.n_exo
        n_orig = int(m.raw.get("orig_endo_nbr", n))
        # --- initial conditions (backward_model.initialize)
        have_init_given = isinstance(initial, _ds.DSeries)
        if not (isinstance(initial, _ds.DSeries) or _empty(initial)):
            raise MatlabError("First input argument must be a dseries object or an empty array!")
        nlag_orig = int(info.get("orig_maximum_lag", 1))
        if _empty(initial):
            initial = self._initial_from_histval(name)
        have_init = True
        endo0, exo0, first, n0 = self._dseries_initial(initial, name)
        # --- innovations
        innovations = None
        if innov is not None and not _empty(innov):
            if not isinstance(innov, _ds.DSeries):
                raise MatlabError("Third argument must be a dseries object!" if need_dseries_innovations else
                                  f"{name}: innovations must be a matrix")
            if have_init_given and innov.init - 1 != first + (n0 - 1) and need_dseries_innovations:
                raise MatlabError("Time spans in first and third arguments should be contiguous!")
            if innov.nobs < T:
                raise MatlabError(f"Time span in third argument is too short (should not be less than {T}, the value of the second argument)")
            innovations = np.zeros((T, nx))
            for i, nm in enumerate(m.exo_names):
                if nm in innov.names:
                    innovations[:, i] = innov.data[:T, innov.names.index(nm)]
        elif innov is not None and not need_dseries_innovations:
            innovations = None
        drawn = False
        if innovations is None:
            # Dynare's draw: randn(T, k)*chol(Sigma_e restricted to the shocks with a positive variance)
            if self.opt("bnlms.set_dynare_seed_to_default", True):
                self.rng.u, self.rng.n = _ml._mt_stream(_F(0)), _ml._mt_stream(_F(0))
            dist = self.opt("bnlms.innovation_distribution", "gaussian")
            if dist != "gaussian":
                raise MatlabError(f"simul_backward_nonlinear_model:: {dist} distribution for the structural innovations is not (yet) implemented!")
            try:
                innovations = _bw.draw_innovations(self.rng, m.Sigma_e, T)
            except _bw.BackwardError as exc:
                raise MatlabError(str(exc)) from None
            drawn = True
        try:
            res = _bw.simulate(m, endo0, exo0, T, innovations, params, ss, o, linear=linear, rng=self.rng,
                               log=self.warnings.append)
        except (_bw.BackwardError, NotImplementedError) as exc:
            raise Unsupported(f"{name}: {exc}", "function") from None
        oo = self.oo_.clone()
        if drawn:
            bn = oo.get("bnlms") if isinstance(oo.get("bnlms"), Struct) else Struct()
            bn = bn.clone()
            pos = np.flatnonzero(np.diag(np.asarray(m.Sigma_e, float)) > 0)
            bn["shocks"] = R.mat(innovations[:, pos]) if pos.size else R.empty()
            oo["bnlms"] = bn
        oo["endo_simul"] = R.mat(res.endo)
        oo["exo_simul"] = R.mat(res.exo)
        # --- the dseries of the original endogenous variables and the exogenous variables
        nobs = n0 + T
        data = np.full((nobs, n_orig + nx), np.nan)
        data[:res.endo.shape[1], :n_orig] = res.endo[:n_orig].T
        data[:, n_orig:] = res.exo
        names = list(m.endo_names[:n_orig]) + list(m.exo_names)
        sim = _ds.DSeries(data, names, first)
        return sim, oo, res.errorflag

    def _dseries_initial(self, ds, name):
        """Initial conditions from a dseries (checkdatabase + the initialisation of backward_model.initialize)."""
        m = self.model
        info = m.info
        n, nx = m.n_endo, m.n_exo
        n_orig = int(m.raw.get("orig_endo_nbr", n))
        aux = m.raw.get("aux_vars", [])
        lli = m.lead_lag_incidence
        # get_lags_on_endogenous_variables / get_lags_on_exogenous_variables of backward_model.initialize
        lag_of = {int(i): 1 for i in (np.flatnonzero(lli[:n_orig, 0]) if lli.shape[1] and info["maximum_endo_lag"] else [])}
        for a in aux:
            if a.get("type") == 1:
                lag_of[a["orig_index"] - 1] = abs(a["orig_lead_lag"])
        exo_lag_of = {a["orig_index"] - 1: abs(a["orig_lead_lag"] - 1) for a in aux if a.get("type") == 3}
        aux_names = {m.endo_names[x["endo_index"] - 1] for x in aux if x.get("type") != 6}
        for i in sorted(lag_of):
            if m.endo_names[i] not in ds.names and m.endo_names[i] not in aux_names:     # checkdatabase adds the auxiliary variables
                raise MatlabError(f"You have to initialize the following endogenous variables: {m.endo_names[i]}\n"
                                  "Please fix the dseries object used for setting the initial conditions!")
        for i in sorted(exo_lag_of):
            if m.exo_names[i] not in ds.names:
                raise MatlabError(f"You have to initialize the following exogenous variables: {m.exo_names[i]}\n"
                                  "Please fix the dseries object used for setting the initial conditions!")
        maxlag = max(list(lag_of.values()) + list(exo_lag_of.values()), default=0)
        if maxlag > ds.nobs:
            raise MatlabError(f"The dseries object provided as first input argument should at least have {maxlag} periods!")
        endo0 = np.full((n, ds.nobs), np.nan)
        exo0 = np.full((ds.nobs, nx), np.nan)
        for i, nm in enumerate(m.endo_names):
            if nm in ds.names:
                endo0[i] = ds.data[:, ds.names.index(nm)]
        for i, nm in enumerate(m.exo_names):
            if nm in ds.names:
                exo0[:, i] = ds.data[:, ds.names.index(nm)]
        # the auxiliary variables the data do not hold (dynamic_set_auxiliary_series)
        # (checkdatabase calls dynamic_set_auxiliary_series, which sets every auxiliary variable that has a definition, also
        # those the database holds)
        def _set_aux(a):
            return a.get("type") != 6
        if any(_set_aux(a) for a in aux):
            live = self._sim_live()
            with np.errstate(all="ignore"):
                filled = _bw.aux_series(m, endo0, np.where(np.isnan(exo0), 0.0, exo0), m.params.copy(), live["ss"])
            for a in aux:
                if _set_aux(a):
                    endo0[a["endo_index"] - 1] = filled[a["endo_index"] - 1]
        for names_, lags_, rows in ((m.endo_names, lag_of, endo0), (m.exo_names, exo_lag_of, exo0.T)):
            for i, lg in lags_.items():
                if np.any(np.isnan(rows[i][ds.nobs - lg:])):
                    raise MatlabError(f"Variable {names_[i]} should not have a NaN value in period "
                                      f"{ds.init + (ds.nobs - 1)}.\nPlease fix the dseries object used for setting the initial conditions!")
        return endo0, exo0, ds.init, ds.nobs

    def _initial_from_histval(self, name):
        """The dseries ``initialize.m`` builds from ``M_.endo_histval`` / ``M_.exo_histval`` when the initial conditions are
        empty (it reads them as the driver wrote them: one column per period up to 0, the columns of the first ``orig_endo_nbr``
        entries as ``yinitdata(:,1)``).  Dynare's code is followed to the letter, which is only meaningful for
        ``M_.maximum_lag == 1``; other models are refused."""
        m = self.model
        info = m.info
        n, nx = m.n_endo, m.n_exo
        n_orig = int(m.raw.get("orig_endo_nbr", n))
        eh = np.asarray(farr(self.M_["endo_histval"]), float)
        xh = np.asarray(farr(self.M_["exo_histval"]), float)
        if not eh.size:
            raise MatlabError(f"{name}: the initial conditions are not given and M_.endo_histval is empty: a histval block is needed")
        if int(info["maximum_lag"]) != 1:
            raise Unsupported(f"{name}: initial conditions from histval for a model with M_.maximum_lag > 1 (Dynare's initialize.m "
                              "reads only the first column of M_.endo_histval)", "function")
        L = int(info.get("orig_maximum_lag", 1))
        yinit = np.zeros((n_orig, L))
        yinit[:, 0] = eh.reshape(-1, order="F")[:n_orig]
        xinit = np.zeros((nx, L))
        aux = m.raw.get("aux_vars", [])
        if int(info.get("orig_maximum_endo_lag", 1)) > 1:
            for i, a in enumerate(aux, start=1):
                if a.get("type") == 1:
                    yinit[a["orig_index"] - 1, abs(a["orig_lead_lag"])] = eh.reshape(-1, order="F")[n_orig + i - 1]
            yinit = yinit[:, ::-1]
        if int(info.get("orig_maximum_exo_lag", 0)) > 0:
            flat = xh.reshape(-1, order="F")
            rep = bool(getattr(m, "_replicate_dynare_bugs", False))
            for i, a in enumerate(aux, start=1):
                if a.get("type") == 3:
                    k = n_orig + i - 1
                    c, o = abs(a["orig_lead_lag"]), a["orig_index"] - 1
                    # initialize.m reads M_.exo_histval(M_.orig_endo_nbr+i), an element of another variable; the exogenous
                    # variable's own value (period 0 only: M_.exo_histval has one column) is what is meant
                    good = flat[o] if (c == 0 and o < flat.size) else 0.0
                    if (k >= flat.size or flat[k] != good) and dynare_bug("backward-lagged-exogenous-history", rep, m):
                        if k >= flat.size:
                            raise MatlabError(f"index ({k + 1}): out of bound; value {k + 1} out of bound {flat.size}")
                        good = flat[k]
                    xinit[o, c] = good
            xinit = xinit[:, ::-1]
        return _ds.DSeries(np.hstack([yinit.T, xinit.T]), list(m.endo_names[:n_orig]) + list(m.exo_names), _ds.Date(1, 1))

    # ------------------------------------------------------------------------------ impulse response functions
    def fn_backward_model_irf(self, args, nargout):
        """``[deviations, baseline, irfs] = backward_model_irf(initialcondition, innovationbaseline, listofshocks,
        listofvariables[, periods[, transform]])`` (matlab/+backward_model/irf.m)."""
        R = _R()
        _ds.HOST = self
        if not 4 <= len(args) <= 6:
            raise MatlabError("Invalid call to backward_model_irf")
        initial, base, shocks, variables = args[:4]
        if isinstance(base, _ds.DSeries) and base.nobs == 0:
            base = np.zeros((0, 0))                             # dseries(): isempty
        m = self.model
        n, nx = m.n_endo, m.n_exo
        n_orig = int(m.raw.get("orig_endo_nbr", n))
        if m.info["maximum_lead"]:
            raise MatlabError("backward_model_irf:: The specified model is not backward looking!")
        if m.n_exo_det:
            raise Unsupported("backward_model_irf: models with varexo_det", "function")
        periods = 40 if len(args) < 5 else _ml.scalar(args[4], "backward_model_irf: periods")
        if periods != int(periods) or periods < 1:
            raise MatlabError("backward_model_irf: periods must be a positive integer")
        periods = int(periods)
        if len(args) > 5 and not _empty(args[5]):
            raise Unsupported("backward_model_irf with a transformation function", "function")
        self.pull()
        self._pf_options()
        o = pf_resolve = _pfmod()._resolve_options(m, False, {})
        linear = bool(self.opt_flag("linear"))
        if _empty(initial):
            eh = np.asarray(farr(self.M_["endo_histval"]), float)
            if not eh.size:
                raise MatlabError("Use histval block to set the initial condition.")
            initial = _ds.DSeries(eh.reshape(n, -1, order="F").T, list(m.endo_names), _ds.Date(1, 1))
        if not isinstance(shocks, Cell):
            raise MatlabError("Third input argument has to be a cell of string or dseries objects!")
        items = list(shocks.items)
        if all(isinstance(x, str) for x in items):
            deterministic = False
        elif all(isinstance(x, _ds.DSeries) for x in items):
            deterministic = True
        else:
            raise MatlabError("Elements of third input argument must all be char arrays or dseries objects!")
        if not isinstance(initial, _ds.DSeries):
            raise MatlabError("First input argument must be a dseries object or an empty array!")
        last0 = initial.init + (initial.nobs - 1)
        if deterministic:
            for i, sh in enumerate(items, start=1):
                if any(nm not in m.exo_names for nm in sh.names):
                    raise MatlabError(f"In experiment n\u00b0{i}, some of the declared shocks are unknown!")
                if not (last0 < sh.init):
                    raise MatlabError(f"In experiment n\u00b0{i}, the shock period must follow {last0}!")
        if _empty(variables) or (isinstance(variables, Cell) and not variables.items):
            variables = Cell(list(m.endo_names[:n_orig]), (n_orig, 1))
        if not isinstance(variables, Cell):
            raise MatlabError("Fourth input argument has to be a cell of row char arrays or an empty object.")
        varnames = [str(v) for v in variables.items]
        # default initial conditions for the innovations
        cols, names = [initial.data], list(initial.names)
        for nm in m.exo_names:
            if nm not in initial.names:
                cols.append(np.zeros((initial.nobs, 1)))
                names.append(nm)
        initial = _ds.DSeries(np.hstack(cols), names, initial.init)
        Innov = np.zeros((periods, nx))
        if not _empty(base):
            if not isinstance(base, _ds.DSeries):
                raise MatlabError("If not empty, the second argument has to be a dseries object!")
            if base.init - last0 != 1:
                raise MatlabError("The first date of the second input argument must follow the last date of the first input argument!")
            if base.nobs < periods:
                raise MatlabError(f"The second input argument must at least have {periods} observations or lower the number of periods.")
            for i, nm in enumerate(m.exo_names):
                if nm in base.names:
                    Innov[:, i] = base.data[:periods, base.names.index(nm)]
        endo0, exo0, first, n0 = self._dseries_initial(initial, "backward_model_irf")
        if not deterministic:
            Sigma = np.asarray(m.Sigma_e, float)
            if not np.any(Sigma):
                raise MatlabError("You did not specify the size of the shocks!")
            C = _lower_cholesky(Sigma, float(self.opt("add_tiny_number_to_cholesky", 1e-14)))
        params, live = m.params.copy(), self._sim_live()

        def simulate(innov):
            try:
                return _bw.simulate(m, endo0, exo0, periods, innov, params, live["ss"], o, linear=linear, rng=self.rng,
                                    log=self.warnings.append)
            except (_bw.BackwardError, NotImplementedError) as exc:
                raise Unsupported(f"backward_model_irf: {exc}", "function") from None

        def as_ds(y):
            return _ds.DSeries(y[:n_orig].T, list(m.endo_names[:n_orig]), first)

        r0 = simulate(Innov)
        if r0.errorflag:
            raise MatlabError("Simulation failed. Cannot simulate baseline.")
        y0 = r0.endo
        deviations, irfs = Struct(), Struct()
        for i, sh in enumerate(items, start=1):
            innov = Innov.copy()
            if deterministic:
                for j, nm in enumerate(sh.names):
                    k = m.exo_names.index(nm)
                    for l in range(sh.nobs):
                        t = (sh.init + l) - last0                      # position in the simulation, 1-based
                        innov[t - 1, k] += sh.data[l, j]
                name = f"experiment_{i}"
            else:
                if sh not in m.exo_names:
                    raise MatlabError(f"backward_model_irf: Exogenous variable {sh} is unknown!")
                innov[0, :] += C[:, m.exo_names.index(sh)]
                name = sh
            r1 = simulate(innov)
            if r1.errorflag:
                self.warnings.append(f"Simulation failed. Cannot compute IRF for {name}.")
                continue
            innov_ds = _ds.DSeries(innov, list(m.exo_names), last0 + 1)
            deviations[name] = _ds.hcat([as_ds(r1.endo - y0).extract(varnames), innov_ds])
            if nargout > 2:
                irfs[name] = _ds.hcat([as_ds(r1.endo).extract(varnames), innov_ds])
        out = [deviations]
        if nargout > 1:
            baseline = as_ds(y0)
            if isinstance(base, _ds.DSeries) and base.nobs:      # merge(baseline, innovationbaseline): the names sorted
                both = _ds.hcat([baseline, base])
                baseline = both.extract(sorted(both.names))
            out.append(baseline)
        if nargout > 2:
            out.append(irfs)
        return out

    def fn_backward_model_forecast(self, args, nargout):
        """``forecasts = backward_model_forecast(initialcondition[, listofvariables[, periods[, withuncertainty]]])``
        (matlab/+backward_model/forecast.m): the point forecast and, with uncertainty, the mean, median, standard deviation and the
        95% bounds of 1000 simulations with innovations drawn from the covariance matrix of the shocks."""
        _ds.HOST = self
        if not 1 <= len(args) <= 4:
            raise MatlabError("Invalid call to backward_model_forecast")
        m = self.model
        n, nx = m.n_endo, m.n_exo
        n_orig = int(m.raw.get("orig_endo_nbr", n))
        if m.info["maximum_lead"]:
            raise MatlabError("backward_model_forecast:: The specified model is not backward looking!")
        if m.n_exo_det:
            raise Unsupported("backward_model_forecast: models with varexo_det", "function")
        initial = args[0]
        if not isinstance(initial, _ds.DSeries):
            raise MatlabError("First input argument must be a dseries object or an empty array!")
        variables = list(m.endo_names) if len(args) < 2 else args[1]
        if isinstance(variables, Cell):
            variables = [str(v) for v in variables.items]
        periods = 8 if len(args) < 3 else _ml.scalar(args[2], "backward_model_forecast: periods")
        uncertainty = False if len(args) < 4 else bool(np.asarray(args[3]).reshape(-1)[0])
        if periods != int(periods) or periods < 1:
            raise MatlabError("backward_model_forecast: the number of periods must be a positive integer")
        periods = int(periods)
        self.pull()
        self._pf_options()
        o = _pfmod()._resolve_options(m, False, {})
        linear = bool(self.opt_flag("linear"))
        start = initial.init + initial.nobs
        cols, names = [initial.data], list(initial.names)
        for nm in m.exo_names:
            if nm not in initial.names:
                cols.append(np.zeros((initial.nobs, 1)))
                names.append(nm)
        initial = _ds.DSeries(np.hstack(cols), names, initial.init)
        endo0, exo0, first, n0 = self._dseries_initial(initial, "backward_model_forecast")
        idy = []
        for v in variables:
            if v not in m.endo_names:
                raise MatlabError(f"backward_model_forecast:: Variable {v} is unknown!")
            idy.append(list(m.endo_names).index(v))
        if any(j >= n_orig for j in idy):
            raise MatlabError("index out of bound; value exceeds the number of original endogenous variables")
        B = 1000
        if uncertainty:
            C = _lower_cholesky(np.asarray(m.Sigma_e, float), float(self.opt("add_tiny_number_to_cholesky", 1e-14)))
        params, live = m.params.copy(), self._sim_live()

        def simulate(innov):
            try:
                return _bw.simulate(m, endo0, exo0, periods, innov, params, live["ss"], o, linear=linear, rng=self.rng,
                                    log=self.warnings.append)
            except (_bw.BackwardError, NotImplementedError) as exc:
                raise Unsupported(f"backward_model_forecast: {exc}", "function") from None

        r0 = simulate(np.zeros((periods, nx)))
        if r0.errorflag:
            raise MatlabError("Simulation failed.")
        out = Struct()
        out["pointforecast"] = _ds.DSeries(r0.endo[idy].T, variables, first)
        out["start"] = start
        if uncertainty:
            arr = np.zeros((len(idy), periods + n0, B))
            for b in range(B):
                innov = (C @ self.rng.randn((nx, periods))).T
                r = simulate(innov)
                if r.errorflag:
                    raise MatlabError("Simulation failed.")
                arr[:, :, b] = r.endo[idy]
            out["meanforecast"] = _ds.DSeries(arr.mean(axis=2).T, variables, first)
            out["medianforecast"] = _ds.DSeries(np.median(arr, axis=2).T, variables, first)
            out["stdforecast"] = _ds.DSeries(arr.std(axis=2).T, variables, first)
            arr.sort(axis=2)
            out["lb"] = _ds.DSeries(arr[:, :, int(round(0.025 * B)) - 1].T, variables, first)
            out["ub"] = _ds.DSeries(arr[:, :, int(round(0.975 * B)) - 1].T, variables, first)
        return [out]

    def fn_set_historical_values(self, args, nargout):
        """``set_historical_values ds 1991Q1`` / ``set_historical_values(ds, initialperiod)``: M_.endo_histval and M_.exo_histval
        from a dseries (matlab/set_historical_values.m)."""
        R = _R()
        if len(args) != 2:
            raise MatlabError("Invalid call to set_historical_values")
        ds, per = args
        if isinstance(ds, str):
            sc = self.I.scope_stack[-1]
            if ds not in sc.vars:
                raise MatlabError(f"'{ds}' undefined")
            ds = sc.vars[ds]
        if isinstance(per, str):
            per = _ds.as_date(per)
        if not isinstance(ds, _ds.DSeries) or not isinstance(per, _ds.Date):
            raise Unsupported("set_historical_values with arguments that are not a dseries and a date", "function")
        m = self.model
        n, nx = m.n_endo, m.n_exo
        n_orig = int(m.raw.get("orig_endo_nbr", n))
        maxlag = int(m.info["maximum_lag"])
        aux = m.raw.get("aux_vars", [])
        lli = m.lead_lag_incidence
        eh = np.zeros((n, maxlag))

        def value(nm, date):
            k = date - ds.init
            if k < 0 or k >= ds.nobs:
                raise MatlabError("dseries::subsref: Wrong date (out of bounds)")
            return ds.data[k, ds.names.index(nm)]

        k = 0
        for i in range(n):
            if i < n_orig:
                if lli[i, 0] > 0:
                    if m.endo_names[i] not in ds.names:
                        raise MatlabError(f"Can't find {m.endo_names[i]} in dseries")
                    eh[i, maxlag - 1] = value(m.endo_names[i], per)
            else:
                a = aux[k]
                if a.get("type") == 1:
                    nm = m.endo_names[a["orig_index"] - 1]
                    if nm not in ds.names:
                        raise MatlabError(f"Can't find {nm} in dseries")
                    eh[i, maxlag - 1] = value(nm, per + int(a["orig_lead_lag"]))
                k += 1
        xh = np.zeros((nx, maxlag))
        avail = [nm in ds.names for nm in m.exo_names]
        for t in range(1, int(m.info.get("maximum_exo_lag", m.info.get("orig_maximum_exo_lag", 0))) + 1):
            for i in range(nx):
                if avail[i]:
                    xh[i, maxlag - t] = value(m.exo_names[i], per - t)
        self.set_M("endo_histval", R.mat(eh))
        self.set_M("exo_histval", R.mat(xh))
        return []

    # ------------------------------------------------------------------------------ static models
    def fn_simul_static_model(self, args, nargout):
        """``[simulation, oo_, errorflag] = simul_static_model(samplesize, innovations)`` (matlab/backward/simul_static_model.m
        calls backward_model.simul_static_model(M_, options_, oo_, samplesize, innovations))."""
        R = _R()
        if len(args) not in (1, 2):
            raise MatlabError("Invalid call to simul_static_model")
        m = self.model
        if m.info["maximum_lag"]:
            raise MatlabError(f"{self.name}.mod has lagged variables, but it should be a static model.")
        if m.info["maximum_lead"]:
            raise MatlabError(f"{self.name}.mod has leaded variables, but it should be a static model.")
        if m.n_exo_det:
            raise Unsupported("simul_static_model: models with varexo_det", "function")
        T = int(_ml.scalar(args[0], "samplesize"))
        innov = args[1] if len(args) > 1 else None
        self.pull()
        self._pf_options()
        pf = _pfmod()
        o = pf._resolve_options(m, False, {})
        n, nx = m.n_endo, m.n_exo
        n_orig = int(m.raw.get("orig_endo_nbr", n))
        oo = self.oo_.clone()
        init = _ds.Date(1, 1)
        if innov is None or _empty(innov):
            if self.opt("bnlms.set_dynare_seed_to_default", True):
                self.rng.u, self.rng.n = _ml._mt_stream(_F(0)), _ml._mt_stream(_F(0))
            if self.opt("bnlms.innovation_distribution", "gaussian") != "gaussian":
                raise MatlabError("the distribution for the structural innovations is not (yet) implemented!")
            try:
                exo = _bw.draw_innovations(self.rng, m.Sigma_e, T)
            except _bw.BackwardError as exc:
                raise MatlabError(str(exc)) from None
            pos = np.flatnonzero(np.diag(np.asarray(m.Sigma_e, float)) > 0)
            bn = oo.get("bnlms").clone() if isinstance(oo.get("bnlms"), Struct) else Struct()
            bn["shocks"] = R.mat(exo[:, pos]) if pos.size else R.empty()
            oo["bnlms"] = bn
        else:
            if not isinstance(innov, _ds.DSeries):
                raise MatlabError("simul_static_model: the innovations must be a dseries object")
            if innov.nobs < T:
                raise MatlabError(f"Time span in third argument is too short (should not be less than {T}, the value of the second argument)")
            exo = np.zeros((T, nx))
            for i, nm in enumerate(m.exo_names):
                if nm in innov.names:
                    exo[:, i] = innov.data[:T, innov.names.index(nm)]
            init = innov.init
        try:
            endo, failed = _bw.static_simulate(m, exo, m.params.copy(), o, self.rng)
        except _bw.BackwardError as exc:
            raise Unsupported(f"simul_static_model: {exc}", "function") from None
        for t in failed:
            self.warnings.append(f"simul_static_mode: Nonlinear solver failed in period {t}.")
        # backward_model.simul_static_model assigns oo_.endo_simul(:,t) period by period: columns of an earlier, longer
        # oo_.endo_simul beyond samplesize are kept (and a shorter one is padded with zeros)
        prior = oo.get("endo_simul")
        prior = np.asarray(farr(prior), float) if isinstance(prior, np.ndarray) and prior.ndim == 2 and prior.shape[0] == endo.shape[0] else None
        if prior is not None and prior.size:
            full = np.zeros((endo.shape[0], max(prior.shape[1], endo.shape[1])))
            full[:, :prior.shape[1]] = prior
            full[:, :endo.shape[1]] = endo
            oo["endo_simul"] = R.mat(full)
        else:
            oo["endo_simul"] = R.mat(endo)
        oo["exo_simul"] = R.mat(exo)
        sim = _ds.DSeries(np.hstack([endo[:n_orig].T, exo]), list(m.endo_names[:n_orig]) + list(m.exo_names), init)
        self.set_global("oo_", oo)
        return [sim, oo, np.bool_(bool(failed))][:max(nargout, 1)]

    # ------------------------------------------------------------------------------ model inversion
    def fn_model_inversion(self, args, nargout):
        """``[endogenousvariables, exogenousvariables] = model_inversion(constraints, exogenousvariables, initialconditions,
        M_, options_, oo_)``: the models without leads (backward_model.inversion, static_model_inversion), and a model with
        leads as a perfect-foresight problem with controlled paths for each informational period."""
        if len(args) != 6:
            raise MatlabError("model_inversion: This routine require six input arguments!")
        constraints, exogenous, init = args[0], args[1], args[2]
        if not isinstance(constraints, _ds.DSeries):
            raise MatlabError("model_inversion: First input argument must be a dseries object!")
        if not isinstance(exogenous, _ds.DSeries):
            raise MatlabError("model_inversion: Second input argument must be a dseries object!")
        if not _empty(init) and not isinstance(init, _ds.DSeries):
            raise MatlabError("model_inversion: Third input argument must be a dseries object!")
        if not isinstance(args[3], Struct):
            raise MatlabError("model_inversion: Last input argument must be structures (M_)!")
        m = self.model
        if m.n_exo_det:
            raise Unsupported("model_inversion: models with varexo_det", "function")
        crange = constraints.dates_list()
        instruments = exogenous.ml_index([_ds.DateArray(crange)])
        free = [nm for j, nm in enumerate(instruments.names) if np.all(np.isnan(instruments.data[:, j]))]
        if len(free) != constraints.vobs:
            raise MatlabError("The number of instruments must be equal to the number of constrained variables!")
        observed_flag = exogenous.vobs > constraints.vobs
        self.pull()
        self._pf_options()
        pf = _pfmod()
        o = pf._resolve_options(m, False, {})
        live = self._sim_live()
        ss, params = live["ss"], m.params.copy()
        n, nx = m.n_endo, m.n_exo
        exo_all = exogenous.extract(list(m.exo_names))                  # exogenousvariables{exo_names{:}}
        static = not m.info["maximum_lag"]
        y_init = None
        endo0 = exo0 = None
        if not static:
            if _empty(init):
                raise MatlabError("model_inversion: initial conditions are needed for a model with lags")
            # checkdatabase: the auxiliary variables, then the endogenous variables the period before the first constraint
            endo0 = np.full((n, init.nobs), np.nan)
            for i, nm in enumerate(m.endo_names):
                if nm in init.names:
                    endo0[i] = init.data[:, init.names.index(nm)]
            exo0 = np.zeros((init.nobs, nx))
            for i, nm in enumerate(m.exo_names):
                if nm in init.names:
                    exo0[:, i] = init.data[:, init.names.index(nm)]
            aux = [a for a in m.raw.get("aux_vars", []) if a.get("type") != 6]
            if any(m.endo_names[a["endo_index"] - 1] not in init.names for a in aux):
                with np.errstate(all="ignore"):
                    filled = _bw.aux_series(m, endo0, np.where(np.isnan(exo0), 0.0, exo0), params, ss)
                for a in aux:
                    if m.endo_names[a["endo_index"] - 1] not in init.names:
                        endo0[a["endo_index"] - 1] = filled[a["endo_index"] - 1]
        if m.info["maximum_lead"]:
            return self._model_inversion_forward(constraints, exo_all, init, endo0, free, observed_flag, live, params, o,
                                                 crange)[:max(nargout, 1)]
        if not static:
            k = (crange[0] - 1) - init.init
            if k < 0 or k >= init.nobs:
                raise MatlabError("dseries::subsref: Indices are out of bounds!")
            y_init = endo0[:, k]
        first = crange[0]
        k0 = first - exo_all.init
        if k0 < 0 or k0 + constraints.nobs > exo_all.nobs:
            raise MatlabError("model_inversion: the exogenous variables do not cover the periods of the constraints")
        try:
            Y, X = _bw.invert(m, constraints.data, constraints.names, exo_all.data[k0:k0 + constraints.nobs], m.exo_names, free,
                              y_init, params, ss, o, static=static, rng=self.rng)
        except _bw.BackwardError as exc:
            raise MatlabError(f"model_inversion: {exc}") from None
        endo = _ds.DSeries(Y.T, list(m.endo_names), first)
        exo = _ds.DSeries(X, list(m.exo_names), first)
        return [endo, exo][:max(nargout, 1)]

    def _model_inversion_forward(self, constraints, exo_all, init, endo0, free, observed_flag, live, params, o, crange):
        """model_inversion.m for a model with leads: for each period of the constraints, a perfect-foresight problem over the
        remaining periods plus 25 extra ones in which only the first period has controlled paths (the constrained endogenous
        variables are exogenized, the free innovations endogenized); the solution of one problem is the starting point of
        the next.  Returns ``[endogenousvariables, exogenousvariables]``."""
        pf = _pfmod()
        m = self.model
        n, nx = m.n_endo, m.n_exo
        lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
        ndat = len(crange)
        extra_periods = 25
        total = ndat + extra_periods
        ss, xss = live["ss"], live["xss"]
        endo_simul = np.tile(ss, (lag + total + lead, 1))
        exo_simul = np.tile(xss, (lag + total + lead, 1))
        if _empty(init) and lag:
            raise MatlabError("model_inversion: initial conditions are needed for a model with lags")
        if not _empty(init):
            first_init = crange[0] - lag
            k0 = first_init - init.init
            if k0 < 0 or k0 + ndat + lag > init.nobs:
                raise MatlabError("dseries::subsref: Indices are out of bounds!")
            nob = ndat + lag
            for j, nm in enumerate(init.names):
                col = init.data[k0:k0 + nob, j]
                if nm in m.endo_names:
                    endo_simul[:nob, m.endo_names.index(nm)] = col
                elif nm in m.exo_names and lag > 0:
                    exo_simul[:lag, m.exo_names.index(nm)] = col[:lag]
        # the endogenous variables the auxiliary variables stand for are in initialconditions after checkdatabase
        if endo0 is not None:
            k0 = (crange[0] - lag) - init.init
            for i in range(n):
                if m.endo_names[i] not in init.names and not np.all(np.isnan(endo0[i, k0:k0 + ndat + lag])):
                    endo_simul[:ndat + lag, i] = endo0[i, k0:k0 + ndat + lag]
        o = dict(o)
        o["stack_solve_algo"] = 0
        o["linear_approximation"] = False
        o["endogenous_terminal_period"] = False
        o["lmmcp.status"] = False
        iy = [m.endo_names.index(nm) for nm in constraints.names]
        ix = [m.exo_names.index(nm) for nm in free]
        observed = [j for j, nm in enumerate(m.exo_names) if nm not in free] if observed_flag else []
        for p in range(1, ndat + 1):
            periods = total - p + 1
            if observed:
                row = crange[p - 1] - exo_all.init
                for j in observed:
                    exo_simul[p - 1 + lag, j] = exo_all.data[row, j]
            cp = [dict(exogenize_id=[], endogenize_id=[], values=[], learnt_in=[]) for _ in range(periods)]
            for i in range(constraints.vobs):
                cp[0]["exogenize_id"].append(iy[i])
                cp[0]["endogenize_id"].append(ix[i])
                cp[0]["values"].append(float(constraints.data[p - 1, i]))
                cp[0]["learnt_in"].append(1)
            endo_tmp, exo_tmp = endo_simul[p - 1:].copy(), exo_simul[p - 1:].copy()
            sim = pf._Sim(m, params, endo_tmp, exo_tmp, ss, xss, None, None, o, False, None, cp)
            try:
                endo_tmp, success, _, _, exo_tmp = sim.core(endo_tmp, exo_tmp, ss, xss, periods, cp)
            except (ValueError, pf.PerfectForesightError) as exc:
                raise MatlabError(str(exc)) from None
            if not success:
                raise MatlabError(f"model_inversion: inversion failure in period {p}")
            endo_simul[p - 1:] = endo_tmp
            exo_simul[p - 1:] = exo_tmp
        nrow = ndat + lag
        start = crange[0] - lag
        endo = _ds.DSeries(endo_simul[:nrow], list(m.endo_names), start)
        exo = _ds.DSeries(exo_simul[:nrow], list(m.exo_names), start)
        return [endo, exo]
