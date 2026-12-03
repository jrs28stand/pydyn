# Octave reference results for Dynare 7.2's test suite

This branch holds no code. It records the results of running Dynare 7.2's own test suite under Octave once, so that pydyn and JDyn can compare against them without running Octave again.

**Contents**
- **The results, as `accept_ref_light.tar.gz.part00`–`part03`** (150 MB in total).
  - Reassemble and unpack with `cat accept_ref_light.tar.gz.part* > accept_ref_light.tar.gz && tar xzf accept_ref_light.tar.gz`.
  - sha256 of the joined file: `e999594e3c811c0be608dc407d2ace5e3ca17bbead8c4c6162fb49330e8757a8`.
  - It unpacks to `accept_ref/`.
  - It holds every test's `.json` and `.log`, and every result file of 5 MB or less.
- **Result files over 5 MB (26 files) are kept separately.**
  - 16 of them (393 MB) are on branch `accept-ref-octave-large`, in nine parts. They unpack into the same `accept_ref/` tree.
  - The other 10 are the heterogeneous-agent models (284 MB). Neither port supports these models, so they are not published; regenerate them with `tools/accept_octave.py --only heterogeneity` if needed.
  - All 26 are listed in `heavy_not_included.txt`.
- **`index.csv`.** One row per test file, with these columns:
  - `test`: the path relative to Dynare's `tests/`, or `examples/...`;
  - `status`;
  - `elapsed_s`: wall-clock seconds;
  - `mat_bytes` and `mat_sha256` for the saved results;
  - Dynare's error message, where there was one.
- **`tools/`.** The runner as used: `accept_manifest.py` builds the test list, `accept_octave.py` runs it, and `accept_save.m` saves the results. These are snapshots; the maintained copies are in `tools/` on pydyn's main line.

**What each test produced** (as `<test path>.mat`, `.json` and `.log`, plus any files the test itself wrote)
- **`.mat`:** Dynare's `oo_`, the `M_` fields needed for comparison, and the `options_` fields used. The `.mat` files are saved with Octave's `-mat7-binary`. Objects that cannot be saved (dseries, dates, function handles) are removed recursively.
- **`.json`:** the run's status, message and elapsed time, whether a `.mat` exists, whether the test is expected to fail, and the arguments passed to `dynare`.
- **`.log`:** Octave's console output.

**Statuses** (846 entries from 708 manifest entries, since multi-file tests produce one entry per file)

| Status | Entries |
|---|---|
| ok | 732 |
| dynare-error | 36 |
| xfail (expected to fail) | 34 |
| timeout (over 900 s) | 30 |
| m-runner (companion `.m` test, not run) | 12 |
| no-result | 2 |

## Provenance

- **Dynare source:** the Debian upstream tarball `dynare_7.2.orig.tar.xz` (Dynare 7.2, announced 2026-09-11).
  - sha256 `88204354739547117b315e8fa3f8780a7570c576efd12f6a292f2a2468bb7a3c`
  - It is a release tarball, not a git checkout, so there is no commit hash.
  - Two local changes:
    - the datatypes check in `matlab/dynare_config.m` is turned into a warning, because Octave 8.4 lacks some of what it checks;
    - figure functions are stubbed during runs, because there is no graphics toolkit.
- **Preprocessor:** built from that tarball with Meson 1.3.2 (`buildtype=release`, `build_for=octave`) and g++ 13.3.0 on Ubuntu 24.04.5. Its path was `build-octave/preprocessor/src/dynare-preprocessor`.
- **Octave:** GNU Octave 8.4.0 (Ubuntu package), run headless as `GLIBC_TUNABLES=glibc.rtld.execstack=2 octave --no-gui --quiet`, with `addpath <src>/matlab`.
- **How tests were run:** each test was copied with its whole folder into a fresh scratch directory and run with `nograph`, mimicking `tests/run_test_octave.m`. Multi-file entries ran in order, so later files see earlier files' outputs. Two tests ran in parallel at a time.

## Elapsed times: use with care for benchmarking

`elapsed_s` is wall-clock time for the whole `dynare` call: Octave start-up, preprocessing, the run, and saving.
- The machine had 2 cores and two tests ran at once.
- Other jobs, including pydyn's test suite and other agents' Octave runs, were often running at the same time.
- The times therefore show which tests are heavy (median 5.2 s; 10.4 h in total over the ok runs), but they are not benchmark-grade. For the benchmark table, re-time the chosen tests under the agreed protocol: one machine, one thread, warm and cold runs.

Generated on 2026-11-24 from pydyn's acceptance tooling.

## Additional references (2026-12-03): replayed prior draws and LaTeX files

Two override sets added by pydyn PR #47 (pydyn `main` 0e634e4). Same Dynare 7.2 / Octave 8.4 installation and harness as above.

- **`accept_ref_replay.tar.gz`** (14 MB; unpacks to `accept_ref_replay/`, 20 MB): references for the ten files whose compared fields depend on prior draws (gamma, beta, inverse-gamma, Weibull priors through Octave's `randg`/`rande`, which `set_dynare_seed` does not seed, so Octave cannot repeat its own run). They were regenerated with shadowing `randg.m`/`rande.m` on Octave's path (pydyn's `tools/replay_octave/`) that record every call; each test has an `<id>.replay.txt` with the recorded draws in call order. A port that replays these draws in the same order can compare these files exactly; one that cannot should keep using the main store for them. For these ten ids, the files here **replace** the main store's.
- **`accept_ref_tex.tar.gz`** (2 MB; unpacks to `accept_ref_tex/`, 3.9 MB): the `.tex` files Dynare writes (preprocessor model files, `write_latex_*` tables, `collect_latex_files` binders, estimation/identification tables, figure loaders) for the test files with LaTeX output, kept by `tools/accept_octave.py` with `PYDYN_ACCEPT_TEX_DIR`. pydyn compares them with `tools/accept_tex.py` (exact after normalising line endings and the date line; numbers to 1e-8 relative or one unit of the last printed digit).
- **`accept_ref_overrides.json`**: the list of ids served from `accept_ref_replay` (a copy of pydyn's `tools/accept_ref_overrides.json`).

sha256:
    3b557a3719f87156211d3b59c845d13b812228190391c8a62f61135a7245dabc  accept_ref_replay.tar.gz
    e72657078bb8fbb9097fd0d9fc776d2304a291d00c64551cb1815fc1440f594c  accept_ref_tex.tar.gz
