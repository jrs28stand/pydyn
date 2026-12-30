# Record and replay of Octave's unseeded generators

Dynare seeds Octave's `rand` and `randn` (`set_dynare_seed`, the default seed 0 unless the .mod file says otherwise), and pydyn
reproduces those streams (`pydyn/octave_rng.py`).  It does **not** seed `randg` (gamma), `rande` (exponential) or `randp`.  The
`gamrnd` and `betarnd` of Octave's statistics package, and with them the gamma, beta and inverse gamma priors of
`dprior.draw` / `prior_sampler`, call `randg`; the Weibull prior (`wblrnd`) calls `rande`.  A Dynare run that draws from those
priors cannot be repeated, in Octave or here, and no statement of the form "pydyn agrees with Dynare" can be made about the
numbers themselves.

The comparison that can be made is the one with the same random numbers.  `pydyn.replay` is a *replay stream* for any of these
generators:

* **Octave side (reference generation only).**  `tools/replay_octave/randg.m` and `rande.m` shadow the built-ins: they call
  `builtin(...)` and, through `pydyn_record_call.m`, append every call (the arguments with their shapes, the values returned) to
  the file named by the environment variable `PYDYN_REPLAY_RECORD`, one JSON line per call.  The numbers the built-in returns are
  not changed.  Put `tools/replay_octave` on the path in front of Dynare's and set the variable.  (`tools/accept_octave.py` does
  this per test when `PYDYN_ACCEPT_RECORD_DIR` is set: `<dir>/<test>.replay.txt`.)
* **pydyn side.**  The code that draws calls `replay.randg(a, sz, cls)` and `replay.rande(sz, cls)` with the arguments Octave's own
  code uses (`pydyn.prior_sampler.gamrnd` is `theta * randg(k, [1 1], "double")` for scalars, `theta(valid) .* randg(k(valid),
  "double")` for vectors, as the statistics package; `betarnd` makes the call for `a`, then the one for `b`; `wblrnd` is
  `lambda .* rande(sz) .^ (1 ./ k)`; the sampler of `olsgibbs`, `pydyn/semistructural/gibbs.py`, calls `randg` once per draw).  Normally these return numbers of a numpy generator (`replay.seed(s)` reseeds it).
* **The switch.**  Replay is never on by default.  Turn it on explicitly: `with replay.using("recording.txt"):` (tests),
  `replay.activate(path)` / `replay.deactivate()`, or the environment variable `PYDYN_REPLAY_FILE` (read when a generator is first
  called; the acceptance runner sets it per test from `PYDYN_ACCEPT_REPLAY_DIR`).  While a recording is active the calls return
  the recorded values in order.  A call whose function, argument values or argument shapes differ from the recording, or that comes
  after the last recorded call, raises `replay.ReplayError` saying which call (number, function, argument) differs;
  `Recording.finished()` tells whether every recorded call was used.

The replay stream is generic: another unseeded Octave generator is one more shadowing `.m` file (copy `randg.m`, change the name)
and one more function in `pydyn/replay.py` that asks the recording for its next call.

## Where pydyn draws through the stream

Every place where Dynare calls `gamrnd`, `betarnd`, `wblrnd` (that is `randg`/`rande`) goes through `pydyn.prior_sampler.draw`
(a port of `@dprior/draw.m`) while a recording is active, and through numpy's generator otherwise (`samplers.prior_draw`
decides).  That covers `prior_function`/`posterior_function` draws, the slice sampler's chain starts and `use_prior_draws`
draws, the initial particles of SMC/HSSMC/DSMH, the Monte Carlo of `identification` (`Identification.prior_draw`), the `prior`
command's sampler and `prior_posterior_statistics('prior', ...)`.  The order and number of calls are the ones of `draw.m`
(uniform, Gaussian, gamma, beta, inverse gamma 1, inverse gamma 2, Weibull; a redraw only for the elements outside the truncated
support), so a recording is used up exactly when Dynare's run is.

## Acceptance references with recordings

`/home/claude/accept_ref` was made without recording.  The tests whose Dynare run draws from those priors were run again with
`PYDYN_ACCEPT_RECORD_DIR=/home/claude/accept_ref_replay` (and `PYDYN_ACCEPT_TEX_DIR=/home/claude/accept_ref_replay/_tex`) and
(The two `estimation/univariate/bayesian*` files draw through `olsgibbs` and are recorded in the same way.)  The references
live in the **override folder** `/home/claude/accept_ref_replay` (same layout as `accept_ref`: `<test>.json/.mat/.log`,
`<test>.replay.txt`, `_tex/<test>/...`).  `tools/accept_ref_overrides.json` lists the test ids; for those `accept_compare.py`
reads the reference (and the .tex files) from the override folder and `accept_pydyn.py` replays `<test>.replay.txt` (set
`PYDYN_ACCEPT_REPLAY_DIR` to use another folder for all tests, `PYDYN_ACCEPT_REF_REPLAY` to move the override folder).  The
override only applies to a test whose reference exists there.  `accept_known.json` entries of the type "unseeded random numbers"
for these files were removed.  A test that runs in several manifest entries (estimation/fs2000 is in three) is run once per
entry and the last recording is kept: the runs of one test draw the same numbers only if the recording is the one of the run
whose `.mat` is kept, which is the case because every run rewrites both.

How a chain that replays the draws compares: the accepted points are the same, but the log posterior differs in the last digits
(different BLAS summation), so the posterior mean differs by 1e-10 relative and what is computed at it (decision rules, smoothers)
by up to 1e-7.  `Walker.posterior_mean_error` in `accept_compare.py` measures that difference on `oo_.posterior_mean.parameters`
(only when it is between 1e-11 and 1e-6) and lets the fields computed at the posterior mean differ by 50 times it.

## What is compared

`tests/test_prior_rf5.py` runs `reference/prior/prior_t.mod` (beta, gamma, inverse gamma, normal priors, auxiliary variables) and
`prior_t2.mod` (beta, normal, uniform, Weibull, inverse gamma 2 priors) with the recordings `reference/prior/replay_*.txt` and
compares with what Dynare 7.2 under Octave 8.4 wrote in the same run (`reference/prior/octave_*.npz`, made by
`tools/prior_reference_pack.py`): `prior/definition.mat`, the draws in `prior/draws/prior_draws1.mat` and the decision rules in
them, `<fname>_endogenous_variables_prior_draws.mat` (first and second order moments and impulse responses of the draws) and
`oo_.PriorTheoreticalMoments`: equal to rounding error (parameters 1e-15, moments 1e-13 relative).

## Limits

* A recording is tied to the order of the calls.  A change in how many draws pydyn makes (for instance a different number of
  redraws outside the truncated support) shows as a `ReplayError`, not as a silently different sample.
* Replay is a tool of the reference comparison.  A user's `pydyn.dynare()` run draws gamma, beta, inverse gamma and Weibull priors
  from numpy's generator, because Octave's `randg` is not seeded by Dynare and no number can be reproduced; set
  `PYDYN_REPLAY_FILE` to follow a recording made with `tools/replay_octave`.

## A reference with the k-order jobs in a fixed order

`particle/dsge_base_Liu_West` is in the override list for another reason: stock Dynare does not repeat itself on it (`docs/ONLINE.md`).
Its reference was made with

    tools/fixed_order_korder_mex.sh /home/claude/dl/src72 /home/claude/accept_ref_replay/_mex
    PYDYN_ACCEPT_MEX_DIR=/home/claude/accept_ref_replay/_mex python tools/accept_octave.py --out /home/claude/accept_ref_replay --only particle/dsge_base_Liu_West
