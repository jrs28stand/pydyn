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
  `lambda .* rande(sz) .^ (1 ./ k)`).  Normally these return numbers of a numpy generator (`replay.seed(s)` reseeds it).
* **The switch.**  Replay is never on by default.  Turn it on explicitly: `with replay.using("recording.txt"):` (tests),
  `replay.activate(path)` / `replay.deactivate()`, or the environment variable `PYDYN_REPLAY_FILE` (read when a generator is first
  called; the acceptance runner sets it per test from `PYDYN_ACCEPT_REPLAY_DIR`).  While a recording is active the calls return
  the recorded values in order.  A call whose function, argument values or argument shapes differ from the recording, or that comes
  after the last recorded call, raises `replay.ReplayError` saying which call (number, function, argument) differs;
  `Recording.finished()` tells whether every recorded call was used.

The replay stream is generic: another unseeded Octave generator is one more shadowing `.m` file (copy `randg.m`, change the name)
and one more function in `pydyn/replay.py` that asks the recording for its next call.  It is not wired into the slice sampler or
the particle filters (their draws use pydyn's own generators; see the README for what is and is not reproducible there).

## What is compared

`tests/test_prior_rf5.py` runs `reference/prior/prior_t.mod` (beta, gamma, inverse gamma, normal priors, auxiliary variables) and
`prior_t2.mod` (beta, normal, uniform, Weibull, inverse gamma 2 priors) with the recordings `reference/prior/replay_*.txt` and
compares with what Dynare 7.2 under Octave 8.4 wrote in the same run (`reference/prior/octave_*.npz`, made by
`tools/prior_reference_pack.py`): `prior/definition.mat`, the draws in `prior/draws/prior_draws1.mat` and the decision rules in
them, `<fname>_endogenous_variables_prior_draws.mat` (first and second order moments and impulse responses of the draws) and
`oo_.PriorTheoreticalMoments`: equal to rounding error (parameters 1e-15, moments 1e-13 relative).

## Limits

* The existing acceptance reference (`/home/claude/accept_ref`) was generated without recording: for the Dynare test files that
  draw from the priors (`moments/fs2000_post_moments`, `gsa/ls2003prior`, `estimation/fs2000_init_from_previous`) the fields that
  depend on the draws stay uncomparable until the reference is regenerated with `PYDYN_ACCEPT_RECORD_DIR`.
* A recording is tied to the order of the calls.  A change in how many draws pydyn makes (for instance a different number of
  redraws outside the truncated support) shows as a `ReplayError`, not as a silently different sample.
