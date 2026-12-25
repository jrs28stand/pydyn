# Balanced growth path (`bgp.write`)

A port of Dynare 7.2's `matlab/+bgp/write.m`: `pydyn/bgp.py`.  The trend variables of the preprocessor (`trend_var`,
`log_trend_var`, `var(deflator=)`) are a separate thing and were supported before.

## Use

`bgp.write(M_);` in the MATLAB lines of a `.mod` file writes `+<fname>/bgpfun.m`, the problem in the levels `y` and growth
factors `g` of the endogenous variables (the model in two consecutive periods, shocks at zero, multiplicative trends):

```
verbatim;
bgp.write(M_);
options = optimset('Jacobian', 'on', 'TolFun', 1e-8, 'TolX', 1e-8);
[z, fval, exitflag] = fsolve(@nk.bgpfun, [ones(M_.endo_nbr,1); ones(M_.endo_nbr,1)], options);
end;
```

From Python: `F, JAC = pydyn.bgp.bgpfun(res, z)` (`res` from `pydyn.dynare()`, or a `pydyn.Model`), with any solver.

Levels of variables that grow are not identified, only their ratios (as in Dynare), so the Jacobian is singular at a
solution and the solver's path depends on rounding.

## Closeness to Dynare

In Octave mode the generated function is interpreted line by line and `fsolve` is Octave's: F, JAC, the solution, `exitflag`
and the number of iterations are bit-identical on Dynare's test models and on a purely backward and a purely forward one
(`tests/test_bgp.py`).  In the default mode the linear algebra is LAPACK's: on these singular problems `fsolve` can stop at
other levels (and, for `fs2000.mod` from a poor start, fail where Octave succeeds).

## Differences

- The date in the header of the file is written as `25-Dec-2026 12:00:00`.
- A `+<fname>/bgpfun.m` that pydyn did not write is not overwritten (a warning); the run uses its own copy.
- A trial point of `fsolve` where the residuals are complex (a negative level under a power) is rejected as Octave rejects
  it.  If the solver has to go on from such a point, pydyn stops: its interpreter has no complex numbers.
- `bgp.write` for another model's `M_` is refused.

## Dynare 7.2 behaviour awaiting a ruling

- `bgp_params_12_decimals`: `write.m` prints the parameters into `bgpfun.m` with `%16.12f`, so a parameter loses its digits
  after the twelfth decimal and one below 5e-13 becomes 0.  Case `tests/data/bgp/bp`: with `theta = 1e-13` the residual of
  `y = theta*x/1e-13` at `y = 1.02, x = 1.02` is 1.02 instead of 0.  pydyn does as Dynare in both modes; taking the key out of
  `pydyn.bgp.AS_DYNARE` writes `%.17g` in the default mode (tested).  Proposal: correct it.
  `pydyn.bgp.bgpfun` (the Python function) uses the parameters in full.
