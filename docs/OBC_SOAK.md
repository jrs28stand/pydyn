# OBC soak test (pydyn, branch `obc-soak`, from `wip/obc` 0abe8e7)

Brute-force soak test of the occasionally-binding-constraint estimation and simulation code, to find bugs that appear only over many
parameter vectors or long runs. Library code is not changed; anomalies are catalogued with reproducers (`soak/repro/`).

## Fixes made after the soak (branch obc-soak, commits after 0454d5f)
1. `pydyn/occbin.py`: `Occbin.rule_memo_bytes` (default 384 MiB per Occbin object; since 30 December 2026 128 MiB, in Octave mode 384 MiB, for the stores of the Python code and of the compiled solver together, and a full store is emptied and fills again) bounds the rule memo; beyond it rules are computed as before without being stored (bit for bit the same). Tests: `tests/test_occbin_memo_cap.py`; `tests/test_occbin_bitwise.py` and `bench/occbin_equality.py` unchanged and passing.
2. `pydyn/obc_filter.py`, `occbin_filter.py`, `occbin_estimation.py`: failure causes of news trial points (`solver.causes`, `failure_info()`), `est.last_failure`, extra text in `est.last_info` (code stays 304/313), opt-in `est.obc_horizon_max`. Tests: `tests/test_obc_horizon_cause.py`.
3. docs/OBC_ESTIMATION.md 2d: size of knife-edge differences. 4. `driver_or_unexpected:TypeError ... 'part'` was a driver bug (`record_warnings` passed `part` twice), fixed.

## Approx-class study (second task; branch obc-soak)
Harness `soak/approx/` (study.py E|F, analyze.py, nkm60.py, classify.py, gen.py, models.py, chunk.sh `E:550 F:500`), results in `soak/approx/results/{E,F}.jsonl`, nkm60.json,
state in `soak/approx/state/`; write-up in docs/OBC_ESTIMATION.md ("Approx-class constraints"). Resume: `soak/approx/chunk.sh E:550` (E stopped at task 2316, F at 1014) then `python3 soak/approx/analyze.py`.
Library: `obc_formulation` (auto|lcp|regime|hybrid), `pydyn.obc.HybridOBC`; tests/test_obc_formulation.py. Defaults unchanged.

## State / how to resume

Everything lives under `soak/` of branch `obc-soak` (pushed to `wip/obc-soak`): `soak/run.py` (driver), `soak/lib.py`, `soak/part_a.py` (parts A and B),
`soak/part_cd.py` (parts C and D), `soak/report.py` (regenerates this file from `soak/notes.md`, `soak/notes.json`, `soak/state/*.json`,
`soak/results/*.jsonl`), `soak/repro/` (reproducers).

Resume (one process at a time, 2 shared cores, always `nice`):
```
git clone /home/claude/pydyn /home/claude/work/pydyn-soak; cd /home/claude/work/pydyn-soak   # or: git fetch origin wip/obc-soak && git checkout obc-soak
cp /home/claude/pydyn/korder/libpydyn_korder.so korder/
soak/chunk.sh            # ~8 minutes: all four parts in rotation, resumes from soak/state/*.json, appends to soak/results/*.jsonl
python3 soak/report.py   # regenerate docs/OBC_SOAK.md; then git add -A soak docs; commit; git push origin obc-soak:wip/obc-soak
python3 soak/run.py A --replay 141     # re-run one task (any part) by index, nothing is written; anomalies are printed
```
**December 2026 re-run** (`SOAK_TAG=dec`, branch `obc-catchup`): `soak/chunk_dec.sh [parts] [budget]` (about 8 minutes, resumes from `soak/state_dec/*.json`, appends to `soak/results_dec/*.jsonl`); `python3 soak/compare_dec.py` prints the tables of the section "Re-run, December 2026". It ran 1.35 h and is finished (next indices: A 608, B 67, C 131, D 2027); more chunks only add tasks. Part D of the re-run is `soak/part_d2.py`.
Design: task i of a part is a pure function of (part, i) (`rng_for`), the state is only the next index (+ the MCMC chain, with generator state, in `state/B.json`),
so a stop loses at most one task.  Parts: A = log-posterior sweeps (`i%3`: nkm, nkms, bf; `(i//3)%4`: prior draw, perturbation of x0/stored vectors at scales 0.01-2,
25-point line sweep -0.1..1.1, near-bound), configurations occbin/news always, +minnorm (i%4==0), +shortest/longest (i%6==0, not bf), +horizons 20/60 (i%5==0), +MILP 1 s
(i%40==5); B = adaptive-Metropolis chains of 6,000 news draws in segments of 150 (every 10th filter-reaching proposal replayed under occbin) and, for every sixth task, a
csminwel mode search from a random start (90 s limit); C = occbin vs news simulation in 1000-period segments up to 30,000 periods or 30 s on zlb, zlb2, nkm
(NKM_0_std_shocks), bf, borrcon (Dynare tests), occ_borrcon, sw, nkm_est, random parameter draws (scale 0/0.02/0.1/0.3) and shock scales 0.5-5 x a per-model base;
D = `HigherOrderNews` order 2 / 1, cubature all level 11 / 9 / 7 (with tolerance), regions 1 and 4 at level 9, on nk, nkm_est, nkm, zlb, zlb2, borrcon, sw_cp.
Every returned LCP solution is checked with `verify_lcp` (tolerance 1e-6) by wrapping `solve_active_set` and `solve_news`.
Per-evaluation timer 40 s (SIGALRM, `Alarm` is a BaseException). Expected exceptions: OBCError, OBCClassError, CubatureFailure, OccbinError (and subclasses),
BlanchardKahnError, SteadyStateError, LinAlgError; anything else is an anomaly with traceback.
Known limitations of the checks: wedge sign is checked only for LCP (one-equation) models; `lp_disagree` tolerance 0.15 (+1e-10 |lp|) for the approx-class NKM models and
1e-7 relative for bf; part C counts per 1000-period segment, so failure/anomaly counts of C are segments, not events.

## Coverage so far

| part | run time (h) | tasks | what |
|---|---|---|---|
| A | 1.11 | 2791 | evaluations of the log posterior (all configurations): bf 13347, nkm 14098, nkms 13626; tasks by kind: bf/bound 232, bf/line 232, bf/perturb 233, bf/prior 233, nkm/bound 232, nkm/line 233, nkm/perturb 233, nkm/prior 233, nkms/bound 232, nkms/line 232, nkms/perturb 233, nkms/prior 233 |
| B | 1.04 | 408 | 51000 MCMC draws (news) in 8 finished chains + the running one (chain 8, draw 3000, replays under occbin of this chain: 300); 67 mode searches (10 skipped: start not finite, 2 timeouts) |
| C | 0.96 | 533 | simulated periods per model (both methods each): bf 490000 (67 runs, 17572 binding), borrcon 734000 (66 runs, 138235 binding), borrcon_d 808000 (67 runs, 114745 binding), nkm 676000 (67 runs, 81963 binding), nkm_est 583000 (66 runs, 57417 binding), sw 329000 (66 runs, 1442 binding), zlb 703000 (67 runs, 249909 binding), zlb2 576000 (67 runs, 232139 binding) |
| D | 0.73 | 14794 | runs per model (ok/total): borrcon 1213/2113, nk 2049/2114, nkm 1104/2113, nkm_est 1083/2114, sw_cp 707/2113, zlb 1998/2113, zlb2 1975/2114 |

LCP solutions checked with `verify_lcp` (tolerance 1e-6) at the `solve_active_set` / `solve_news` boundary, all parts: {'verify|solve_active_set': 567484, 'verify|solve_news': 55}.

Determinism checks (same call repeated): A same-process 598 (+134 in a fresh estimation object), C 83, D 2746.

## Anomaly catalogue

| kind | part | count | severity | first reproducer(s) | judgement |
|---|---|---|---|---|---|
| `nonbitwise_ulp:higher_order` | D | 674 | cosmetic | soak/results/anomalies.jsonl (task 0, task 36, task 48) | two constructions of HigherOrderNews on identical inputs in one process give results differing at 1e-16..1e-18, not bitwise (rounding order, probably BLAS alignment / threading-free kernels); all differences < 1e-9. No nondeterminism of the order-1 or the filter calls (see determinism counts) |
| `path_disagree:nkm` | C | 138 | cosmetic (known cause) | soak/results/anomalies.jsonl (task 66, task 66, task 82) | the 'approx' constraint class: paths differ by 1e-5 relative in a long run once a knife-edge period flips (shock scale >= 2 x sd, 1000-period segments); regimes differ in that period |
| `path_disagree:nkm_est` | C | 110 | cosmetic (known cause) | soak/results/anomalies.jsonl (task 127, task 127, task 127) | same as nkm (occest_nkm.mod) |
| `variant_fails_where_news_ok:news-longest` | A | 76 | cosmetic | soak/results/anomalies.jsonl (task 12, task 24, task 96) | obc_selection='longest' (and 'shortest') can fail the filter (304) where the default selection succeeds: a different (longer) spell makes the root search fail; not a bug as such |
| `lp_disagree_large:nkm:regime_count_differs` | A | 53 | wrong-result (known cause) | soak/repro/lp_disagree_nkm.py (task 6, task 6, task 162) | knife edge of the approx class: one regime decision shifts by one period. Full counts from the sweeps: 195 of 8,279 finite NKM pairs differ by > 1e-8, 60 by > 0.12, 9 by > 0.4, max 1.54 (docs/OBC_ESTIMATION.md, 2d). The first logged lines (20 per kind) understated the size. |
| `slow_failure` | C | 45 | perf | soak/repro/occbin_rule_trie_memory.py (task 14, task 43, task 43) | evaluations/simulations that fail after > 5 s (A) or > 10 s (C): OccBin inversion-filter failures with huge regime-guess tries (see memory_jump), the opt-in MILP configuration, and RegimeOBC's 30 s integer-programme limit (sw model: 30 s for one failing period) |
| `finite_vs_inf:news_finite_occbin_code304` | A | 18 | wrong-result (occbin refuses a point news evaluates) | soak/results/anomalies.jsonl (task 30, task 193, task 285) | OccBin's failure codes (304 via 310/311/313) at points where the news filter finds a solution; the counterpart of the previous kind; expected at cycling/periodic guess-and-verify failures |
| `finite_vs_inf:occbin_finite_news_code304` | A | 15 | wrong-result (news refuses a point OccBin evaluates) | soak/repro/finite_vs_inf_news_304.py (task 75, task 155, task 500) | news fails (304) where OccBin has a value: the news solver's trial points are undecided / horizon_too_short at horizon 40. Now reported with a cause (est.last_failure) and recoverable with the opt-in est.obc_horizon_max: 9 of the 15 logged vectors are recovered at obc_horizon_max=160 (equal to OccBin up to 5e-12, knife-edge 0.02/0.2, or 4.6 at lp -1.4e11), 4 still fail with horizon_too_short at 160 (bf 155, 2483, 2531, nkms 1630) and 2 are root-search failures unrelated to the horizon (nkms 874, 1642) |
| `memory_jump` | A | 15 | resource (real) | soak/repro/occbin_rule_trie_memory.py (task 141, task 273, task 309) | FIXED in obc-soak (Occbin.rule_memo_bytes, 384 MiB per Occbin object): the memo trie of Occbin.rules was unbounded (232,740 nodes, 1.3 GB at extreme vectors). After the fix the peak is ~550 MB and results are bit for bit unchanged. Remaining jumps of 100-440 MB are the bounded memo filling. (Events listed for B/C/D at 1.0-1.1 GB were artefacts of the first detector.) |
| `path_disagree:bf` | C | 15 | probably not a bug (multiplicity) | soak/repro/bf_path_disagree.py (task 43, task 83, task 83) | bf (two equations switch): OccBin binds for one period with rnot - rlb = -2e-6, news does not bind (rnot - rlb = +2e-5): each satisfies its own regime condition; the paths differ by 0.006 although the two sit at the boundary: a jump across the constraint, i.e. two solutions |
| `regime_history_differs_equal_path:nkm` | C | 10 | cosmetic | soak/results/anomalies.jsonl (task 82, task 82, task 130) | regime histories differ in the knife-edge period while paths agree to 1e-6 |
| `lp_absurd` | A | 9 | cosmetic | soak/results/anomalies.jsonl (task 70, task 70, task 70) | FALSE POSITIVE of an early threshold (|lp|>1e6): legitimate huge negative values from tiny shock standard deviations (-3e10 ... -2e12). Threshold changed to lp>1e5; huge negative values are counted separately |
| `memory_jump` | D | 9 | resource (real) | soak/repro/occbin_rule_trie_memory.py (task 1782, task 2697, task 3313) | FIXED in obc-soak (Occbin.rule_memo_bytes, 384 MiB per Occbin object): the memo trie of Occbin.rules was unbounded (232,740 nodes, 1.3 GB at extreme vectors). After the fix the peak is ~550 MB and results are bit for bit unchanged. Remaining jumps of 100-440 MB are the bounded memo filling. (Events listed for B/C/D at 1.0-1.1 GB were artefacts of the first detector.) |
| `slow_failure` | A | 9 | perf | soak/repro/occbin_rule_trie_memory.py (task 65, task 75, task 105) | evaluations/simulations that fail after > 5 s (A) or > 10 s (C): OccBin inversion-filter failures with huge regime-guess tries (see memory_jump), the opt-in MILP configuration, and RegimeOBC's 30 s integer-programme limit (sw model: 30 s for one failing period) |
| `lp_disagree_large:nkms:regime_count_differs` | A | 6 | wrong-result (known cause) | soak/repro/lp_disagree_nkm.py (task 79, task 556, task 1156) | same knife edge as for nkm (3-parameter model); also seen at news MCMC draws (replay under occbin, part B) and at a news posterior mode (0.23 with equal binding-period count but a shifted sequence) |
| `milp_timeout_hit` | A | 6 | perf | soak/results/anomalies.jsonl (task 65, task 75, task 105) | only in the opt-in configuration est.obc_milp_time_limit=1.0 (default 0): up to 96 integer programmes per evaluation, each running to its 1 s limit -> one evaluation 45 s (bf) or > 40 s (nkm); 'rescued' stays 0. Documented cost of the option |
| `one_method_fails:occbin_fails:expected:OccbinPeriodicError:310:sw` | C | 4 | cosmetic | soak/results/anomalies.jsonl (task 30, task 86, task 430) | OccBin guess-and-verify cycles (error 310) or news reports horizon_too_short/no_solution on one side only; counted per 1000-period segment (counts are segments, not events) |
| `regime_history_differs_equal_path:nkm_est` | C | 4 | cosmetic | soak/results/anomalies.jsonl (task 127, task 215, task 247) | regime histories differ in the knife-edge period while paths agree to 1e-6 |
| `one_method_fails:occbin_fails:expected:OccbinPeriodicError:310:nkm` | C | 3 | cosmetic | soak/results/anomalies.jsonl (task 82, task 354, task 370) | OccBin guess-and-verify cycles (error 310) or news reports horizon_too_short/no_solution on one side only; counted per 1000-period segment (counts are segments, not events) |
| `path_disagree:sw` | C | 3 | probably not a bug (multiplicity) | soak/results/anomalies.jsonl (task 118, task 350, task 478) | SW model has several equilibria (tests document it); paths 0.08 apart (0.5%) with different regimes. Not minimised |
| `warning:RuntimeWarning: invalid value encountered in sqrt` | B | 3 | cosmetic | soak/results/anomalies.jsonl (task 167, task 185) | Estimation.laplace takes sqrt of the diagonal of an inverse Hessian that is not positive definite at the mode csminwel reached (estimation.py:1754, outside the OBC code; the result is NaN, handled) |
| `discontinuity_same_regimes:bf` | A | 2 | false positive | soak/repro/bf_line_jump.py (task 404, task 404) | a steep but smooth slope far from the mode (bf, -1283 -> -840 within 0.05 of the line parameter, 11 sub-steps all smooth, same regimes). Detector changed to compare with neighbouring steps |
| `lp_disagree_large:nkms:regime_count_differs` | B | 2 | wrong-result (known cause) | soak/repro/lp_disagree_nkm.py (task 103, task 130) | same knife edge as for nkm (3-parameter model); also seen at news MCMC draws (replay under occbin, part B) and at a news posterior mode (0.23 with equal binding-period count but a shifted sequence) |
| `timeout` | A | 2 | see judgement | soak/results/anomalies.jsonl (task 105, task 1445) | per-evaluation 40-60 s timer fired: the opt-in MILP configuration (A#105: 80 MILP time-outs)  |
| `driver_or_unexpected:TypeError:dict() got multiple values for keyword argument 'part'` | B | 1 | ? | soak/results/anomalies.jsonl (task 155) | not yet looked at |
| `lp_disagree_large:nkm:same_regime_count` | B | 1 | wrong-result (known cause) | soak/repro/lp_disagree_nkm.py (task 119) | knife edge of the approx class: one regime decision shifts by one period. Full counts from the sweeps: 195 of 8,279 finite NKM pairs differ by > 1e-8, 60 by > 0.12, 9 by > 0.4, max 1.54 (docs/OBC_ESTIMATION.md, 2d). The first logged lines (20 per kind) understated the size. |
| `lp_disagree_large:nkms:same_regime_count` | A | 1 | wrong-result (known cause) | soak/repro/lp_disagree_nkm.py (task 94) | same knife edge as for nkm (3-parameter model); also seen at news MCMC draws (replay under occbin, part B) and at a news posterior mode (0.23 with equal binding-period count but a shifted sequence) |
| `memory_jump` | B | 1 | resource (real) | soak/repro/occbin_rule_trie_memory.py (task 35) | FIXED in obc-soak (Occbin.rule_memo_bytes, 384 MiB per Occbin object): the memo trie of Occbin.rules was unbounded (232,740 nodes, 1.3 GB at extreme vectors). After the fix the peak is ~550 MB and results are bit for bit unchanged. Remaining jumps of 100-440 MB are the bounded memo filling. (Events listed for B/C/D at 1.0-1.1 GB were artefacts of the first detector.) |
| `memory_jump` | C | 1 | resource (real) | soak/repro/occbin_rule_trie_memory.py (task 63) | FIXED in obc-soak (Occbin.rule_memo_bytes, 384 MiB per Occbin object): the memo trie of Occbin.rules was unbounded (232,740 nodes, 1.3 GB at extreme vectors). After the fix the peak is ~550 MB and results are bit for bit unchanged. Remaining jumps of 100-440 MB are the bounded memo filling. (Events listed for B/C/D at 1.0-1.1 GB were artefacts of the first detector.) |
| `mode_search_unfinished_90s` | B | 1 | cosmetic | soak/repro/mode_search_slow.py (task 407) | csminwel with the news likelihood from random starts does not stop within 90 s: 2,700 evaluations at 33 ms each, still improving (lp 1679.9); not a hang (soak/repro/mode_search_slow.py). The known non-convergence of csminwel on the NKM posterior |
| `one_method_fails:occbin_fails:expected:OccbinPeriodicError:310:bf` | C | 1 | cosmetic | soak/results/anomalies.jsonl (task 403) | OccBin guess-and-verify cycles (error 310) or news reports horizon_too_short/no_solution on one side only; counted per 1000-period segment (counts are segments, not events) |
| `one_method_fails:occbin_fails:expected:OccbinPeriodicError:310:nkm_est` | C | 1 | cosmetic | soak/results/anomalies.jsonl (task 127) | OccBin guess-and-verify cycles (error 310) or news reports horizon_too_short/no_solution on one side only; counted per 1000-period segment (counts are segments, not events) |
| `perf_cliff` | A | 1 | ? | soak/results/anomalies.jsonl (task 1894) | not yet looked at |
| `regime_seq_differs_equal_lp` | A | 1 | cosmetic | soak/repro/regime_seq_differs_equal_lp.py (task 1342) | equal log posterior to 1e-15 relative (lp = -8.5e14 at an absurd vector); one period flips: knife edge |
| `timeout` | B | 1 | see judgement | soak/results/anomalies.jsonl (task 203) | per-evaluation 40-60 s timer fired: the opt-in MILP configuration (A#105: 80 MILP time-outs)  |

## Failure rates, part A (inversion filter, log posterior evaluations)

Distance bin = rms of the relative deviation from the model's initial values: a <0.02, b <0.1, c <0.3, d <1, e >=1; `line` = the 25 points of the straight-line sweeps (-0.1..1.1).

| model | config | n | finite | failed (by code) | by distance bin: finite share |
|---|---|---|---|---|---|
| bf | news | 6498 | 0.837 | c304 714, c41 56, c42 288 | a:1.00 (46) b:0.89 (47) c:0.81 (223) d:0.57 (209) e:0.45 (173) line:0.86 (5800) |
| bf | news-milp | 27 | 0.407 | c0 1, c304 1, c41 3, c42 11 | a:1.00 (3) b:1.00 (1) c:0.75 (4) d:0.33 (9) e:0.10 (10) |
| bf | news20 | 139 | 0.676 | c304 14, c41 9, c42 22 | a:1.00 (5) b:1.00 (8) c:0.80 (45) d:0.60 (48) e:0.48 (33) |
| bf | news60 | 139 | 0.676 | c304 14, c41 9, c42 22 | a:1.00 (5) b:1.00 (8) c:0.80 (45) d:0.60 (48) e:0.48 (33) |
| bf | occbin | 6498 | 0.838 | c304 709, c41 56, c42 288 | a:1.00 (46) b:0.89 (47) c:0.81 (223) d:0.60 (209) e:0.45 (173) line:0.86 (5800) |
| bf | occbin60 | 46 | 0.826 | c304 8 | b:1.00 (2) c:0.79 (34) d:0.90 (10) |
| nkm | minnorm | 233 | 0.953 | c304 6, c41 5 | c:0.97 (105) d:0.95 (112) e:0.88 (16) |
| nkm | news | 6523 | 0.849 | c3 4, c304 152, c4 36, c41 62, c42 727, c5 6 | a:1.00 (4) b:0.75 (4) c:0.88 (232) d:0.61 (266) e:0.33 (192) line:0.88 (5825) |
| nkm | news-longest | 233 | 0.627 | c304 82, c41 5 | c:0.63 (105) d:0.65 (112) e:0.44 (16) |
| nkm | news-milp | 26 | 0.577 | c0 1, c304 1, c4 3, c41 4, c42 1, c5 1 | c:0.75 (4) d:0.36 (11) e:0.73 (11) |
| nkm | news-shortest | 233 | 0.953 | c304 6, c41 5 | c:0.97 (105) d:0.95 (112) e:0.88 (16) |
| nkm | news20 | 140 | 0.614 | c304 7, c4 4, c41 11, c42 30, c5 2 | b:0.00 (1) c:0.87 (47) d:0.53 (57) e:0.43 (35) |
| nkm | news60 | 140 | 0.614 | c304 7, c4 4, c41 11, c42 30, c5 2 | b:0.00 (1) c:0.87 (47) d:0.53 (57) e:0.43 (35) |
| nkm | occbin | 6523 | 0.848 | c3 4, c304 157, c4 36, c41 62, c42 727, c5 6 | a:1.00 (4) b:0.75 (4) c:0.88 (232) d:0.61 (266) e:0.32 (192) line:0.88 (5825) |
| nkm | occbin60 | 47 | 0.957 | c304 1, c41 1 | c:0.95 (21) d:0.96 (24) e:1.00 (2) |
| nkms | minnorm | 233 | 0.747 | c4 38, c42 21 | a:1.00 (12) b:1.00 (15) c:0.85 (13) d:0.55 (20) e:0.72 (173) |
| nkms | news | 6498 | 0.948 | c304 31, c306 1, c4 192, c41 57, c42 46, c5 8 | a:1.00 (12) b:1.00 (42) c:0.96 (156) d:0.63 (144) e:0.56 (344) line:0.98 (5800) |
| nkms | news-milp | 24 | 1.000 |  | b:1.00 (3) c:1.00 (14) d:1.00 (6) e:1.00 (1) |
| nkms | news20 | 140 | 0.679 | c304 6, c306 1, c4 17, c41 10, c42 11 | a:1.00 (2) b:1.00 (12) c:0.88 (34) d:0.54 (26) e:0.56 (66) |
| nkms | news60 | 140 | 0.679 | c304 6, c306 1, c4 17, c41 10, c42 11 | a:1.00 (2) b:1.00 (12) c:0.88 (34) d:0.54 (26) e:0.56 (66) |
| nkms | occbin | 6498 | 0.948 | c304 34, c306 1, c4 192, c41 57, c42 46, c5 8 | a:1.00 (12) b:1.00 (42) c:0.95 (156) d:0.62 (144) e:0.56 (344) line:0.98 (5800) |
| nkms | occbin60 | 93 | 0.527 | c304 5, c306 1, c4 17, c41 10, c42 11 | a:1.00 (2) b:1.00 (4) c:0.20 (5) d:0.29 (17) e:0.57 (65) |

occbin vs news, both finite: |difference in log posterior|

| model | pairs | <=1e-9 (rel) | 1e-9..0.15 | >0.15 | max |
|---|---|---|---|---|---|
| bf | 5438 | 5418 | 16 | 4 | 4 |
| nkm | 5526 | 5334 | 135 | 57 | 1.69e+06 |
| nkms | 6157 | 6056 | 92 | 9 | 2.31 |

## Timing distributions

Part A, seconds per finite log-posterior evaluation:

| model | config | n | median | p99 | max |
|---|---|---|---|---|---|
| bf | news | 5440 | 0.0304 | 0.1942 | 0.4941 |
| bf | news-milp | 11 | 0.0288 | 0.0711 | 0.0714 |
| bf | news20 | 94 | 0.0309 | 0.08347 | 0.2584 |
| bf | news60 | 94 | 0.03205 | 0.09285 | 0.4018 |
| bf | occbin | 5445 | 0.0858 | 0.1928 | 0.3352 |
| bf | occbin60 | 38 | 0.08475 | 0.1739 | 0.1752 |
| nkm | minnorm | 222 | 0.0367 | 0.09551 | 0.1083 |
| nkm | news | 5536 | 0.0359 | 0.08801 | 0.2644 |
| nkm | news-longest | 146 | 0.2803 | 0.5125 | 0.7029 |
| nkm | news-milp | 15 | 0.0528 | 13.27 | 13.3 |
| nkm | news-shortest | 222 | 0.2942 | 0.5372 | 0.7295 |
| nkm | news20 | 86 | 0.03715 | 0.166 | 0.2012 |
| nkm | news60 | 86 | 0.03755 | 0.141 | 0.2962 |
| nkm | occbin | 5531 | 0.1371 | 0.2914 | 1.108 |
| nkm | occbin60 | 45 | 0.1388 | 0.2375 | 0.2375 |
| nkms | minnorm | 174 | 0.03335 | 0.08783 | 0.1346 |
| nkms | news | 6163 | 0.0335 | 0.08124 | 0.6264 |
| nkms | news-milp | 24 | 0.0348 | 0.07438 | 0.0762 |
| nkms | news20 | 95 | 0.0342 | 0.07642 | 0.0767 |
| nkms | news60 | 95 | 0.0354 | 0.07927 | 0.0803 |
| nkms | occbin | 6160 | 0.1234 | 0.2691 | 2.547 |
| nkms | occbin60 | 49 | 0.1255 | 1.152 | 1.978 |

Part C, seconds per simulated period (per 1000-period segment, averaged over a task):

| model | method | tasks | median | p99 | max |
|---|---|---|---|---|---|
| bf | news | 24 | 3.4e-05 | 5.77e-05 | 6e-05 |
| bf | occbin | 24 | 0.0002458 | 0.0003026 | 0.0003033 |
| borrcon | news | 53 | 3e-05 | 7.827e-05 | 8e-05 |
| borrcon | occbin | 53 | 0.00032 | 0.0005424 | 0.0005667 |
| borrcon_d | news | 47 | 2.667e-05 | 9.847e-05 | 0.0001 |
| borrcon_d | occbin | 47 | 0.00031 | 0.0007635 | 0.00088 |
| nkm | news | 39 | 2.333e-05 | 4.747e-05 | 5e-05 |
| nkm | occbin | 39 | 0.000289 | 0.0004709 | 0.0005 |
| nkm_est | news | 44 | 3e-05 | 6.19e-05 | 6.333e-05 |
| nkm_est | occbin | 44 | 0.0002822 | 0.0005171 | 0.00052 |
| sw | news | 17 | 4e-05 | 0.0001013 | 0.0001067 |
| sw | occbin | 17 | 0.00027 | 0.0004668 | 0.0004833 |
| zlb | news | 65 | 3.667e-05 | 6.36e-05 | 7e-05 |
| zlb | occbin | 65 | 0.000332 | 0.0005072 | 0.00052 |
| zlb2 | news | 66 | 5.183e-05 | 0.0001161 | 0.0001459 |
| zlb2 | occbin | 66 | 0.000472 | 0.0009297 | 0.0009848 |

Part D, seconds per period of `HigherOrderNews.simulate` (successful runs):

| model | config | runs | median | p99 | max |
|---|---|---|---|---|---|
| borrcon | cub_all11 | 52 | 0.006833 | 0.03898 | 0.04 |
| borrcon | cub_all7_tol3 | 154 | 0.07883 | 0.288 | 0.3025 |
| borrcon | cub_all9_tol05 | 80 | 0.003625 | 0.1641 | 0.1775 |
| borrcon | cub_r1_l9 | 198 | 0.0005 | 0.001 | 0.001 |
| borrcon | cub_r1_l9_tol1 | 194 | 0.0005 | 0.0008333 | 0.0008333 |
| borrcon | cub_r4_l9 | 151 | 0.005 | 0.007917 | 0.00925 |
| borrcon | order1 | 188 | 0 | 2.167e-05 | 0.00025 |
| borrcon | order2 | 196 | 0 | 0.0001667 | 0.00025 |
| nk | cub_all11 | 247 | 0.0165 | 0.03092 | 0.0325 |
| nk | cub_all7_tol3 | 256 | 0.0025 | 0.01661 | 0.1197 |
| nk | cub_all9_tol05 | 256 | 0.005583 | 0.03065 | 0.07 |
| nk | cub_r1_l9 | 259 | 0.0005 | 0.0008333 | 0.001 |
| nk | cub_r1_l9_tol1 | 259 | 0.0005 | 0.0009033 | 0.001 |
| nk | cub_r4_l9 | 254 | 0.0035 | 0.005912 | 0.00675 |
| nk | order1 | 260 | 0 | 0 | 0 |
| nk | order2 | 258 | 0 | 0 | 0.00025 |
| nkm | cub_all11 | 130 | 0.0035 | 0.01547 | 0.02583 |
| nkm | cub_all7_tol3 | 129 | 0.001 | 0.4302 | 0.7442 |
| nkm | cub_all9_tol05 | 138 | 0.0015 | 0.005 | 0.005833 |
| nkm | cub_r1_l9 | 150 | 0.0001667 | 0.0008333 | 0.0008333 |
| nkm | cub_r1_l9_tol1 | 153 | 0.0001667 | 0.0008333 | 0.0008333 |
| nkm | cub_r4_l9 | 138 | 0.002 | 0.004 | 0.004167 |
| nkm | order1 | 138 | 0 | 0 | 0 |
| nkm | order2 | 128 | 0 | 0.0001217 | 0.0001667 |
| nkm_est | cub_all11 | 137 | 0.0035 | 0.02188 | 0.0325 |
| nkm_est | cub_all7_tol3 | 148 | 0.0008333 | 0.002 | 0.0025 |
| nkm_est | cub_all9_tol05 | 133 | 0.001667 | 0.005567 | 0.005833 |
| nkm_est | cub_r1_l9 | 134 | 0.0001667 | 0.0007783 | 0.0008333 |
| nkm_est | cub_r1_l9_tol1 | 138 | 0.0001667 | 0.00071 | 0.0008333 |
| nkm_est | cub_r4_l9 | 130 | 0.002 | 0.003807 | 0.004167 |
| nkm_est | order1 | 128 | 0 | 0 | 0 |
| nkm_est | order2 | 135 | 0 | 0 | 0 |
| sw_cp | cub_all7_tol3 | 4 | 0.01825 | 0.04953 | 0.05 |
| sw_cp | cub_all9_tol05 | 4 | 0.004583 | 0.01632 | 0.01667 |
| sw_cp | cub_r1_l9 | 151 | 0.0005 | 0.0009167 | 0.001 |
| sw_cp | cub_r1_l9_tol1 | 166 | 0.0005 | 0.0008333 | 0.001 |
| sw_cp | cub_r4_l9 | 2 | 0.002333 | 0.00315 | 0.003167 |
| sw_cp | order1 | 190 | 0 | 0 | 0.001 |
| sw_cp | order2 | 190 | 0 | 0 | 0 |
| zlb | cub_all11 | 186 | 0.01917 | 0.03105 | 0.035 |
| zlb | cub_all7_tol3 | 259 | 0.0025 | 0.00521 | 0.074 |
| zlb | cub_all9_tol05 | 255 | 0.006667 | 0.03851 | 0.05417 |
| zlb | cub_r1_l9 | 260 | 0.0005 | 0.0008333 | 0.001 |
| zlb | cub_r1_l9_tol1 | 259 | 0.0005 | 0.0009033 | 0.001 |
| zlb | cub_r4_l9 | 259 | 0.0035 | 0.005833 | 0.0065 |
| zlb | order1 | 258 | 0 | 0 | 0.0001667 |
| zlb | order2 | 262 | 0 | 6.5e-05 | 0.0001667 |
| zlb2 | cub_all11 | 183 | 0.07375 | 0.1105 | 0.1333 |
| zlb2 | cub_all7_tol3 | 256 | 0.007 | 0.02381 | 0.0915 |
| zlb2 | cub_all9_tol05 | 250 | 0.0205 | 0.07933 | 0.1325 |
| zlb2 | cub_r1_l9 | 257 | 0.00075 | 0.001073 | 0.003333 |
| zlb2 | cub_r1_l9_tol1 | 253 | 0.00075 | 0.001207 | 0.0015 |
| zlb2 | cub_r4_l9 | 259 | 0.01 | 0.015 | 0.01667 |
| zlb2 | order1 | 256 | 0 | 0.0001667 | 0.0001667 |
| zlb2 | order2 | 261 | 0 | 0.0001667 | 0.00025 |

## Failures, parts C and D (expected error types)

Part C: per model, segments of 1000 periods that failed, by method and error (count of segments):


Part D: runs per model and configuration (ok / error types):

| model | config | outcomes |
|---|---|---|
| borrcon | cub_all11 | expected:CubatureFailure:horizon_too_short 132, expected:OBCClassError: 78, expected:SteadyStateError: 2, ok 52 |
| borrcon | cub_all7_tol3 | expected:CubatureFailure:horizon_too_short 27, expected:OBCClassError: 82, expected:SteadyStateError: 1, ok 154 |
| borrcon | cub_all9_tol05 | expected:CubatureFailure:horizon_too_short 122, expected:OBCClassError: 60, expected:SteadyStateError: 2, ok 80 |
| borrcon | cub_r1_l9 | expected:OBCClassError: 66, ok 198 |
| borrcon | cub_r1_l9_tol1 | expected:CubatureFailure:horizon_too_short 3, expected:OBCClassError: 66, expected:SteadyStateError: 1, ok 194 |
| borrcon | cub_r4_l9 | expected:CubatureFailure:horizon_too_short 41, expected:OBCClassError: 71, expected:SteadyStateError: 1, ok 151 |
| borrcon | order1 | expected:OBCClassError: 76, ok 188 |
| borrcon | order2 | expected:OBCClassError: 66, expected:SteadyStateError: 3, ok 196 |
| nk | cub_all11 | expected:BlanchardKahnError: 5, expected:CubatureFailure:horizon_too_short 13, ok 247 |
| nk | cub_all7_tol3 | expected:BlanchardKahnError: 6, expected:CubatureFailure:horizon_too_short 2, ok 256 |
| nk | cub_all9_tol05 | expected:BlanchardKahnError: 5, expected:CubatureFailure:horizon_too_short 3, ok 256 |
| nk | cub_r1_l9 | expected:BlanchardKahnError: 3, expected:CubatureFailure:horizon_too_short 2, ok 259 |
| nk | cub_r1_l9_tol1 | expected:BlanchardKahnError: 5, ok 259 |
| nk | cub_r4_l9 | expected:BlanchardKahnError: 5, expected:CubatureFailure:horizon_too_short 5, ok 254 |
| nk | order1 | expected:BlanchardKahnError: 4, ok 260 |
| nk | order2 | expected:BlanchardKahnError: 6, expected:OBCError:no_solution 1, ok 258 |
| nkm | cub_all11 | expected:BlanchardKahnError: 5, expected:CubatureFailure:horizon_too_short 1, expected:CubatureFailure:no_solution 3, expected:CubatureFailure:not_converged 1, expected:OBCClassError: 80, expected:SteadyStateError: 44, ok 130 |
| nkm | cub_all7_tol3 | expected:BlanchardKahnError: 3, expected:CubatureFailure:no_solution 1, expected:OBCClassError: 82, expected:SteadyStateError: 49, ok 129 |
| nkm | cub_all9_tol05 | expected:BlanchardKahnError: 3, expected:CubatureFailure:no_solution 5, expected:OBCClassError: 73, expected:SteadyStateError: 45, ok 138 |
| nkm | cub_r1_l9 | expected:BlanchardKahnError: 2, expected:OBCClassError: 74, expected:SteadyStateError: 38, ok 150 |
| nkm | cub_r1_l9_tol1 | expected:BlanchardKahnError: 2, expected:CubatureFailure:no_solution 2, expected:OBCClassError: 57, expected:SteadyStateError: 50, ok 153 |
| nkm | cub_r4_l9 | expected:BlanchardKahnError: 3, expected:CubatureFailure:horizon_too_short 1, expected:CubatureFailure:no_solution 2, expected:OBCClassError: 70, expected:SteadyStateError: 50, ok 138 |
| nkm | order1 | expected:BlanchardKahnError: 1, expected:OBCClassError: 73, expected:SteadyStateError: 52, ok 138 |
| nkm | order2 | expected:BlanchardKahnError: 5, expected:OBCClassError: 80, expected:OBCError:no_solution 1, expected:SteadyStateError: 51, ok 128 |
| nkm_est | cub_all11 | expected:BlanchardKahnError: 1, expected:CubatureFailure:no_solution 3, expected:OBCClassError: 71, expected:SteadyStateError: 53, ok 137 |
| nkm_est | cub_all7_tol3 | expected:BlanchardKahnError: 2, expected:CubatureFailure:no_solution 2, expected:OBCClassError: 66, expected:SteadyStateError: 46, ok 148 |
| nkm_est | cub_all9_tol05 | expected:BlanchardKahnError: 4, expected:CubatureFailure:no_solution 3, expected:OBCClassError: 77, expected:SteadyStateError: 47, ok 133 |
| nkm_est | cub_r1_l9 | expected:BlanchardKahnError: 2, expected:OBCClassError: 81, expected:SteadyStateError: 47, ok 134 |
| nkm_est | cub_r1_l9_tol1 | expected:BlanchardKahnError: 4, expected:OBCClassError: 73, expected:SteadyStateError: 49, ok 138 |
| nkm_est | cub_r4_l9 | expected:BlanchardKahnError: 2, expected:CubatureFailure:no_solution 1, expected:OBCClassError: 90, expected:SteadyStateError: 41, ok 130 |
| nkm_est | order1 | expected:BlanchardKahnError: 1, expected:OBCClassError: 86, expected:SteadyStateError: 49, ok 128 |
| nkm_est | order2 | expected:BlanchardKahnError: 3, expected:OBCClassError: 79, expected:SteadyStateError: 48, ok 135 |
| sw_cp | cub_all7_tol3 | expected:BlanchardKahnError: 10, expected:CubatureFailure:no_solution 212, expected:OBCClassError: 38, ok 4 |
| sw_cp | cub_all9_tol05 | expected:BlanchardKahnError: 19, expected:CubatureFailure:no_solution 433, expected:OBCClassError: 72, ok 4 |
| sw_cp | cub_r1_l9 | expected:BlanchardKahnError: 11, expected:CubatureFailure:no_solution 56, expected:OBCClassError: 46, ok 151 |
| sw_cp | cub_r1_l9_tol1 | expected:BlanchardKahnError: 8, expected:CubatureFailure:no_solution 48, expected:OBCClassError: 42, ok 166 |
| sw_cp | cub_r4_l9 | expected:BlanchardKahnError: 8, expected:CubatureFailure:no_solution 221, expected:OBCClassError: 33, ok 2 |
| sw_cp | order1 | expected:BlanchardKahnError: 4, expected:OBCClassError: 33, expected:OBCError:no_solution 37, ok 190 |
| sw_cp | order2 | expected:BlanchardKahnError: 4, expected:OBCClassError: 31, expected:OBCError:no_solution 40, ok 190 |
| zlb | cub_all11 | expected:BlanchardKahnError: 5, expected:CubatureFailure:horizon_too_short 73, ok 186 |
| zlb | cub_all7_tol3 | expected:BlanchardKahnError: 3, expected:CubatureFailure:horizon_too_short 2, ok 259 |
| zlb | cub_all9_tol05 | expected:BlanchardKahnError: 2, expected:CubatureFailure:horizon_too_short 7, ok 255 |
| zlb | cub_r1_l9 | expected:BlanchardKahnError: 4, ok 260 |
| zlb | cub_r1_l9_tol1 | expected:BlanchardKahnError: 5, ok 259 |
| zlb | cub_r4_l9 | expected:BlanchardKahnError: 4, expected:CubatureFailure:horizon_too_short 1, ok 259 |
| zlb | order1 | expected:BlanchardKahnError: 5, expected:OBCError:no_solution 1, ok 258 |
| zlb | order2 | expected:BlanchardKahnError: 3, ok 262 |
| zlb2 | cub_all11 | expected:BlanchardKahnError: 1, expected:CubatureFailure:horizon_too_short 81, ok 183 |
| zlb2 | cub_all7_tol3 | expected:BlanchardKahnError: 7, expected:CubatureFailure:horizon_too_short 1, ok 256 |
| zlb2 | cub_all9_tol05 | expected:BlanchardKahnError: 6, expected:CubatureFailure:horizon_too_short 8, ok 250 |
| zlb2 | cub_r1_l9 | expected:BlanchardKahnError: 6, expected:CubatureFailure:horizon_too_short 1, ok 257 |
| zlb2 | cub_r1_l9_tol1 | expected:BlanchardKahnError: 11, ok 253 |
| zlb2 | cub_r4_l9 | expected:BlanchardKahnError: 1, expected:CubatureFailure:horizon_too_short 4, ok 259 |
| zlb2 | order1 | expected:BlanchardKahnError: 5, expected:OBCError:no_solution 3, ok 256 |
| zlb2 | order2 | expected:BlanchardKahnError: 4, ok 261 |

## Warnings (distinct messages, numbers normalised, counts over all parts)

- 412 x `UserWarning: M is not an S-matrix: some paths can have no solution; cubature points may fail (see Highe`
- 310 x `UserWarning: cubature_failure_tolerance=#: # of # relevant perturbed points (#%) were dropped in # of #`
- 3 x `RuntimeWarning: invalid value encountered in sqrt`

## Memory (resident MB at the end of each task; one process per ~8 minute chunk, so growth is only meaningful within a chunk)

- A: median 187, max 1446
- B: median 216, max 1409
- C: median 226, max 1412
- D: median 395, max 1415


## Re-run, December 2026

Branch `obc-catchup` (from `wip/obc` 6c285af plus the native-options work). The soak of November ran before (i) `obc_formulation='auto'` sent approximate-class models to the regime
formulation in simulation and estimation, and (ii) higher order and cubature existed for every constraint class with the split failure rule. The driver is the same (`soak/run.py`,
`soak/part_a.py`, `soak/part_cd.py`), selected by `SOAK_TAG=dec` (results in `soak/results_dec/`, state in `soak/state_dec/`, chunks by `soak/chunk_dec.sh`, new part D in
`soak/part_d2.py`, tables by `python3 soak/compare_dec.py`). Tasks are pure functions of (part, index), so task i of parts A and C is the same vector or simulation as in the first soak and the
two runs are compared index by index. Total run time 1.35 h (A 0.34, B 0.37, C 0.33, D 0.31); library code unchanged.

### Coverage
| part | tasks | what |
|---|---|---|
| A | 608 | log-posterior evaluations, same indices 0-607 as the first soak: bf 1,402, nkm 1,427, nkms 1,427 occbin/news vector pairs (all configurations as before; news = regime formulation for nkm and nkms) |
| B | 67 | adaptive-Metropolis chain of news (regime) draws on NKM: 8,398 evaluated draws (2 chains, one finished; 239 replays of accepted proposals under occbin), 11 csminwel mode searches (4 hit the 90 s limit, 1 start not finite). Only NKM, as in the first soak's chains. |
| C | 131 | order-1 simulation occbin vs news (new default), 1,160,000 periods in all: zlb 225,000; zlb2 157,000; nkm 212,000; bf 128,000; borrcon_d 261,000; borrcon 198,000; sw 90,000; nkm_est 139,000 |
| D | 2,027 | `HigherOrderNews` order 2, no cubature and cubature at the defaults, 169 runs per model and configuration (12/20/30 periods, parameter scale 0/0.02/0.1, shock scale 0.5-4 x base): nk, NKM (`occest_nkm.mod`), zlb2, constructed approximate model (`zlbm_1e-2` of `soak/approx`), bf (`output=second`), Smets-Wouters (`obc_sw_zlb.mod`) |

### Part A: the knife-edge differences on NKM are gone, bf is unchanged
Both news and OccBin finite on the same vector, difference of the log posterior (first soak and re-run, same 608 tasks):

Re-run (default `auto`):

| model | vector pairs | both finite | differ >1e-8 | >0.12 | >0.4 | max | news fails, occbin finite | occbin fails, news finite |
|---|---|---|---|---|---|---|---|---|
| bf | 1402 | 1183 | 3 | 2 | 1 | 1 | 3 | 0 |
| nkm | 1427 | 1264 | 5 | 0 | 0 | 2.83e-08 | 1 | 0 |
| nkms | 1427 | 1353 | 4 | 1 | 1 | 0.407 | 0 | 0 |

First soak, same tasks:

| model | vector pairs | both finite | differ >1e-8 | >0.12 | >0.4 | max | news fails, occbin finite | occbin fails, news finite |
|---|---|---|---|---|---|---|---|---|
| bf | 1402 | 1183 | 3 | 2 | 1 | 1 | 3 | 0 |
| nkm | 1427 | 1263 | 37 | 14 | 1 | 0.461 | 1 | 4 |
| nkms | 1427 | 1353 | 17 | 4 | 1 | 0.404 | 0 | 1 |

NKM: 37 pairs differing by more than 1e-8 (14 above 0.12, max 0.46 in these tasks; 1.54 in the whole first soak) became 5, all below 2.9e-8 (rounding at vectors with |lp| of 1e5 to 1e6). The 4 vectors where OccBin failed and news had a value are gone (news now fails
where OccBin fails: tasks 30, 193, 285, 390, 417 had a finite news value and now give 304, as OccBin does). nkms: 17 became 4; the remaining ones are rounding at |lp| between 3e10 and 2e12 (the 0.407 of task 94 is 2e-13
relative). bf: identical to the first soak (3 differences, 3 news failures where OccBin has a value). The news value of single-vector tasks equals the first soak's to 1e-8 in 297 tasks and differs in 9; the status changes in 6 (the 304 cases above and 3 others). At the news posterior modes of nkm and nkms
the log posterior equals OccBin's to 1e-13 (the first soak had a 0.23 difference at an nkms mode). MCMC replays under occbin: 239, no disagreement.
Cost: a news evaluation on NKM takes about 0.06 s in the chain (0.033 s in the first soak): the regime formulation is slower (part C: news simulation time 482 s against 422 s on the same 131 tasks, +14%).

### Part C: order-1 simulation under the new default
Path differences occbin against news above 1e-6 relative (counted per 1000-period segment), same 131 tasks:
nkm 0 (first soak 5; maximum relative difference 1.8e-12, was 5.2e-5), nkm_est 0 (was 1; 8e-13), bf 2 (unchanged: multiplicity), sw 1 (unchanged), the exact-class models (zlb, zlb2, borrcon, borrcon_d) unchanged to 1e-14.
The failures of the two methods coincide on NKM: every segment in which news fails with `horizon_too_short` is a segment in which OccBin fails with error 311 (10 of 10 on nkm, 96 of 96 on nkm_est). One segment each of nkm and nkm_est now fails under both methods
(OccBin periodic 310; news `not_converged`) where the first soak's news solved the OccBin-cycling segment: the regime formulation reproduces OccBin's failures, as designed.

### Part D: higher order, per model (default formulation `auto`, defaults of the failure rule)
| model | config | class | runs | completed | timeouts | raised: scope/status (counts a/b/c at the raise) | runs with drops | dropped (b+c) share of relevant, pooled | worst run share | worst period share | median s/period |
|---|---|---|---|---|---|---|---|---|---|---|---|
| approx | cub_default | HigherOrderRegime | 169 | 169 | 0 | - | 138 | 0.0007 (1328/1799139) | 0.0045 | 0.0500 | 0.013 |
| approx | order2 | HigherOrderRegime | 169 | 169 | 0 | - | 0 | 0.0000 (0/0) | 0.0000 | 0.0000 | 0.000 |
| bf | cub_default | HigherOrderRegime | 169 | 106 | 0 | run/not_converged x52, period/not_converged x11 (a=0, b=0, c=6910; first periods [7, 8, 10, 11, 12, 13]) | 106 | 0.0039 (18374/4716328) | 0.0050 | 0.0194 | 0.064 |
| bf | order2 | HigherOrderRegime | 169 | 165 | 0 |  other: {'expected:OBCError:no_solution': 4} | 0 | 0.0000 (0/0) | 0.0000 | 0.0000 | 0.000 |
| nk | cub_default | HigherOrderNews | 169 | 169 | 0 | - | 0 | 0.0000 (0/9661021) | 0.0000 | 0.0000 | 0.028 |
| nk | order2 | HigherOrderNews | 169 | 169 | 0 | - | 0 | 0.0000 (0/0) | 0.0000 | 0.0000 | 0.000 |
| nkm_est | cub_default | HigherOrderRegime | 169 | 114 | 0 | period/horizon_too_short x32 (a=0, b=2495, c=54; first periods [1, 12]) other: {'expected:SteadyStateError:': 21, 'expected:BlanchardKahnError:': 2} | 78 | 0.0003 (528/1853901) | 0.0023 | 0.0526 | 0.020 |
| nkm_est | order2 | HigherOrderRegime | 169 | 128 | 0 |  other: {'expected:OBCError:horizon_too_short': 27, 'expected:SteadyStateError:': 14} | 0 | 0.0000 (0/0) | 0.0000 | 0.0000 | 0.000 |
| sw | cub_default | HigherOrderRegime | 168 | 0 | 0 | period/horizon_too_short x68, period/no_solution x79, period/not_converged x21 (a=79, b=203, c=4356; first periods [1]) | 0 | 0.0000 (0/0) | 0.0000 | 0.0000 | 0.009 |
| sw | order2 | HigherOrderRegime | 169 | 159 | 0 |  other: {'expected:OBCError:not_converged': 6, 'expected:OBCError:no_solution': 4} | 0 | 0.0000 (0/0) | 0.0000 | 0.0000 | 0.000 |
| zlb2 | cub_default | HigherOrderNews | 169 | 169 | 0 | - | 0 | 0.0000 (0/11171983) | 0.0000 | 0.0000 | 0.115 |
| zlb2 | order2 | HigherOrderNews | 169 | 169 | 0 | - | 0 | 0.0000 (0/0) | 0.0000 | 0.0000 | 0.000 |

Reading the table (a run "raised" when `CubatureFailure` or `OBCError` stopped it; the counts a/b/c are the classes of the failed points at the raise, summed over raises):
- nk, zlb2, approx: complete in every run, at both configurations. nk and zlb2 never drop a point; the approximate model drops 0.07% of its relevant points pooled (worst run 0.45%, worst period 5.0%), with a warning, as designed.
- bf: 63 of 169 cubature runs raise (52 at whole-run scope, 11 at period scope), all with undecided points (class c) and none proven; 106 complete, dropping 0.39% of the relevant points pooled (worst run 0.50%, at the 0.5% limit). So bf raises at the defaults, but not in every run: it is a run-level raise (the share
  of dropped points over the run exceeds 0.5%), with period-level raises in 11 runs. Order 2 without cubature raises `no_solution` in 4 of 169 runs.
- NKM (`occest_nkm`): without cubature 27 of 169 runs raise `horizon_too_short` (at order 2; a further 14 draws fail in the steady state: parameter perturbation); with cubature 32 raise `horizon_too_short` (class b points: 2,495 in the raised periods), the others drop 0.03% pooled.
  This is not "complete": NKM at parameter scale 0.1 and shocks up to 4 sd needs a longer horizon at 40 periods, as part C shows at order 1 (news fails exactly where OccBin fails).
- Smets-Wouters: order 2 completes in 159 of 169 runs (6 `not_converged`, 4 `no_solution`); with cubature every one of the 168 runs raises in period 1, 79 with proven no solution (class a), 68 with `horizon_too_short` and 21 undecided at the first failing
  period. The expectation "raises on proven failures" is confirmed for 47% of the runs; in the others the first period fails on class b or c points before a proven one is reached (the status names the dominant class of the period).

### Anomalies of the re-run
| kind | part | count | severity | reproducer | judgement |
|---|---|---|---|---|---|
| `slow_failure` (news, nkm_est, `not_converged`, 30 s) | C | 1 | perf, consequence of the new default | soak/repro/nkm_est_regime_30s_limit.py (task 127) | NEW kind: the regime formulation on an approximate-class model reaches RegimeOBC's 30 s integer-programme limit in a segment where OccBin cycles; the first soak met this only on sw. Not a bug; costs 30 s per failing period |
| `wedge_negative_or_nonfinite` | C | 14 | driver bug, fixed | soak/part_cd.py (`is_lcp`), task 106 | false positive: nkm is approximate class, its regime-formulation wedges are signed (min -4e-5, max 0.6); `is_lcp` now requires `approx == 0`. The 14 are all nkm/news; not repeated after the fix |
| `cubature_failure_payload_inconsistent:counts_exceed_points` | D | 20 | driver bug, fixed | soak/part_d2.py, task 22 (bf) | false positive: a whole-run (scope `run`) `CubatureFailure` counts points over all periods so far (n_relevant > n_points by design); the check now applies to period scope only and checks the counts and advice for run scope |
| `variant_fails_where_news_ok:news-longest` | A | 14 | cosmetic | as in the first soak | unchanged kind |
| `finite_vs_inf:occbin_finite_news_code304` | A | 4 | known | soak/repro/finite_vs_inf_news_304.py | unchanged (the opposite kind, news finite and OccBin failing, 18 in the first soak, is gone on NKM) |
| `slow_failure` | A 1, C 10 | 11 | perf | soak/results_dec/anomalies.jsonl | news failures on sw and bf (RegimeOBC 30 s limit, as in the first soak) and one OccBin failure on nkm |
| `path_disagree:bf` 3, `path_disagree:sw` 1, `one_method_fails ... sw` 2 | C | 6 | multiplicity, as before | soak/repro/bf_path_disagree.py | unchanged |
| `mode_search_unfinished_90s` | B | 4 | cosmetic | soak/repro/mode_search_slow.py | csminwel on NKM, as before |
| `memory_jump` | A 2, D 4 | 6 | cosmetic | | 100-300 MB: the bounded memo (A) and the cubature point arrays (D); peak RSS 450 MB |

No new library bug was found. Gone since the first soak: `lp_disagree_large:nkm` / `nkms` (54 and 9 logged events), `finite_vs_inf:news_finite_occbin_code304` (18), `path_disagree:nkm` / `nkm_est` (248 segments), the nkms mode discrepancy.
Deviations from what was expected: bf does not raise in every run (part D), NKM does not complete in every run (horizon), and SW raises on proven failures in under half of the runs. None of these is a defect of the rule; the
first two are consequences of the horizon (NKM) and of the whole-run limit at 0.5% (bf, whose pooled share of 0.39% is just under it).
Not covered: part B ran on NKM only and for about 22 minutes (8,398 draws against 51,000 in the first soak); part A covered 608 of 2,791 tasks of the first soak; part C 131 of 533; no bf or sw MCMC.

## Horizon-too-short at order 2 on NKM (December 2026)

**State / next step:** diagnosed; a model/parameter property, not a solver defect. Defaults unchanged. The error now reports the long-run gap (`HigherOrderNews.long_run_gaps` / `annotate_horizon`, test `tests/test_obc_long_run_note.py`), and docs/OBC_CUBATURE_FAILURES.md has a paragraph. The driver's parameter draw is fixed (no soak run since): `soak/lib.py::perturb_params` now perturbs the net rate of the gross-rate parameters `inomlb`, `gbar`, `pibar`, `sbar` (a net rate of zero, as `inomlb = 1` in `nkm_est`, stays zero); the reproducers that regenerate December tasks pass `net_rates=False`; JDyn: see the last paragraph. Correction: the sentence under "Reading the table" that NKM "needs a longer horizon" is wrong for 26 of the 27 runs; a longer horizon does not help them.

**1. Which runs.** Task `i` of part D draws model `MODELS[i % 6]`, configuration, parameter scale `pscale` in {0, 0, 0.02, 0.1} (std of the perturbation, see `perturb_params`: logit for parameters in (0,1), log-normal for every other positive parameter), a shock scale `sscale` in [0.5, 4] and 12/20/30 shock periods. "Scale 0.1" is therefore the parameter perturbation, not the shocks. Of 338 NKM tasks (`nkm_est`): pscale 0 (168 runs, both configurations) never fails. With pscale > 0, no cubature: 20 of 48 fail at pscale 0.02 and 7 of 19 usable draws at 0.1, 14 more fail in the steady state; with cubature 24 (0.02) and 8 (0.1), 3 + 18 in the steady state. The draws are not economically sensible: NKM's `inomlb`, `gbar`, `pibar`, `sbar` are gross quarterly rates equal to or near 1 (the steady-state policy rate is 1.0081), so a log-normal perturbation of 2% moves the bound by two to three times the entire steady-state net rate (`inomlb` ranges 0.75 to 1.32 over the draws, `gbar` 0.78 to 1.28, `pibar` 0.74 to 1.34). The shock scale plays no role in the failures that matter (see 3).

**2. Reproducers** (`soak/repro/`, all deterministic; `nkm_o2_common.draw(i)` regenerates a task exactly): `nkm_o2_survey.py` (parameters by outcome), `nkm_o2_gap.py` and `nkm_o2_gap_cub.py` (gaps against outcome), `nkm_o2_sweep.py 649 1957 805` (horizon, formulation, order, plain OccBin on one draw), `nkm_o2_cub_positive_gap.py`, `nkm_o2_steady.py`, `nkm_o2_inomlb_scan.py` (controlled scan at the base calibration). Tasks used: 805, 1957, 325, 145 (steady state binds), 649 (7 bp slack), 1999, 919 (cubature), 415, 1315 (cubature, comfortable slack).

**3. Does a longer horizon, the LCP, order 1 or plain OccBin help?** No, for the draws whose steady state binds. Task 805 (gap at the steady state -35 bp, order 2): `horizon_too_short` at horizons 40, 80, 160, 320 and with `check_ahead` 320; order 1 regime `horizon_too_short` at 40 and 160; plain OccBin `OccbinMaxitError` (311, no convergence in 30 iterations). Task 1957 (-5 bp): the same. `obc_formulation='lcp'` is refused on NKM (approximately complementary class), so the LCP cannot be tried at these parameters; on task 649 it gives `no_solution` at 40 and 160. Task 649 (+7 bp slack, shock scale 2.3, 30 periods) is different: `horizon_too_short` at 40 and 80, `not_converged` (30 s limit) at 160 and 320 and at order 1 (regime, 40 and 160), OccBin cycles (313): a bound within 7 bp of the steady state with large shocks, a knife edge at every order, not an order-2 effect (the risky-mean gap there is +4.4 bp).

**4. The risky-mean hypothesis.** Gap = (notional rate) - `inomlb`, from OccBin's own bind condition. Order-2 no-cubature runs (gap at the steady state / at the risky mean / at the end of the 80-period expected path, in basis points):
- failing, 27 runs: 26 have a negative gap already at the deterministic steady state (median -310 bp at pscale 0.02, -328 at 0.1; worst -1077), and the risky mean and the path end are negative as well in the same 26. The risky mean moves the notional rate by -2.6 to -3.2 bp on every draw, which is irrelevant against gaps of tens to hundreds of basis points. The bound binds at the *deterministic* steady state: the parameter draw puts the bound above the steady-state rate. The 27th is task 649 above;
- completing, 40 runs with pscale > 0: smallest gap 47 bp at the steady state and 44 bp at the risky mean; pscale 0 (88 runs): +80.4 bp at the steady state, +77.5 bp at the risky mean, +77.9 bp at the end of the path.
- cubature: 32 failures; 30 have a negative steady-state gap, and 2 (tasks 415 and 1315) have +91 and +108 bp. Those two fail on a few perturbed points (1 b + 6 c of 322; 34 b + 48 c of 4095) at shock scale 3.5 to 3.7; order 1 with cubature fails on the same draws (`not_converged`, `horizon_too_short`), and a longer horizon turns the b points into c points (`not_converged` at 320), so the label "horizon too short" is not actionable there (a point of this kind is mixed (b)/(c) and the status names (b) first).
The hypothesis is true but narrow: the order-2 constant is a real effect, and it shifts the threshold by about 3 bp. Controlled scan at the base calibration with only `inomlb` moved (`nkm_o2_inomlb_scan.py`; the same 20 shocks at scale 1 and 2.3): slack 80, 40, 20, 10, 5, 3 bp: order 1, order 2 (40) and order 2 (160) all complete; slack 1 and 0 bp (risky-mean gap -2 and -3 bp): order 1 completes, order 2 fails with `horizon_too_short` at 40 and 160; slack -5 and -20 bp: every variant fails. So order 2 fails exactly when the risky-mean gap is negative, and in the soak that window (0 to about 3 bp of slack) holds none of the 27 failures. DynareOBC: it also linearises around the deterministic steady state unless `FirstOrderAroundRSS` or `FirstOrderAroundMean` is given (`Core/ModelSolution/ModelSolution.m`, `dynareOBCCore.m`), and refuses the case where the two arguments of a `max` are equal at the steady state (`dynareOBC:JustBinding`); a steady state on the wrong side is not otherwise tested against the sign convention. I did not run DynareOBC. The behaviour should be the same in kind (a bound binding in the long run cannot be escaped), the exact order-2 window depending on DynareOBC's reference point; not established.

**5. The 14 steady-state failures** (and the 21 with cubature, 35 in all with pscale 0.1): `SteadyStateError: steady_state_model gives non-finite values for c, y, yf, w, wf, lam, x, k`. In every one `gbar` < 0.97, so the rental rate `rk = gbar/beta + delta - 1` is negative and the steady state `w = (...rk^alpha...)^(1/(1-alpha))` takes a fractional power of a negative number. The draws have no real steady state (growth of -3% to -22% per quarter in the log-normal perturbation of `gbar`); correct handling, no bug (`nkm_o2_steady.py`). Two further `BlanchardKahnError` draws (one per configuration) are of the same kind.

**6. Classification.** Correct in the failing runs with a negative gap: the no-wedge reference path fails the bind test at every period beyond the horizon (the unperturbed expected path ends at -37 bp in task 805, below the bound), which is what `check_ahead` rows infeasible means, and no horizon cures it. Spurious in no run of the 26. The only label that is not helpful is the mixed (b)/(c) cubature failure on healthy parameters (415, 1315), as above.

**Change.** `HigherOrderNews.long_run_gaps` and `annotate_horizon` (`pydyn/obc_ho.py`, called from the `simulate` of `HigherOrderNews` and `HigherOrderRegime`): on `horizon_too_short`, when the unperturbed expected path from the failing state ends at the bound and the steady state or the risky mean binds as well, the message gets a "Long-run check" sentence with the three gaps and the advice (check the steady state and the parameters against the bound; a longer horizon is unlikely to help); `err.long_run` always holds the numbers. Nothing else changed: no default, no classification, no solver. Test: `tests/test_obc_long_run_note.py` (bound above the steady state at order 1 and 2 including horizon 160; the 1 bp window where order 1 completes and order 2 fails; no note when the path leaves the bound).
