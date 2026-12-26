# Look-ahead for the OBC particle filter (branch pf-look-ahead, worktree wt/twist)
Scripts/outputs: /home/claude/audit/twist. Papers read (arXiv 1511.06286, 1708.08396, 1302.5206).
## Design (26 Dec)
pending series at t = missing at t, observed later (before the first data: not observed in the first period with data). psi_t = density of their next values given
x_t, linear model without the bound, backward recursion (obc_ahead.py); mixed with a share eps of the density that ignores x (bounded below, still a martingale).
Weights carry psi_t/psi_{t-1}. Ancestors: W/psi_{t-1} * evidence * E[psi_t|x_{t-1}]. Start: spell rules of the first period joined with the pending values.
lik per period: Z_t * sum W/psi_t (untwisted). Variants to measure: proposal with psi as pseudo-observations; all future data (step 2).
`particles` 0.4 is installable from PyPI here.
## First figures (twist/base.py, bnd.py, s2.py)
Synthetic 500 particles, mean/sd: 4late -2.4/2.3 -> -0.7/0.6; 8late -27.6/18.6 -> -1.4/1.8 (joint proposal -0.6/1.1); 8 series missing 21-40: -6.3/3.1 -> -0.8/0.9 (joint -0.6/0.5).
Step 2 (every later value): synthetic great with joint (sd 0.27), but on NKM joint HURTS: sd 0.42 -> 1.10 (order 1), 0.48 -> 1.32 (order 2). Weights only: NKM 0.42 -> 0.33, 0.48 -> 0.39; nk 0.21 -> 0.22, 0.25 -> 0.26.
(An earlier run of joint on nk/NKM was invalid: compiled search ignored the extra rows; fixed.)
Per-period lik by reweighting with 1/psi is bad (rms up to 7, presample 10 off by +2): plan = plain companion run inside a window with psi, branched from the same particles.
Medium NK model of the guide (34 variables) is not on disk: use reference/obc_sw_zlb.mod instead.
SW-ZLB: 194 s per run of 200 particles (no unique solutions): unusable. Step 2 judged on synthetic (free and binding), nk, NKM.
Step 2 on NKM (60 seeds, 300 particles; sd): full data 0.42 -> 0.38 (weights only; window 1/4 periods 0.53/0.42, i.e. nothing); pi missing 41-70: 0.47 -> 1.37 (share 0.3: 0.93); output late 0.92 -> 0.45. joint on full data 1.10. => LEAVE OUT.
Step 1 on nk/NKM (s1.py, s1c.py): no harm anywhere, also when the values arrive inside a spell. Decision: joint search, share 0.05, no widening.
restarted; experiment code = audit/twist/expt (commit 9aedee7), run with TW=...; running entry.py, syb.py -> *.txt
Final code committed (obc_ahead.py, run/begin in obc_pf.py). same.py: 32 cases bit-identical to 53557ef (no late series; or look_ahead=False).
Entry (entry.txt): NKM periods 36-48, spell begins in 41: sd 0.133 none, 0.149 weights only, 1.04 joint => step 2 out.
TODO: after-table (base.py), numpy=compiled, unbiasedness (unb.py), timing, particles check, tests, guide, OCCBIN_PPF.md sentences.
FOUND (emp3.py, small K=1 model): psi = marginal density of the late value ignores the data observed meanwhile; in 2 of 8 data sets sd 0.6 -> 3.8 (state split pulled wrong way).
Remedy tried: psi = density of the pending values given x_t AND the other series' data up to their arrival (conditional), class rewritten.
Conditional psi (committed): K=1,2,3, 8 data sets each: never worse, rms sd 0.43-0.59 -> 0.16; 1.3-1.8 -> 0.35; 8 -> 0.3; gaps 0.24/0.50/0.57 -> 0.20/0.35/0.31. Next: NKM/nk with it (s3.py)
NKM/nk with conditional psi: neutral (s3nkm.txt, s3nk). Synthetic 21 states at the bound, 8 late (syb2.py 1 500 8): starts in a spell: off mean -5.5-6.45, sd 8.2 -> sd 0.41; arrives in a spell: sd 9.8 -> 1.4. Share .05 vs .3: no difference, keep .05.
Running: final.sh -> same.txt base500.txt base2000.txt unb.txt
Found at the bound: psi that includes the first data (empty first periods) or all data after an empty period harms (nk: ratio 0.19; sd .5 -> 1.9). Now: before the first data and after
any wholly empty period only the series missing in the NEXT period with data are pending. hole.txt (before), hole2.txt (after): no harm. Class final. Then: tests, final.sh rerun, guide, PPF sentences.
guide drafted (placeholders @TABLE@ @TIME@ @UNB@); final.sh running -> same, path*, base*c, unb, syb2, s3nkm1/2, s3nk
guide filled; running targeted tests (tests.txt)
## PAUSED 26 Dec at the owner's request (go on Tuesday)
Finished: step 1 (obc_ahead.py, obc_pf.py, option obc_pf_look_ahead, on by default), step 2 measured and left out, step 3 tests with `particles` (installed only in audit/twist/pkg), guide, sentences in OCCBIN_PPF.md.
Last code change: a pending series stays pending through periods without data (flaw found by 2 tests of test_obc_pf.py). After it: test_obc_ahead + test_obc_pf 50 passed.
Before it: 9 targeted files gave 133 passed, 1 skipped, those 2 failed.
Left, NOT run after the last change: same.py (bit identity), unbiasedness at the bound with a gap running into empty periods, tests/test_obc_estimation.py, test_obc_native_options.py, test_obc_kernel.py, test_obc_perf.py, test_enkf*.py; then the full check.
The figures in the guide (base500c/base2000c, unb, s3, syb2) also predate it; of these only `mixed` in unb.txt could be affected.
Not covered: medium NK model (34 variables) not on disk; enkf and the guided reference filter do not look ahead.
Next command: . /home/claude/setup/env.sh; cd /home/claude/wt/twist; python /home/claude/audit/twist/same.py; PYTHONPATH=/home/claude/audit/twist/pkg python -m pytest -q tests/test_obc_ahead.py tests/test_obc_estimation.py tests/test_obc_native_options.py tests/test_obc_kernel.py tests/test_obc_perf.py tests/test_enkf*.py
