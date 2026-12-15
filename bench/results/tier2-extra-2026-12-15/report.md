# Tier-2 timing, extra cases: pydyn vs Dynare 7.2 / Octave 8.4

Seconds. Same protocol as `tier2.py`. `x` = Octave / pydyn (above 1: pydyn faster); the pydyn columns are its default path (`pydyn`) and Octave mode with Dynare's bugs reproduced (`pydyn-octave`).

| case | Octave cold | pydyn cold | x | pydyn-octave cold | x | Octave warm | pydyn warm | x | pydyn-octave warm | x |
|---|---|---|---|---|---|---|---|---|---|---|
| Smets-Wouters 2007, fmincon (-DParallel=false) | 201 | 34.61 | 5.82 | 91.35 | 2.20 | 270 | 37.85 | 7.15 | 91.27 | 2.96 |
| Smets-Wouters 2007, fmincon with UseParallel (-DParallel=true), pydyn only |  | 29.31 |  | 65.16 |  |  | 29.25 |  | 58.39 |  |
| fs2000 posterior mode, csminwel, with analytic_derivation | 53.69 | 4.69 | 11.46 | 14.30 | 3.75 | 38.97 | 4.25 | 9.17 | 12.89 | 3.02 |
| fs2000 posterior mode, csminwel, without analytic_derivation | 9.55 | 0.75 | 12.71 | 0.93 | 10.32 | 8.70 | 0.61 | 14.36 | 0.79 | 10.95 |

UseParallel (`pydyn`, 2 workers), cold: serial 34.6 s, parallel 29.3 s, speed-up 1.18x.

UseParallel (`pydyn-octave`, 2 workers), cold: serial 91.4 s, parallel 65.2 s, speed-up 1.40x.

analytic_derivation (`octave`), cold: with 53.7 s, without 9.6 s, ratio without/with 0.18.

analytic_derivation (`pydyn`), cold: with 4.7 s, without 0.8 s, ratio without/with 0.16.

analytic_derivation (`pydyn-octave`), cold: with 14.3 s, without 0.9 s, ratio without/with 0.06.
