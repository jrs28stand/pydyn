# OccBin: when the reported regimes depend on rounding

In some models the regime history that OccBin reports (`regime_history`: when each constraint starts and stops binding) can change with the last
digit of the calculation, while the likelihood does not. **This matters only for vulnerable models, and there only if you read the regime
history itself.** Most models are not affected.

## Which models are vulnerable

OccBin guesses a sequence of regimes, solves the model, checks the constraints and repeats until the guess confirms itself. A model is vulnerable
when **two different sequences confirm themselves** in the same period. This happens where a variable stays extremely close to its bound for a long
time, so that a spell can end a few periods earlier or later without breaking either condition. The piecewise Kalman filter then tries more than one
starting guess, finds both sequences, and keeps the one with the better likelihood. If the likelihoods are equal, the last digit decides.

Example: `dynrbc`, Dynare's RBC model with two constraints. Its second constraint binds when investment is more than 0.000001 below its *steady
state* (`bind i-steady_state(i)<-0.000001`). As the model returns to its steady state, investment settles almost exactly on that threshold, so the
date at which the spell ends is hardly determined: around period 50 of the sample, solutions with the spell ending in period 91 and in period 94,
say, are both valid, with investment within 5e-6 of the threshold.

**Rule of thumb:** a constraint whose threshold lies at, or very near, the steady state makes a model vulnerable. A lower bound on the interest rate
well below its steady state does not.

## How often, and what changes

Measured on 24 December 2026, new order of the sums against the former one, at random parameter values:

| Model | Filter | Evaluations | Regime history differs |
|---|---|---|---|
| `dynrbc`, two constraints | piecewise Kalman | 708 | 458 |
| `dynrbc` | inversion | 881 | 0 |
| NKM (lower bound on the interest rate) | piecewise Kalman | 3,113 | 0 |
| NKM | inversion | 1,391 | 0 |
| NKM small, `bf` | both or piecewise Kalman | 1,233 | 0 |

- **Likelihood on `dynrbc`:** equal to about 1e-13, because both sequences give the same solution for the current period and differ only in the
  distant future.
- **Estimation:** Markov chains from the same start and proposal were identical to the last bit, on `dynrbc` too.
- **It is not new.** The former code changed 307 of 445 histories against itself when the parameters moved by one unit in the last place, and
  the histories of Dynare and pydyn already differed there. Neither sequence is the better one: both pass OccBin's test.
- **Rare exception:** with missing data, 1 of about 6,000 NKM evaluations took another regime *and* another likelihood (1081.84 against 1080.86).
  At that point the filter itself is unstable: the former code ranged from 1080.85 to 1082.02 under the same small moves of the parameters.

## What to do

- To see whether your model is vulnerable, evaluate the likelihood twice, the second time with one parameter multiplied by `1 + 1e-15`, and compare
  the regime histories. If they differ, do not read much into the exact end of a long spell.
- `PYDYN_REGROUP=0` gives the former order of the sums, and Octave mode (`octave_exact=True`) Octave's. They choose reproducibly, not better.
