# Pilot: a neural network as the solution of a model with a bound (30 December 2026)

Research code on borrow.mod (the study's small borrowing model); not part of pydyn. Branch `wip/obc-joint`.

`grid.py` solves the model on a grid (endogenous grid method): the reference. `net.py` trains the network (three hidden layers; loss: Euler equation and limit through the
Fischer-Burmeister function; states from the network's own paths). `compare.py`, `nettest.py`: accuracy on 2,000 to 3,000 periods with common shocks. `gfit.py`: the study's estimation on data
from the grid solution. `netfit.py`: the same with the network inside pydyn's ensemble filter. `gsum.py` -> `data/summary.txt`.

## Accuracy at the study's parameters
| | mean abs error in consumption | 99% | limit slack |
|---|---|---|---|
| Grid solution | (reference) | | 80% of quarters |
| Network, these parameters only (4 minutes) | 0.07% | 0.40% | |
| Network, one for all seven parameters (53 minutes) | 0.02% | 0.13% | |
| pydyn, news method, order 1 | 0.94% | 4.2% | 54% |
| pydyn, news method, order 2 | 0.97% | 5.1% | 57% |
| pydyn, order 2 with cubature (127 points; more points: the same) | 0.99% | 6.2% | 99% |

At five other parameter vectors: network 0.02 to 0.08% (part of it the coarser grid used there), order 2 0.37 to 1.29%. Two independent methods (grid, network) agree, so the gap is pydyn's solution
method's, not a fault of the reference. Orders 1 and 2 do not price the risk that the limit binds later: households borrow too much. Cubature is meant to price it, and here overshoots.

## Estimation on data from the grid solution (20 datasets, 150 quarters, 1% measurement error known)
See `data/summary.txt`. GAMMAC (risk aversion, true 2): ensemble filter with pydyn's order-2 solution 53% too high (median), with the network 1%.
The same filter in both, so the difference is the solution. The estimates with the network are confined to its box (1 to 3.5 for GAMMAC); the others are not.

## Limits
One small model with three states and a limit that matters most of the time: a hard case for local methods. No conclusion on larger models or on a lower bound that binds rarely.
The network's equations are written by hand; nothing reads a .mod file. The particle filter was fitted on two datasets only.
