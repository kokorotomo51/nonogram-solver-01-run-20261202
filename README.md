[![](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![](https://make.fun/badge/nonogram-solver-01-run-20261202/kokorotomo51/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![](https://make.fun/badge/nonogram-solver-01-run-20261202/kokorotomo51/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Nonogram solver. One program answers all ten instances in a single run: exact line propagation (every cell forced in all consistent placements of a line, computed by dynamic programming) to a fixed point, then deterministic depth-first search that branches on whole-line placements when the most constrained line has few of them, and on single cells otherwise. All work is budgeted by counting line solves and search nodes, never by elapsed time, so two executions write the same bytes.
