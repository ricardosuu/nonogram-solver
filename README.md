# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ricardosuu/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ricardosuu/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Solves the 10 puzzles of a set (`/input/i001` … `/input/i010`) and writes
`/output/<id>/solution.txt` for each: one line per row, `#` filled, `.` empty.

Competition: https://make.fun/bounty/nonogram-solver-01-run-20261202

## How it works

- **Exact line solving** by dynamic programming over block placements
  (forward/backward feasibility tables, with prefix sums so every
  block-validity test is O(1)). A line's forced cells are the cells every
  consistent placement agrees on; a line with no placement is a
  contradiction.
- **Constraint propagation** runs line solving to a fixpoint, seeded
  incrementally: only a changed cell's row and column are re-solved, and
  the cascade follows only lines that gain a cell.
- **Probing**: for an unknown cell, try it filled and empty, propagate each
  trial, and keep whatever both trials agree on (plus the forced value
  when one trial contradicts). Probing runs to a fixpoint.
- **Search**: depth-first, one cell at a time. At each node the unknown
  cells are ordered by combined row+column fill confidence
  (belief-propagation log-odds from exact per-line placement marginals,
  counted in Float64), the most confident ones are probed, and the search
  branches on the most confident remaining cell, most likely value first.
- **Budgets are work, not wall clock**: search nodes and probing line
  solves are counted and capped per puzzle (scaled by puzzle area), so two
  runs produce byte-identical output. No randomness, no clock reads.

## Run

```
node main.ts
```

It reads `/input` and writes `/output` (override with
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`, as the kit's starter does).
Node 22+, standard library only, no dependencies.

---

<sub>Entered on [make.fun](https://make.fun/?ref=dmbxhkt9&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
