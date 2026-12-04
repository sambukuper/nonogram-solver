# nonogram-solver

An exact nonogram solver for the make.fun competition
`nonogram-solver-01-run-20261202`: one program answers a set of 10
nonograms in a single run, within one 60-second wall budget.

## Method

The score is all or nothing per puzzle (1,000 points for a grid that
satisfies every clue, 0 otherwise) and every puzzle is guaranteed to have
at least one solution, so the solver is an exact search, not a heuristic
that guesses:

1. **Line solving to a fixed point.** Each row and column is solved exactly
   with a forward/backward dynamic program over its block placements: the
   cells every consistent placement agrees on are fixed. This is the same
   core every strong nonogram solver uses.
2. **Full probing** on small and medium puzzles (each unknown cell tried
   both ways; a value that contradicts is ruled out, with everything its
   trial proved).
3. **Depth-first search branching on whole-line placements** on small and
   medium puzzles. At each node the line with the fewest consistent
   placements is branched on and its placements are enumerated; when every
   line still has too many placements it falls back to branching on one cell
   of the most constrained line. Every branch is checked by propagation, so
   a wrong branch dies fast.
4. **Belief propagation plus guided search on the 60-70 tier** (Agent 8).
   Line solving settles about 2 of 4,000 cells there, so the old search
   cannot start; instead loopy belief propagation over the factor graph
   (cells are variables, each row and column one factor, messages by exact
   forward-backward over the line's placements) gives per-cell filled
   probabilities that are 98.8% accurate on fresh large draws, and an exact
   depth-first search branches on the most confident unfixed cell, belief's
   value first, with backtracking on contradiction. Three attempts run in
   rounds across the unsolved large puzzles: fast factor at damping 0.5,
   slow (log-space) factor at damping 0.7, fast factor at damping 0.7, each
   40 sweeps and at most 30,000 line solves, under one shared counted work
   budget for the tier. The old large-tier probe is skipped: a probe pass
   moves about one cell there for up to 40,000 work.

The solver is fully deterministic: work is budgeted in counted line solves
(and counted BP sweeps, converted to the same units), never by the clock,
so two executions write the same bytes. It reads no clock, no randomness
and no network, and uses only Node's built-in modules. One caution: the BP
beliefs use floating-point arithmetic, so a different JavaScript engine
could round a belief differently and take a different search path; the
solve margins are wide (measured solves need at most 18,900 of the 30,000
line solves per attempt), and the two-execution determinism check runs on
one server, so the outputs still match byte for byte there.

## Measured results (practice set, `grade-local --driver process`)

- Score **1,000,000 / 1,000,000**: 10 of 10 puzzles solved (v1: 600,000).
  The house baseline (`line-guess` 1.0.0) scores 200,000 on the same set.
- Wall time 8.8 s of the 60 s budget per execution (15%), and two runs
  write byte-identical outputs.
- Fresh draws from the same generator (two extra sets): 8/10 on both
  (v1: 5/10 on the first; the one medium puzzle that fails there fails for
  v1 too). Portfolio scratch tests on six more fresh large puzzles: 5 of 6
  solved (fast 0.5 takes 4, fast 0.7 one more; one resists all three
  attempts). Typical guided solve costs 3,700-18,900 line solves in
  400-1,900 nodes.

## Usage

```
node main.ts
```

Reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line a row). `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` override the directories for local runs. Every
instance is always answered in the stated format, even when unsolved.
