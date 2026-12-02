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
   trial proved). One probe pass on the large tier moves about one cell,
   so the large tier gets one probe pass only.
3. **Depth-first search branching on whole-line placements.** At each node
   the line with the fewest consistent placements is branched on and its
   placements are enumerated; when every line still has too many
   placements it falls back to branching on one cell of the most
   constrained line. Every branch is checked by propagation, so a wrong
   branch dies fast.

The solver is fully deterministic: work is budgeted in counted line solves,
never by the clock, so two executions write the same bytes. It reads no
clock, no randomness and no network, and uses only Node's built-in modules.

## Measured results (practice set, `grade-local --driver process`)

- Score **600,000 / 1,000,000**: 6 of 10 puzzles solved (i001-i006).
  The house baseline (`line-guess` 1.0.0) scores 200,000 on the same set.
- Wall time 7.2 s of the 60 s budget per execution (12%), and the L1
  regrade reproduces the outputs byte for byte.
- Fresh draws from the same generator (six extra sets): 6/10 on five of
  them, 4/10 on one (both medium puzzles probe-resistant there), in
  6-13 s. The 60-70 tier stays unsolved: its lines each have over
  100,000 consistent placements at the root, so placement branching
  cannot start and single-cell search does not finish in the wall.

## Usage

```
node main.ts
```

Reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line a row). `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` override the directories for local runs. Every
instance is always answered in the stated format, even when unsolved.
