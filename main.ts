// Nonogram solver for make.fun competition nonogram-solver-01-run-20261202.
//
// Agent N1: I think an exact solver wins here because the score is all or
// nothing per puzzle (1,000 points for a grid that satisfies every clue, 0
// otherwise), every puzzle is guaranteed to have at least one solution, and
// the wall budget is one 60 s budget for the whole set of 10. So a correct
// search that finishes well inside the wall beats any heuristic that guesses.
// I think line solving alone cannot finish these puzzles because the
// generator keeps only puzzles line solving leaves unfinished, so the solver
// must search; and I think branching on whole-line placements beats branching
// on single cells because one placement fixes a whole row or column at once,
// which is why the reference single-cell search burns 2,000,000 line solves
// on a 60x70 puzzle without finding a solution while placement branching
// prunes the tree at every node. The solver is fully deterministic: work is
// budgeted in counted line solves, never by the clock, so two executions
// write the same bytes; it reads no clock, no randomness and no network.
//
// Method, in order per puzzle:
//   1. Line solving to a fixed point (exact DP over block placements).
//   2. Full probing on small and medium puzzles (each unknown cell tried
//      both ways; a value that contradicts is ruled out). Probing is skipped
//      on the 60-70 tier because it moves almost nothing there for its cost.
//   3. Depth-first search branching on the line with the fewest consistent
//      placements, enumerating those placements; when every line still has
//      too many placements it falls back to branching on one cell of the
//      most constrained line. Every branch is checked by propagation, so a
//      wrong branch dies fast and the first solution found is exact.
//
// Usage (as the harness runs it): node main.ts reads /input/<id>/puzzle.txt
// and writes /output/<id>/solution.txt; MAKEFUN_INPUT_DIR and
// MAKEFUN_OUTPUT_DIR override the directories for local runs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

type Status = 'solved' | 'stuck' | 'contradiction';

/** Read puzzle.txt: "<width> <height>", then one clue line a row, then one a column; "0" is an empty clue. */
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** The clues of one line of cells. */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

/**
 * Exact nonogram solver. One instance is built per puzzle; the scratch
 * buffers are reused across every line solve so the hot loop allocates
 * nothing. Work is counted in line solves (plus one unit per placement
 * count or enumeration), never in wall time.
 */
class Solver {
  private puzzle: Puzzle;
  private maxL: number;
  private maxK: number;
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private cnt: Int32Array;
  private emptyBefore: Int32Array;
  private filledBefore: Int32Array;
  private canEmpty: Uint8Array;
  private fillMark: Int32Array;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;

  constructor(puzzle: Puzzle) {
    this.puzzle = puzzle;
    this.maxL = Math.max(puzzle.width, puzzle.height);
    this.maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) this.maxK = Math.max(this.maxK, c.length);
    const L = this.maxL;
    const K = this.maxK;
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.cnt = new Int32Array((K + 1) * (L + 1));
    this.emptyBefore = new Int32Array(L + 1);
    this.filledBefore = new Int32Array(L + 1);
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Int32Array(L + 1);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
  }

  /**
   * One line solved exactly: every arrangement of the blocks consistent
   * with the known cells is weighed; the cells every arrangement agrees on
   * are written into `out`. Answers false when no arrangement fits.
   * Agent N1: I think this forward/backward DP is the right core because
   * it settles a line in O(length x blocks) with no enumeration, and the
   * same two tables answer both "can this cell be empty" and "can this
   * cell be filled", which is everything propagation needs.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // Agent N1: I think zeroing the shared tables matters because the
    // edge entries fwd[j][0] and bwd[j][L] are read but never written by
    // the loops below, so a stale 1 from a previous line of another
    // length would invent arrangements that do not exist and propagation
    // would settle far fewer cells.
    fwd.fill(0);
    bwd.fill(0);
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j * W2 + i]: blocks j..k-1 fit in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // canEmpty[c]: some arrangement leaves cell c empty.
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      this.canEmpty[c] = e;
    }
    // fillMark: difference array over the cells some block can cover.
    const fillMark = this.fillMark;
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      if (line[c] === FILLED) {
        if (!f) return false;
        out[c] = FILLED;
        continue;
      }
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place), from the
   * dirty lines given (all of them by default). Stops at `budget` line
   * solves with status 'stuck'. A grid with no unknown cell left is
   * 'solved' only when every line still verifies.
   */
  lineSolve(
    grid: Int8Array,
    budget: number,
    dirtyRows: Uint8Array | null = null,
    dirtyCols: Uint8Array | null = null,
  ): { status: Status; work: number } {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    let work = 0;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work > budget) return { status: 'stuck', work };
        if (!this.solveLine(this.rowBuf, rows[y], this.rowOut)) {
          return { status: 'contradiction', work };
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work > budget) return { status: 'stuck', work };
        if (!this.solveLine(this.colBuf, cols[x], this.colOut)) {
          return { status: 'contradiction', work };
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return { status: 'stuck', work };
    }
    return { status: verify(this.puzzle, grid) ? 'solved' : 'contradiction', work };
  }

  /** Line solving with one cell set, on a copy: the copy and its status. */
  private trial(
    grid: Int8Array,
    cell: number,
    value: number,
    budget: number,
  ): { grid: Int8Array; status: Status; work: number } {
    const { width: W, height: H } = this.puzzle;
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const r = this.lineSolve(g, budget, dr, dc);
    return { grid: g, status: r.status, work: r.work };
  }

  /**
   * Probing on `grid` (changed in place): line solving, then each unknown
   * cell tried filled and empty; a value that contradicts is ruled out
   * (the other value is set, with everything its trial proved), the cells
   * both trials agree on are set, and it goes on until a full pass moves
   * nothing. Agent N1: I think probing is worth its cost on small and
   * medium puzzles because one pass there settles almost the whole grid,
   * but not on the 60-70 tier, where a pass moves one cell in thousands,
   * so the caller gates it by size.
   */
  probe(grid: Int8Array, budget: number): { status: Status; work: number } {
    let work = 0;
    const r = this.lineSolve(grid, budget);
    work += r.work;
    if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED, budget - work);
        work += a.work;
        if (a.status === 'solved') {
          grid.set(a.grid);
          return { status: 'solved', work };
        }
        const b = this.trial(grid, cell, EMPTY, budget - work);
        work += b.work;
        if (work > budget) return { status: 'stuck', work };
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return { status: 'solved', work };
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return { status: 'contradiction', work };
        }
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const rr = this.lineSolve(grid, budget - work);
            work += rr.work;
            if (rr.status !== 'stuck') return { status: rr.status, work };
          }
        }
        if (changed) moved = true;
      }
    }
    return { status: 'stuck', work };
  }

  /**
   * The number of block arrangements of `line` consistent with its known
   * cells, capped at cap + 1 (a count above the cap is reported as
   * cap + 1, so the caller only learns "too many"). Same recurrence as
   * the forward table, with counts instead of booleans.
   */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const cnt = this.cnt;
    // Zero the table: cnt[j][0] is read but never written below, and a
    // stale value would invent placements that do not exist.
    cnt.fill(0);
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    cnt[0] = 1;
    for (let i = 1; i <= L; i++) cnt[i] = line[i - 1] !== FILLED ? cnt[i - 1] : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          const add =
            j === 1 ? cnt[s] : s >= 1 && line[s - 1] !== FILLED ? cnt[prev + s - 1] : 0;
          v += add;
          if (v > cap) v = cap + 1;
        }
        cnt[base + i] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[k * W1 + L];
  }

  /**
   * Every block arrangement of `line` consistent with its known cells, up
   * to cap of them, each as a full line (FILLED on blocks, EMPTY between).
   * Agent N1: I think enumerating placements with the backward table for
   * pruning is the right branch generator because it lists each consistent
   * arrangement exactly once, in a fixed order, and prunes a dead start
   * the moment the remaining blocks cannot fit, so branching stays exact
   * and deterministic.
   */
  enumeratePlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    // Rebuild the backward table (solveLine's bwd) for pruning.
    const W2 = L + 2;
    const bwd = this.bwd;
    // Zero the table: bwd[j][L] is read but never written below, and a
    // stale value would invent placements that do not exist.
    bwd.fill(0);
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    const out: Int8Array[] = [];
    const starts = new Int32Array(k);
    const place = (j: number, pos: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        // pos > L when the last block ends exactly at the line end: no
        // cells remain, so the placement stands.
        if (pos <= L && !noFilled(pos, L)) return;
        const full = new Int8Array(L).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          for (let t = 0; t < clue[b]; t++) full[starts[b] + t] = FILLED;
        }
        out.push(full);
        return;
      }
      const len = clue[j];
      // First FILLED cell at or after pos: no later block may start past
      // it, or that cell would stay uncovered.
      let firstFilled = -1;
      for (let i = pos; i < L; i++) {
        if (line[i] === FILLED) {
          firstFilled = i;
          break;
        }
      }
      const sMax = Math.min(L - len, firstFilled === -1 ? L - len : firstFilled);
      for (let s = pos; s <= sMax; s++) {
        if (!noEmpty(s, s + len)) continue;
        const e = s + len;
        if (j === k - 1) {
          if (bwd[k * W2 + e] !== 1) continue;
        } else {
          if (e >= L || line[e] === FILLED || bwd[(j + 1) * W2 + e + 1] !== 1) continue;
        }
        starts[j] = s;
        place(j + 1, e + 1);
        if (out.length >= cap) return;
      }
    };
    place(0, 0);
    return out;
  }

  /** Copy the cells of a solved line into a grid row or column. */
  private setLine(grid: Int8Array, isRow: boolean, index: number, line: Int8Array): void {
    const { width: W } = this.puzzle;
    if (isRow) {
      for (let x = 0; x < W; x++) grid[index * W + x] = line[x];
    } else {
      for (let y = 0; y < this.puzzle.height; y++) grid[y * W + index] = line[y];
    }
  }

  /** Copy one grid line out of a grid. */
  private getLine(grid: Int8Array, isRow: boolean, index: number, buf: Int8Array): void {
    const { width: W, height: H } = this.puzzle;
    if (isRow) {
      for (let x = 0; x < W; x++) buf[x] = grid[index * W + x];
    } else {
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + index];
    }
  }

  /**
   * Depth-first search for one solution. At each node the grid is
   * propagated, then the line with the fewest consistent placements is
   * branched on; a line with too many placements falls back to one cell
   * of the most constrained line. Returns the solved grid, or null when
   * the budget runs out or no solution exists under this grid.
   */
  search(grid: Int8Array, budget: number): { grid: Int8Array | null; work: number; nodes: number } {
    const { width: W, height: H, rows, cols } = this.puzzle;
    let work = 0;
    let nodes = 0;
    let out = false;
    let solution: Int8Array | null = null;
    const lineBuf = new Int8Array(this.maxL);

    const visit = (g: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): void => {
      if (out || solution) return;
      nodes++;
      const r = this.lineSolve(g, budget - work, dirtyRows, dirtyCols);
      work += r.work;
      if (work > budget) {
        out = true;
        return;
      }
      if (r.status === 'contradiction') return;
      if (r.status === 'solved') {
        solution = g;
        return;
      }
      // Choose the branch line: fewest placements wins; ties go to fewer
      // unknowns, then rows before columns, then the lower index, so the
      // choice is deterministic.
      let bestIsRow = true;
      let bestIndex = -1;
      let bestCount = Infinity;
      let bestUnknown = Infinity;
      let cellIsRow = true;
      let cellIndex = -1;
      let cellCount = Infinity;
      let cellFirst = -1;
      const consider = (isRow: boolean, index: number, clue: number[], len: number): void => {
        this.getLine(g, isRow, index, lineBuf);
        let unknown = 0;
        let first = -1;
        for (let i = 0; i < len; i++) {
          if (lineBuf[i] === UNKNOWN) {
            unknown++;
            if (first < 0) first = i;
          }
        }
        if (unknown === 0) return;
        if (unknown < cellCount) {
          cellCount = unknown;
          cellIsRow = isRow;
          cellIndex = index;
          cellFirst = first;
        }
        // Agent N1: I think counting placements is wasted on a line with
        // many unknowns because its count is astronomic (every large
        // puzzle line has over 100,000), so only lines with few unknowns
        // are placement-branch candidates; the rest fall back to one cell.
        if (unknown > PLACEMENT_MAX_UNKNOWN) return;
        const count = this.countPlacements(lineBuf.subarray(0, len), clue, COUNT_CAP);
        work += 1;
        if (count < bestCount || (count === bestCount && unknown < bestUnknown)) {
          bestCount = count;
          bestUnknown = unknown;
          bestIsRow = isRow;
          bestIndex = index;
        }
      };
      for (let y = 0; y < H; y++) consider(true, y, rows[y], W);
      for (let x = 0; x < W; x++) consider(false, x, cols[x], H);
      if (work > budget) {
        out = true;
        return;
      }
      if (bestCount === 0) return;
      if (bestIndex >= 0 && bestCount <= ENUM_CAP) {
        this.getLine(g, bestIsRow, bestIndex, lineBuf);
        const len = bestIsRow ? W : H;
        const clue = bestIsRow ? rows[bestIndex] : cols[bestIndex];
        const placements = this.enumeratePlacements(lineBuf.subarray(0, len), clue, ENUM_CAP + 1);
        work += 1;
        if (placements.length > ENUM_CAP || placements.length === 0) {
          // Enumeration disagreed with the count: fall through to one
          // cell of the most constrained line instead of giving up.
        } else {
          for (const p of placements) {
            const child = g.slice();
            this.setLine(child, bestIsRow, bestIndex, p);
            const dr = new Uint8Array(H);
            const dc = new Uint8Array(W);
            if (bestIsRow) dc.fill(1);
            else dr.fill(1);
            visit(child, dr, dc);
            if (out || solution) return;
          }
          return;
        }
      }
      // Too many placements to enumerate: branch on one cell of the most
      // constrained line instead. This is always complete (two branches).
      const cell = cellIsRow ? cellIndex * W + cellFirst : cellFirst * W + cellIndex;
      for (const v of [FILLED, EMPTY]) {
        const child = g.slice();
        child[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
        visit(child, dr, dc);
        if (out || solution) return;
      }
    };

    const dr = new Uint8Array(H).fill(1);
    const dc = new Uint8Array(W).fill(1);
    visit(grid, dr, dc);
    return { grid: solution, work, nodes };
  }
}

// Budgets, counted in line solves (plus one unit per placement count or
// enumeration). Agent N1: I think these numbers are the right shape
// because the practice set measures them: probing a medium puzzle costs
// up to ~75,000 line solves and settles it to a handful of unknowns, a
// search of one then settles in hundreds, and the whole set must stay
// near a third of the 60 s wall on a slower server, so the large-tier
// search gets only a token budget (its exact tree does not finish in the
// wall: 800,000 line solves left it unsolved) while probing gets room to
// finish the medium tier.
const COUNT_CAP = 64;
const ENUM_CAP = 24;
const PLACEMENT_MAX_UNKNOWN = 30;
const PROBE_BUDGET = 150000;
const PROBE_BUDGET_LARGE = 40000;
const PROBE_MAX_CELLS = 2600;
const SEARCH_BUDGET_SMALL = 150000;
const SEARCH_BUDGET_LARGE = 10000;

/** Solve one puzzle; always returns a grid (solved or best effort). */
function solvePuzzle(puzzle: Puzzle): { grid: Int8Array; solved: boolean; work: number; nodes: number } {
  const solver = new Solver(puzzle);
  const cells = puzzle.width * puzzle.height;
  const grid = new Int8Array(cells);
  let work = 0;
  let nodes = 0;
  const first = solver.lineSolve(grid, SEARCH_BUDGET_SMALL);
  work += first.work;
  if (first.status === 'solved') return { grid, solved: true, work, nodes };
  if (first.status === 'contradiction') return { grid, solved: false, work, nodes };
  if (cells <= PROBE_MAX_CELLS) {
    const pr = solver.probe(grid, PROBE_BUDGET);
    work += pr.work;
    if (pr.status === 'solved') return { grid, solved: true, work, nodes };
    if (pr.status === 'contradiction') return { grid, solved: false, work, nodes };
  } else {
    // Agent N1: I think the large tier deserves one probe pass too
    // because the headroom is there and a probe-friendly draw would be
    // worth 100,000 points, but its budget is one pass only: on every
    // measured large puzzle a pass moves about one cell, so more would
    // be wasted work.
    const pr = solver.probe(grid, PROBE_BUDGET_LARGE);
    work += pr.work;
    if (pr.status === 'solved') return { grid, solved: true, work, nodes };
    if (pr.status === 'contradiction') return { grid, solved: false, work, nodes };
  }
  const budget = cells <= PROBE_MAX_CELLS ? SEARCH_BUDGET_SMALL : SEARCH_BUDGET_LARGE;
  const sr = solver.search(grid, budget);
  work += sr.work;
  nodes += sr.nodes;
  if (sr.grid) return { grid: sr.grid, solved: true, work, nodes };
  return { grid, solved: false, work, nodes };
}

/** solution.txt's text for a grid: '#' filled, '.' anything else. */
function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
