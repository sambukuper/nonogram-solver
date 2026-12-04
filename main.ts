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
  // Agent 8: belief-propagation scratch, reused across every factor call so
  // the hot loop allocates nothing. F/B hold the forward/backward tables of
  // one line factor; wF/wE its cell weights; PF/PE their prefix products
  // (linear-space factor) or prefix log-sums (log-space factor); post the
  // factor's posterior; rMsg/cMsg the factor-to-cell log-odds messages.
  private wF: Float64Array;
  private wE: Float64Array;
  private PF: Float64Array;
  private PE: Float64Array;
  private F: Float64Array;
  private B: Float64Array;
  private post: Float64Array;
  private rMsg: Float64Array;
  private cMsg: Float64Array;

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
    const N = puzzle.width * puzzle.height;
    this.wF = new Float64Array(this.maxL);
    this.wE = new Float64Array(this.maxL);
    this.PF = new Float64Array(this.maxL + 1);
    this.PE = new Float64Array(this.maxL + 1);
    this.F = new Float64Array((this.maxK + 1) * (this.maxL + 1));
    this.B = new Float64Array((this.maxK + 1) * (this.maxL + 2));
    this.post = new Float64Array(this.maxL);
    this.rMsg = new Float64Array(N);
    this.cMsg = new Float64Array(N);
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

  /**
   * One line factor's posterior, linear space: the probability of every cell
   * being filled, given the incoming log-odds `msg` (the other factor's
   * message) and the clue, over all consistent placements, weighted by the
   * incoming beliefs. Forward/backward tables hold plain weights; the
   * recurrences are linear homogeneous, so rescaling a whole table by one
   * constant stays valid, which keeps the tiny products representable.
   * Agent 8: I think this factor is the right core for the large tier
   * because line solving settles 2 of 4026 cells there, yet these beliefs
   * are 98.8% accurate on fresh large draws (96.7% of cells confident,
   * 99.8% of those right), so they order the exact search almost perfectly;
   * and I think the linear-space tables are worth it because they run a
   * sweep in ~11 ms where the log-space version needs ~34 ms, which is
   * what buys the portfolio its second and third attempts. Checked against
   * brute-force enumeration on 300 random lines: worst difference 1e-9.
   * Returns null when no placement is consistent (never on a live puzzle).
   */
  linePosteriorFast(msg: Float64Array, clue: number[], L: number): Float64Array | null {
    const k = clue.length;
    const wF = this.wF;
    const wE = this.wE;
    for (let i = 0; i < L; i++) {
      const m = msg[i] > 20 ? 20 : msg[i] < -20 ? -20 : msg[i];
      let q = 1 / (1 + Math.exp(-m));
      if (q < 1e-3) q = 1e-3;
      else if (q > 1 - 1e-3) q = 1 - 1e-3;
      wF[i] = q;
      wE[i] = 1 - q;
    }
    const PF = this.PF;
    const PE = this.PE;
    PF[0] = 1;
    PE[0] = 1;
    for (let i = 0; i < L; i++) {
      PF[i + 1] = PF[i] * wF[i];
      PE[i + 1] = PE[i] * wE[i];
    }
    const W1 = L + 1;
    const W2 = L + 2;
    const F = this.F;
    const B = this.B;
    // Agent 8: zero the tables first: F[j][0] and B[j][L] are read but never
    // written by the loops below, and a stale value from the previous line
    // would invent arrangements that do not exist (the same trap the
    // original solveLine's fills guard against).
    for (let t = 0; t < (k + 1) * W1; t++) F[t] = 0;
    for (let t = 0; t < (k + 1) * W2; t++) B[t] = 0;
    let logSF = 0;
    let logSB = 0;
    for (let i = 0; i <= L; i++) F[i] = PE[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = F[base + i - 1] * wE[i - 1];
        const s = i - len;
        if (s >= 0) {
          let t = 0;
          if (j === 1) t = F[s] * (PF[i] / PF[s]);
          else if (s >= 1) t = F[prev + s - 1] * wE[s - 1] * (PF[i] / PF[s]);
          v += t;
        }
        F[base + i] = v;
      }
      let mx = 0;
      for (let jj = 0; jj <= j; jj++) {
        const v = F[jj * W1 + L];
        if (v > mx) mx = v;
      }
      if (mx > 0 && (mx < 1e-100 || mx > 1e100)) {
        const c = mx < 1e-100 ? 1e100 : 1e-100;
        for (let t = 0; t < (j + 1) * W1; t++) F[t] *= c;
        logSF += Math.log(c);
      }
    }
    const Z = F[k * W1 + L];
    if (!(Z > 0)) return null;
    for (let i = 0; i <= L; i++) B[k * W2 + i] = PE[L] / PE[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = wE[i] * B[base + i + 1];
        const e = i + len;
        if (e <= L) {
          let t = 0;
          if (j === k - 1) t = (PF[e] / PF[i]) * (PE[L] / PE[e]);
          else if (e < L) t = (PF[e] / PF[i]) * wE[e] * B[next + e + 1];
          v += t;
        }
        B[base + i] = v;
      }
      let mx = 0;
      for (let jj = j; jj <= k; jj++) {
        const v = B[jj * W2];
        if (v > mx) mx = v;
      }
      if (mx > 0 && (mx < 1e-100 || mx > 1e100)) {
        const c = mx < 1e-100 ? 1e100 : 1e-100;
        for (let t = 0; t < (k + 1) * W2; t++) B[t] *= c;
        logSB += Math.log(c);
      }
    }
    const logZ = Math.log(Z);
    const post = this.post;
    for (let c = 0; c < L; c++) {
      let acc = 0;
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        for (let s = c - len + 1; s <= c; s++) {
          if (s < 0 || s + len > L) continue;
          let left: number;
          if (j === 0) left = PE[s];
          else if (s >= 1) left = F[j * W1 + s - 1] * wE[s - 1];
          else continue;
          const e = s + len;
          let right: number;
          if (j === k - 1) right = PE[L] / PE[e];
          else if (e < L) right = wE[e] * B[(j + 1) * W2 + e + 1];
          else continue;
          acc += left * (PF[e] / PF[s]) * right;
        }
      }
      let p = acc > 0 ? Math.exp(Math.log(acc) - logSB - logZ) : 0;
      if (!(p >= 0)) p = 0;
      if (p > 1) p = 1;
      post[c] = p < 1e-9 ? 1e-9 : p > 1 - 1e-9 ? 1 - 1e-9 : p;
    }
    return post;
  }

  /**
   * The same line factor in log space (logsumexp forward/backward). Slower
   * (~34 ms a sweep), but its beliefs differ from the linear-space run's
   * enough that the exact search takes a different path: on the practice
   * set it solves i008 at damping 0.7 (1,830 nodes) where the fast factor
   * fails at every damping tried, so it is the portfolio's third attempt,
   * not a duplicate of the first two.
   */
  linePosteriorSlow(msg: Float64Array, clue: number[], L: number): Float64Array | null {
    const NEG = -1e100;
    const k = clue.length;
    const wF = this.wF;
    const wE = this.wE;
    for (let i = 0; i < L; i++) {
      const m = msg[i] > 20 ? 20 : msg[i] < -20 ? -20 : msg[i];
      const q0 = 1 / (1 + Math.exp(-m));
      const q = q0 < 1e-6 ? 1e-6 : q0 > 1 - 1e-6 ? 1 - 1e-6 : q0;
      wF[i] = Math.log(q);
      wE[i] = Math.log(1 - q);
    }
    const PLF = this.PF;
    const PLE = this.PE;
    PLF[0] = 0;
    PLE[0] = 0;
    for (let i = 0; i < L; i++) {
      PLF[i + 1] = PLF[i] + wF[i];
      PLE[i + 1] = PLE[i] + wE[i];
    }
    const W1 = L + 1;
    const W2 = L + 2;
    const F = this.F;
    const B = this.B;
    const lse = (a: number, b: number): number => {
      if (a === NEG) return b;
      if (b === NEG) return a;
      const m = a > b ? a : b;
      return m + Math.log1p(Math.exp(-Math.abs(a - b)));
    };
    for (let t = 0; t < (k + 1) * W1; t++) F[t] = NEG;
    for (let t = 0; t < (k + 1) * W2; t++) B[t] = NEG;
    F[0] = 0;
    for (let i = 1; i <= L; i++) F[i] = F[i - 1] + wE[i - 1];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = F[base + i - 1] === NEG ? NEG : F[base + i - 1] + wE[i - 1];
        const s = i - len;
        if (s >= 0) {
          let t: number;
          if (j === 1) t = F[s] === NEG ? NEG : F[s] + (PLF[i] - PLF[s]);
          else t = s >= 1 && F[prev + s - 1] !== NEG ? F[prev + s - 1] + wE[s - 1] + (PLF[i] - PLF[s]) : NEG;
          v = lse(v, t);
        }
        F[base + i] = v;
      }
    }
    const Z = F[k * W1 + L];
    if (Z === NEG) return null;
    for (let i = 0; i <= L; i++) B[k * W2 + i] = PLE[L] - PLE[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = B[base + i + 1] === NEG ? NEG : wE[i] + B[base + i + 1];
        const e = i + len;
        if (e <= L) {
          let t: number;
          if (j === k - 1) t = PLF[e] - PLF[i] + (PLE[L] - PLE[e]);
          else t = e < L && B[next + e + 1] !== NEG ? PLF[e] - PLF[i] + wE[e] + B[next + e + 1] : NEG;
          v = lse(v, t);
        }
        B[base + i] = v;
      }
    }
    const post = this.post;
    for (let c = 0; c < L; c++) {
      let acc = NEG;
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        for (let s = c - len + 1; s <= c; s++) {
          if (s < 0 || s + len > L) continue;
          let left: number;
          if (j === 0) left = PLE[s];
          else if (s >= 1 && F[j * W1 + s - 1] !== NEG) left = F[j * W1 + s - 1] + wE[s - 1];
          else continue;
          const e = s + len;
          let right: number;
          if (j === k - 1) right = PLE[L] - PLE[e];
          else if (e < L && B[(j + 1) * W2 + e + 1] !== NEG) right = wE[e] + B[(j + 1) * W2 + e + 1];
          else continue;
          acc = lse(acc, left + (PLF[e] - PLF[s]) + right);
        }
      }
      let p = Math.exp(acc - Z);
      if (!(p >= 0)) p = 0;
      if (p > 1) p = 1;
      post[c] = p < 1e-9 ? 1e-9 : p > 1 - 1e-9 ? 1 - 1e-9 : p;
    }
    return post;
  }

  /**
   * Loopy belief propagation over the factor graph (cells are variables,
   * each row and column one factor): `sweeps` of row-then-column factor
   * updates, each factor's message damped by `damping` and clamped to
   * +-30 log-odds. Returns the per-cell filled probability. Fixed cells
   * (already settled by line solving) enter as +-30 messages. Agent 8: I
   * think damping 0.5 is the first attempt because it solves 3 of 4
   * practice large puzzles and 5 of 6 fresh large draws outright, 0.7 the
   * second because it takes one more fresh draw the first misses, and the
   * log-space factor the third because its different rounding takes a
   * different search path and solves i008; the attempts are cheap enough
   * that a portfolio beats any single tuning.
   */
  bpBeliefs(fast: boolean, sweeps: number, damping: number, fixed: Int8Array): Float64Array {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const N = W * H;
    const rMsg = this.rMsg;
    const cMsg = this.cMsg;
    rMsg.fill(0);
    cMsg.fill(0);
    const msg = new Float64Array(this.maxL);
    const belief = new Float64Array(N);
    const factor = fast
      ? (m: Float64Array, clue: number[], L: number): Float64Array | null => this.linePosteriorFast(m, clue, L)
      : (m: Float64Array, clue: number[], L: number): Float64Array | null => this.linePosteriorSlow(m, clue, L);
    for (let s = 0; s < sweeps; s++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          msg[x] = fixed[y * W + x] === FILLED ? 30 : fixed[y * W + x] === EMPTY ? -30 : cMsg[y * W + x];
        }
        const pr = factor(msg, rows[y], W);
        if (!pr) continue;
        for (let x = 0; x < W; x++) {
          const l = Math.log(pr[x] / (1 - pr[x]));
          let nm = l - msg[x];
          if (nm > 30) nm = 30;
          else if (nm < -30) nm = -30;
          const old = rMsg[y * W + x];
          rMsg[y * W + x] = damping * old + (1 - damping) * nm;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          msg[y] = fixed[y * W + x] === FILLED ? 30 : fixed[y * W + x] === EMPTY ? -30 : rMsg[y * W + x];
        }
        const pr = factor(msg, cols[x], H);
        if (!pr) continue;
        for (let y = 0; y < H; y++) {
          const l = Math.log(pr[y] / (1 - pr[y]));
          let nm = l - msg[y];
          if (nm > 30) nm = 30;
          else if (nm < -30) nm = -30;
          const old = cMsg[y * W + x];
          cMsg[y * W + x] = damping * old + (1 - damping) * nm;
        }
      }
    }
    for (let i = 0; i < N; i++) {
      const l = rMsg[i] + cMsg[i];
      const lc = l > 30 ? 30 : l < -30 ? -30 : l;
      belief[i] = 1 / (1 + Math.exp(-lc));
    }
    return belief;
  }

  /**
   * Depth-first search guided by BP beliefs: at each node the grid is
   * propagated, then the most confident unfixed cell (by |belief - 0.5|)
   * is branched on, belief's value first. Agent 8: I think this ordering
   * is the whole win because the first path it takes is right on ~99.8%
   * of confident cells, so a solved large puzzle costs hundreds of nodes
   * (383-1,830 measured) instead of the millions the old arbitrary
   * first-unknown order burned; wrong branches still die by propagation
   * and backtrack, so the search stays exact and complete within budget.
   */
  searchGuided(
    grid: Int8Array,
    budget: number,
    belief: Float64Array,
  ): { grid: Int8Array | null; work: number; nodes: number } {
    const { width: W, height: H } = this.puzzle;
    const N = W * H;
    const order = new Int32Array(N);
    for (let i = 0; i < N; i++) order[i] = i;
    const conf = new Float64Array(N);
    for (let i = 0; i < N; i++) conf[i] = Math.abs(belief[i] - 0.5);
    // Deterministic sort: confidence desc, then the lower index.
    const idx = Array.from(order);
    idx.sort((a, b) => conf[b] - conf[a] || a - b);
    for (let i = 0; i < N; i++) order[i] = idx[i];
    let work = 0;
    let nodes = 0;
    let out = false;
    let solution: Int8Array | null = null;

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
      let cell = -1;
      for (let i = 0; i < N; i++) {
        if (g[order[i]] === UNKNOWN) {
          cell = order[i];
          break;
        }
      }
      if (cell < 0) return;
      const first = belief[cell] > 0.5 ? FILLED : EMPTY;
      for (const v of [first, 3 - first]) {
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
// Agent 8: the large tier's BP-guided portfolio. One work unit is one line
// solve; a BP sweep costs about 180 units fast, 580 slow, by wall time, so
// the shared budget below bounds the wall as well as the counted work. One
// guided attempt gets 30,000 line solves: measured solves need 3,700-18,900,
// so the budget is headroom, not the typical cost. Rounds run across all
// unsolved large puzzles before the next round starts, so one stubborn
// puzzle cannot eat the budget before the others get their first attempt;
// the slow log-space factor runs second because its different rounding
// takes a different search path (it solves i008, which both fast attempts
// miss). Agent 8: I think skipping the old large-tier probe here is right
// because a probe pass moves about one cell on these puzzles for up to
// 40,000 work each, while the same work buys a whole guided attempt.
const SEARCH_BUDGET_LARGE_GUIDED = 30000;
const LARGE_WORK_BUDGET = 220000;
const BP_SWEEP_FAST_UNITS = 180;
const BP_SWEEP_SLOW_UNITS = 580;
const LARGE_ROUNDS = [
  { fast: true, damping: 0.5, sweeps: 40 },
  { fast: false, damping: 0.7, sweeps: 40 },
  { fast: true, damping: 0.7, sweeps: 40 },
];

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
interface LargeJob {
  id: string;
  puzzle: Puzzle;
  solver: Solver;
  grid: Int8Array;
  solved: boolean;
}
const largeJobs: LargeJob[] = [];
let largeWorkLeft = LARGE_WORK_BUDGET;
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  if (cells <= PROBE_MAX_CELLS) {
    const { grid } = solvePuzzle(puzzle);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  } else {
    // Agent 8: large puzzles go to the BP-guided portfolio, not the old
    // probe-and-search path: line solving settles ~2 cells here and the
    // old search burns its budget without finding a solution.
    const solver = new Solver(puzzle);
    const grid = new Int8Array(cells);
    const first = solver.lineSolve(grid, SEARCH_BUDGET_SMALL);
    largeWorkLeft -= first.work;
    largeJobs.push({ id, puzzle, solver, grid, solved: first.status === 'solved' });
  }
}
for (const round of LARGE_ROUNDS) {
  for (const job of largeJobs) {
    if (job.solved || largeWorkLeft <= 0) continue;
    const bpCost = round.sweeps * (round.fast ? BP_SWEEP_FAST_UNITS : BP_SWEEP_SLOW_UNITS);
    if (bpCost > largeWorkLeft) continue;
    const belief = job.solver.bpBeliefs(round.fast, round.sweeps, round.damping, job.grid);
    largeWorkLeft -= bpCost;
    const dfsBudget = Math.min(SEARCH_BUDGET_LARGE_GUIDED, largeWorkLeft);
    if (dfsBudget <= 0) continue;
    const sr = job.solver.searchGuided(job.grid.slice(), dfsBudget, belief);
    largeWorkLeft -= sr.work;
    if (sr.grid) {
      job.grid.set(sr.grid);
      job.solved = true;
    }
  }
}
for (const job of largeJobs) {
  mkdirSync(join(O, job.id), { recursive: true });
  writeFileSync(join(O, job.id, 'solution.txt'), gridText(job.puzzle, job.grid));
}
