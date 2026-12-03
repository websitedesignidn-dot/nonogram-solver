// Nonogram solver — original implementation.
// Strategy: exact per-line solving by forward/backward dynamic programming
// (a cell is forced when only one of filled/empty occurs in any placement
// consistent with the known cells), constraint propagation to a fixpoint,
// then depth-first search that branches on the full placements of the most
// constrained line (with single-cell probing as a fallback).
// The search budget is counted in deterministic work units (line solves),
// never in wall-clock time, so two executions write identical bytes.
//
// Usage: node main.ts  (reads MAKEFUN_INPUT_DIR, writes MAKEFUN_OUTPUT_DIR;
// defaults /input and /output). One run answers every instance i001..i010.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- constants
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budget, shared by the whole set (10 instances).
// One unit = one exact line solve. Tuned so the practice set finishes in
// well under the 60 s wall budget on 1 CPU with a wide safety margin.
const TOTAL_LINE_BUDGET = 1500000;
// Most placements a line may have before we stop enumerating it.
const PLACEMENT_CAP = 256;

// ---------------------------------------------------------------- line DP
// Scratch buffers, reused by every line solve (no allocation in the loop).
// Max line length 70, max block count 35 -> stride 40 is ample.
const F = new Uint8Array(71 * 40);
const G = new Uint8Array(71 * 40);
const PF = new Int32Array(72); // prefix sums of canFill
const FM = new Int32Array(72); // difference array for feasible block starts

let lineSolves = 0; // global deterministic work counter
let workLimit = TOTAL_LINE_BUDGET; // absolute cap for the current instance

/**
 * Exactly solve one line in place.
 * `cells` holds UNKNOWN/FILLED/EMPTY for the line, `clues` its block lengths
 * (empty array = the line must be all empty).
 * Returns 1 when at least one cell changed, 0 when nothing changed,
 * -1 when no placement is consistent with the known cells.
 */
function solveLine(cells: Uint8Array, n: number, clues: number[]): number {
  lineSolves++;
  const k = clues.length;
  const stride = 40;

  // Prefix sums of canFill for O(1) "this whole block fits" tests.
  PF[0] = 0;
  for (let i = 0; i < n; i++) PF[i + 1] = PF[i] + (cells[i] !== EMPTY ? 1 : 0);
  const blockFits = (s: number, len: number): boolean =>
    PF[s + len] - PF[s] === len;
  const canEmpty = (i: number): boolean => cells[i] !== FILLED;

  // F[i][j]: first j blocks fit inside the first i cells.
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) F[i * stride + j] = 0;
  }
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i * stride] = canEmpty(i - 1) && F[(i - 1) * stride] ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clues[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (canEmpty(i - 1) && F[(i - 1) * stride + j]) ok = 1;
      if (!ok && i >= len && blockFits(i - len, len)) {
        if (i - len === 0) {
          if (j === 1) ok = 1;
        } else if (canEmpty(i - len - 1) && F[(i - len - 1) * stride + (j - 1)]) {
          ok = 1;
        }
      }
      F[i * stride + j] = ok;
    }
  }
  if (!F[n * stride + k]) return -1;

  // G[i][j]: blocks j..k-1 fit inside cells [i..n).
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) G[i * stride + j] = 0;
  }
  G[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) G[i * stride + k] = canEmpty(i) && G[(i + 1) * stride + k] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clues[j]!;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (canEmpty(i) && G[(i + 1) * stride + j]) ok = 1;
      if (!ok && i + len <= n && blockFits(i, len)) {
        if (i + len === n) {
          if (j + 1 === k) ok = 1;
        } else if (canEmpty(i + len) && G[(i + len + 1) * stride + (j + 1)]) {
          ok = 1;
        }
      }
      G[i * stride + j] = ok;
    }
  }

  // For every cell, decide whether filled / empty can still occur.
  // canBeFilled via feasible block starts: a start (b, s) is feasible when
  // the block fits, the blocks before it fit before s and the blocks after
  // it fit after s + len; every cell it covers can then be filled.
  const fillMark = FM;
  for (let i = 0; i <= n; i++) fillMark[i] = 0;
  for (let b = 0; b < k; b++) {
    const len = clues[b]!;
    for (let s = 0; s + len <= n; s++) {
      if (!blockFits(s, len)) continue;
      const beforeOk = s === 0 ? b === 0 : (canEmpty(s - 1) && F[(s - 1) * stride + b]);
      if (!beforeOk) continue;
      const e = s + len;
      const afterOk = e === n ? b + 1 === k : (canEmpty(e) && G[(e + 1) * stride + (b + 1)]);
      if (!afterOk) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let running = 0;
  let changed = 0;
  for (let p = 0; p < n; p++) {
    running += fillMark[p];
    if (cells[p] !== UNKNOWN) continue;
    const canBeFilled = running > 0;
    // Can p be empty? Some split of the blocks around p.
    let canBeEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (F[p * stride + j] && G[(p + 1) * stride + j]) { canBeEmpty = true; break; }
    }
    if (!canBeEmpty && !canBeFilled) return -1;
    if (canBeFilled && !canBeEmpty) { cells[p] = FILLED; changed = 1; }
    else if (canBeEmpty && !canBeFilled) { cells[p] = EMPTY; changed = 1; }
  }
  return changed;
}

// ---------------------------------------------------------------- placements
// Enumerate every placement of a line's blocks that is consistent with the
// known cells (1 = filled, 0 = empty in each placement). Returns null when
// the count exceeds `cap` (the caller then falls back to cell branching).
function enumeratePlacements(
  cells: Uint8Array, n: number, clues: number[], cap: number,
): Uint8Array[] | null {
  const k = clues.length;
  // Prefix sums of known-filled cells, for O(1) gap checks.
  const fp = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) fp[i + 1] = fp[i] + (cells[i] === FILLED ? 1 : 0);
  const filledIn = (a: number, b: number): number => fp[b] - fp[a];
  // Minimum cells the blocks from b onward need (blocks + separators).
  const minNeed = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) minNeed[b] = minNeed[b + 1] + clues[b]! + (b + 1 < k ? 1 : 0);
  // Prefix sums of canFill for O(1) block-fit tests.
  const pf = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pf[i + 1] = pf[i] + (cells[i] !== EMPTY ? 1 : 0);
  const blockFits = (s: number, len: number): boolean => pf[s + len] - pf[s] === len;

  const out: Uint8Array[] = [];
  const cur = new Uint8Array(n);
  let overCap = false;

  const rec = (b: number, pos: number): void => {
    if (overCap) return;
    if (b === k) {
      // Nothing is left after the last block (pos can be n + 1 when the
      // last block ends exactly at the line's end).
      if (pos > n || filledIn(pos, n) === 0) {
        out.push(cur.slice());
        if (out.length >= cap) overCap = true;
      }
      return;
    }
    const len = clues[b]!;
    const lastStart = n - minNeed[b];
    for (let s = pos; s <= lastStart; s++) {
      // The gap [pos, s) stays empty: it must hold no known-filled cell.
      // Once it does, larger s only grows the gap, so stop.
      if (filledIn(pos, s) > 0) break;
      if (!blockFits(s, len)) continue;
      // The separator cell right after this block must stay empty; if it
      // is known filled, this start cannot work (a later start might still
      // cover that cell with this same block, so keep scanning).
      if (s + len < n && cells[s + len] === FILLED) continue;
      for (let i = 0; i < len; i++) cur[s + i] = 1;
      rec(b + 1, s + len + 1);
      for (let i = 0; i < len; i++) cur[s + i] = 0;
      if (overCap) return;
      // If this block's first cell is known filled, every later start leaves
      // it uncovered, so no later start can work either.
      if (cells[s] === FILLED) break;
    }
  };
  rec(0, 0);
  return overCap ? null : out;
}

// ---------------------------------------------------------------- puzzle
interface Puzzle {
  w: number;
  h: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [w, h] = lines[0]!.split(/\s+/).map(Number);
  const parseClue = (s: string): number[] => {
    const parts = s.split(/\s+/).map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < h!; r++) rowClues.push(parseClue(lines[1 + r]!));
  const colClues: number[][] = [];
  for (let c = 0; c < w!; c++) colClues.push(parseClue(lines[1 + h! + c]!));
  return { w: w!, h: h!, rowClues, colClues };
}

// ---------------------------------------------------------------- propagation
class Solver {
  w: number;
  h: number;
  rowClues: number[][];
  colClues: number[][];
  grid: Uint8Array; // row-major, UNKNOWN/FILLED/EMPTY
  rowBuf: Uint8Array;
  colBuf: Uint8Array;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    this.rowClues = p.rowClues;
    this.colClues = p.colClues;
    this.grid = new Uint8Array(p.w * p.h);
    this.rowBuf = new Uint8Array(p.w);
    this.colBuf = new Uint8Array(p.h);
  }

  clone(): Solver {
    const s = new Solver(
      { w: this.w, h: this.h, rowClues: this.rowClues, colClues: this.colClues },
    );
    s.grid.set(this.grid);
    return s;
  }

  // Propagate dirty lines until a fixpoint. `seedRows`/`seedCols` are the
  // lines to start from (all of them when both are empty). Returns false on
  // contradiction, true when the grid is consistent (maybe incomplete, or
  // when the global work budget ran out).
  propagate(seedRows: number[], seedCols: number[]): boolean {
    const rowDirty = new Uint8Array(this.h);
    const colDirty = new Uint8Array(this.w);
    const rowStack: number[] = [];
    const colStack: number[] = [];
    const pushRow = (r: number) => { if (!rowDirty[r]) { rowDirty[r] = 1; rowStack.push(r); } };
    const pushCol = (c: number) => { if (!colDirty[c]) { colDirty[c] = 1; colStack.push(c); } };
    if (seedRows.length === 0 && seedCols.length === 0) {
      for (let r = 0; r < this.h; r++) pushRow(r);
      for (let c = 0; c < this.w; c++) pushCol(c);
    } else {
      for (const r of seedRows) pushRow(r);
      for (const c of seedCols) pushCol(c);
    }
    while (rowStack.length > 0 || colStack.length > 0) {
      while (rowStack.length > 0) {
        if (lineSolves >= workLimit) return true;
        const r = rowStack.pop()!;
        rowDirty[r] = 0;
        for (let c = 0; c < this.w; c++) this.rowBuf[c] = this.grid[r * this.w + c];
        const res = solveLine(this.rowBuf, this.w, this.rowClues[r]!);
        if (res < 0) return false;
        if (res > 0) {
          for (let c = 0; c < this.w; c++) {
            if (this.rowBuf[c] !== this.grid[r * this.w + c]) {
              this.grid[r * this.w + c] = this.rowBuf[c];
              pushCol(c);
            }
          }
        }
      }
      while (colStack.length > 0) {
        if (lineSolves >= workLimit) return true;
        const c = colStack.pop()!;
        colDirty[c] = 0;
        for (let r = 0; r < this.h; r++) this.colBuf[r] = this.grid[r * this.w + c];
        const res = solveLine(this.colBuf, this.h, this.colClues[c]!);
        if (res < 0) return false;
        if (res > 0) {
          for (let r = 0; r < this.h; r++) {
            if (this.colBuf[r] !== this.grid[r * this.w + c]) {
              this.grid[r * this.w + c] = this.colBuf[r];
              pushRow(r);
            }
          }
        }
      }
    }
    return true;
  }

  unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  isSolved(): boolean {
    return this.unknownCount() === 0;
  }

  // Lines with unknown cells, most constrained first.
  candidateLines(): { isRow: boolean; index: number; unknowns: number }[] {
    const out: { isRow: boolean; index: number; unknowns: number }[] = [];
    for (let r = 0; r < this.h; r++) {
      let u = 0;
      for (let c = 0; c < this.w; c++) if (this.grid[r * this.w + c] === UNKNOWN) u++;
      if (u > 0) out.push({ isRow: true, index: r, unknowns: u });
    }
    for (let c = 0; c < this.w; c++) {
      let u = 0;
      for (let r = 0; r < this.h; r++) if (this.grid[r * this.w + c] === UNKNOWN) u++;
      if (u > 0) out.push({ isRow: false, index: c, unknowns: u });
    }
    out.sort((a, b) => a.unknowns - b.unknowns);
    return out;
  }

  lineCells(isRow: boolean, index: number, buf: Uint8Array): void {
    if (isRow) {
      for (let c = 0; c < this.w; c++) buf[c] = this.grid[index * this.w + c];
    } else {
      for (let r = 0; r < this.h; r++) buf[r] = this.grid[r * this.w + index];
    }
  }

  applyPlacement(isRow: boolean, index: number, pl: Uint8Array): void {
    if (isRow) {
      for (let c = 0; c < this.w; c++) this.grid[index * this.w + c] = pl[c] ? FILLED : EMPTY;
    } else {
      for (let r = 0; r < this.h; r++) this.grid[r * this.w + index] = pl[r] ? FILLED : EMPTY;
    }
  }

  // Try both values of one cell in trial copies and propagate.
  // Returns 'filled' | 'empty' | 'both' | 'neither'.
  probeCell(pos: number): string {
    let filledOk = false;
    let emptyOk = false;
    const r = Math.floor(pos / this.w);
    const c = pos % this.w;
    {
      const t = this.clone();
      t.grid[pos] = FILLED;
      if (t.propagate([r], [c])) filledOk = true;
    }
    {
      const t = this.clone();
      t.grid[pos] = EMPTY;
      if (t.propagate([r], [c])) emptyOk = true;
    }
    if (filledOk && emptyOk) return 'both';
    if (filledOk) return 'filled';
    if (emptyOk) return 'empty';
    return 'neither';
  }
}

// ---------------------------------------------------------------- probing
// Full probing (pbnsolve-style): try both values of every unknown cell; a
// value whose trial propagation contradicts is impossible, so the other
// value is forced. Rounds repeat until nothing more is forced. Sound: a
// forced cell follows from a genuine contradiction, never from a guess.
// Stops early when a round forces few cells (diminishing returns) or when
// the probing work budget for this instance runs out. Returns the number
// of cells forced (and whether the puzzle ended up solved) via `out`.
function probePhase(s: Solver, out: { solved: boolean; forced: number }): void {
  out.solved = false;
  out.forced = 0;
  for (let round = 0; round < 40; round++) {
    if (lineSolves >= workLimit) return;
    if (s.isSolved()) { out.solved = true; return; }
    let forced = 0;
    for (let pos = 0; pos < s.grid.length; pos++) {
      if (lineSolves >= workLimit) break;
      if (s.grid[pos] !== UNKNOWN) continue;
      const v = s.probeCell(pos);
      if (v === 'neither') return; // inconsistent partial grid
      if (v === 'both') continue;
      s.grid[pos] = v === 'filled' ? FILLED : EMPTY;
      forced++;
    }
    out.forced += forced;
    if (!s.propagate([], [])) return;
    if (s.isSolved()) { out.solved = true; return; }
    if (forced === 0) return;
    if (round >= 1 && forced < 30) return; // diminishing returns
  }
  out.solved = s.isSolved();
}

// ---------------------------------------------------------------- search
// Depth-first search. At each node: propagate, then branch on the full
// placements of the most constrained line (fewest placements wins); when a
// line has too many placements, fall back to probing its unknown cells and
// then to branching on a single cell.
function search(s: Solver, depth: number): Solver | null {
  if (!s.propagate([], [])) return null;
  if (lineSolves >= workLimit) return null;
  if (s.isSolved()) return s;
  if (depth > 600) return null;

  const lines = s.candidateLines();
  if (lines.length === 0) return s;

  // Try placement branching on the most constrained few lines.
  const buf = new Uint8Array(70);
  let best: {
    line: { isRow: boolean; index: number; unknowns: number };
    placements: Uint8Array[];
  } | null = null;
  const tried = Math.min(6, lines.length);
  for (let i = 0; i < tried; i++) {
    const line = lines[i]!;
    if (line.unknowns > 24) break;
    s.lineCells(line.isRow, line.index, buf);
    const clues = line.isRow ? s.rowClues[line.index]! : s.colClues[line.index]!;
    const n = line.isRow ? s.w : s.h;
    const placements = enumeratePlacements(buf, n, clues, PLACEMENT_CAP);
    if (placements === null) continue;
    if (placements.length <= 1) continue; // propagation would have fixed it
    if (!best || placements.length < best.placements.length) {
      best = { line, placements };
      if (placements.length === 2) break;
    }
  }
  if (best) {
    const { line, placements } = best;
    for (const pl of placements) {
      const t = s.clone();
      t.applyPlacement(line.isRow, line.index, pl);
      const found = search(t, depth + 1);
      if (found) return found;
      if (lineSolves >= workLimit) return null;
    }
    return null;
  }

  // Fallback: probe the unknown cells of the most constrained line.
  const line = lines[0]!;
  const cells: number[] = [];
  if (line.isRow) {
    for (let c = 0; c < s.w; c++) {
      const p = line.index * s.w + c;
      if (s.grid[p] === UNKNOWN) cells.push(p);
    }
  } else {
    for (let r = 0; r < s.h; r++) {
      const p = r * s.w + line.index;
      if (s.grid[p] === UNKNOWN) cells.push(p);
    }
  }
  for (const pos of cells) {
    const verdict = s.probeCell(pos);
    if (verdict === 'neither') return null;
    if (verdict === 'both') continue;
    s.grid[pos] = verdict === 'filled' ? FILLED : EMPTY;
    // A forced cell restarts the node (re-propagate, re-pick the line).
    return search(s, depth);
  }

  // Nothing forced: branch on the first unknown cell of that line.
  const pos = cells[0]!;
  for (const value of [FILLED, EMPTY]) {
    const t = s.clone();
    t.grid[pos] = value;
    const found = search(t, depth + 1);
    if (found) return found;
    if (lineSolves >= workLimit) return null;
  }
  return null;
}

// ---------------------------------------------------------------- main
function solvePuzzle(p: Puzzle, budget: number): Uint8Array {
  const startSolves = lineSolves;
  const s = new Solver(p);
  // Phase 1: full probing (cheap when it stalls, decisive when it cascades).
  // Small puzzles solve by search alone, so probing runs only on big ones.
  // Probing gets most of the instance budget, capped at 180k line solves,
  // but always leaves at least 30k for the search phase.
  const bigEnough = p.w * p.h > 1200;
  const probeBudget = bigEnough ? Math.min(180000, Math.max(0, budget - 30000)) : 0;
  workLimit = startSolves + probeBudget;
  const probeOut = { solved: false, forced: 0 };
  if (probeBudget > 0) probePhase(s, probeOut);
  // Phase 2: depth-first search with what is left. When probing left most
  // cells unknown, the instance resists inference, so cap the search
  // instead of burning the whole budget on a tree that does not close.
  const used = lineSolves - startSolves;
  let dfsBudget = budget - used;
  if (!probeOut.solved && s.unknownCount() > 400) {
    dfsBudget = Math.min(dfsBudget, 60000);
  }
  workLimit = lineSolves + Math.max(0, dfsBudget);
  const found = probeOut.solved ? s : search(s, 0);
  const grid = found ? found.grid : s.grid;
  // Any cell still unknown becomes empty so the answer is always complete
  // and in the stated format (it simply will not score for that instance).
  const out = new Uint8Array(grid.length);
  for (let i = 0; i < grid.length; i++) out[i] = grid[i] === FILLED ? FILLED : EMPTY;
  return out;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort().filter((id) => id.startsWith('i'));
  let remaining = TOTAL_LINE_BUDGET;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i]!;
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const instancesLeft = ids.length - i;
    // Fair share of what is left, scaled by cell count relative to a 45x45
    // puzzle so the big instances get the budget they need.
    const cells = puzzle.w * puzzle.h;
    const share = Math.floor(remaining / instancesLeft);
    const scaled = Math.floor(share * Math.min(3, Math.max(0.5, cells / 2025)));
    const budget = Math.max(20000, Math.min(remaining, scaled));
    const before = lineSolves;
    const grid = solvePuzzle(puzzle, budget);
    const used = lineSolves - before;
    remaining -= used;
    if (remaining < 0) remaining = 0;
    const lines: string[] = [];
    for (let r = 0; r < puzzle.h; r++) {
      let line = '';
      for (let c = 0; c < puzzle.w; c++) line += grid[r * puzzle.w + c] === FILLED ? '#' : '.';
      lines.push(line);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
