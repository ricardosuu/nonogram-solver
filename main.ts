// Nonogram solver: exact DP line solving + probing + backtracking.
// Deterministic: every budget is counted in work (search nodes, trial line
// solves), never wall-clock time. No randomness, no clock reads, no
// environment-dependent branching.
//
// Why probing: on the large random puzzles of this contest, line solving
// alone leaves ~99% of the cells unknown, so plain propagation plus
// branching wanders. Probing is much stronger: for an unknown cell, try it
// filled and empty, propagate each trial, and keep whatever both trials
// agree on (plus the forced value when one trial contradicts). Probing runs
// to a fixpoint, and the search branches on the first unknown cell of the
// line with the fewest unknowns, filled first. Trials propagate
// incrementally: only the probed cell's row and column are seeded, and the
// cascade follows only lines that gain a cell, so a trial costs a few line
// solves instead of a full re-solve.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w: w!, h: h!,
    rows: lines.slice(1, 1 + h!).map(clue),
    cols: lines.slice(1 + h!, 1 + h! + w!).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Solver state: preallocated scratch buffers reused by every DP call.
// ---------------------------------------------------------------------------
class Solver {
  p: Puzzle;
  maxN: number;
  maxM: number;
  // Flat (maxM+1) x (maxN+1) boolean tables, stride = maxN+1.
  A: Uint8Array;
  B: Uint8Array;
  Ac: Float64Array;
  Bc: Float64Array;
  known: Int8Array;
  forced: Int8Array;
  prefEmpty: Int32Array;
  frac: Float64Array;
  diff: Float64Array;
  queue: Int32Array;
  inQ: Uint8Array;
  trialDr: Uint8Array;
  trialDc: Uint8Array;
  lastUnknown = 0;
  nodes = 0;
  nodeLimit = 0;
  // Work budget: counts line solves spent inside probing trials, shared by
  // the whole puzzle, so probing can never eat the wall on its own.
  trialWork = 0;
  trialLimit = 0;

  constructor(p: Puzzle) {
    this.p = p;
    this.maxN = Math.max(p.w, p.h);
    let mm = 0;
    for (const c of p.rows) mm = Math.max(mm, c.length);
    for (const c of p.cols) mm = Math.max(mm, c.length);
    this.maxM = mm;
    const sz = (mm + 1) * (this.maxN + 1);
    this.A = new Uint8Array(sz);
    this.B = new Uint8Array(sz);
    this.Ac = new Float64Array(sz);
    this.Bc = new Float64Array(sz);
    this.known = new Int8Array(this.maxN);
    this.forced = new Int8Array(this.maxN);
    this.prefEmpty = new Int32Array(this.maxN + 1);
    this.frac = new Float64Array(this.maxN);
    this.diff = new Float64Array(this.maxN + 1);
    this.queue = new Int32Array(p.w * p.h + p.w + p.h + 16);
    this.inQ = new Uint8Array(p.w + p.h);
    this.trialDr = new Uint8Array(p.h);
    this.trialDc = new Uint8Array(p.w);
  }

  // Prefix sums of known==EMPTY over known[0..n); block [s,e) is placeable
  // iff prefEmpty[e] - prefEmpty[s] === 0.
  private buildPref(n: number): void {
    const pe = this.prefEmpty;
    pe[0] = 0;
    for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (this.known[i] === EMPTY ? 1 : 0);
  }

  private blockOk(s: number, e: number): boolean {
    return this.prefEmpty[e] - this.prefEmpty[s] === 0;
  }

  // Exact line solve. known[0..n) in this.known. Writes forced cells into
  // this.forced. Returns -1 on contradiction, else 0.
  lineSolve(clue: number[], n: number): number {
    const m = clue.length;
    const A = this.A; const B = this.B; const known = this.known;
    const W = this.maxN + 1;
    this.buildPref(n);
    for (let k = 0; k <= m; k++) { A[k * W] = k === 0 ? 1 : 0; B[k * W + n] = 0; }
    A[0] = 1;
    for (let i = 1; i <= n; i++) A[i] = (A[i - 1] && known[i - 1] !== FILLED) ? 1 : 0;
    for (let k = 1; k <= m; k++) {
      const L = clue[k - 1]!;
      const base = k * W; const prev = (k - 1) * W;
      for (let i = 1; i <= n; i++) {
        let ok = 0;
        if (known[i - 1] !== FILLED && A[base + i - 1]) ok = 1;
        if (i >= L) {
          const s = i - L;
          if (this.blockOk(s, i)) {
            if (s === 0) { if (k === 1) ok = 1; }
            else if (known[s - 1] !== FILLED && A[prev + s - 1]) ok = 1;
          }
        }
        A[base + i] = ok;
      }
    }
    if (!A[m * W + n]) return -1;
    B[m * W + n] = 1;
    for (let i = n - 1; i >= 0; i--) B[m * W + i] = (B[m * W + i + 1] && known[i] !== FILLED) ? 1 : 0;
    for (let k = m - 1; k >= 0; k--) {
      const L = clue[k]!;
      const base = k * W; const next = (k + 1) * W;
      for (let i = n - 1; i >= 0; i--) {
        let ok = 0;
        if (known[i] !== FILLED && B[base + i + 1]) ok = 1;
        if (i + L <= n) {
          const e = i + L;
          if (this.blockOk(i, e)) {
            if (e === n) { if (k + 1 === m) ok = 1; }
            else if (known[e] !== FILLED && B[next + e + 1]) ok = 1;
          }
        }
        B[base + i] = ok;
      }
    }
    const forced = this.forced;
    // canEmpty[j]: some split of the blocks leaves cell j empty. (The
    // prefix/suffix tables exclude cell j itself; a known filled cell can
    // never be empty.)
    const canEmptyArr = this.diff;
    for (let j = 0; j <= n; j++) canEmptyArr[j] = 0;
    for (let j = 0; j < n; j++) {
      let canEmpty = 0;
      for (let k = 0; k <= m; k++) if (A[k * W + j] && B[k * W + j + 1]) { canEmpty = 1; break; }
      if (known[j] === FILLED) canEmpty = 0;
      canEmptyArr[j] = canEmpty;
    }
    // canFill via range marking: for every viable placement of block k at
    // start s, all cells it covers can be filled. One O(blocks x length)
    // pass instead of a per-cell scan over covering placements.
    const fillMark = this.frac;
    for (let j = 0; j <= n; j++) fillMark[j] = 0;
    for (let k = 0; k < m; k++) {
      const L = clue[k]!;
      for (let s = 0; s + L <= n; s++) {
        if (!this.blockOk(s, s + L)) continue;
        const preOk = s === 0 ? k === 0 : (known[s - 1] !== FILLED && A[k * W + s - 1]);
        if (!preOk) continue;
        const e = s + L;
        const sufOk = e === n ? k + 1 === m : (known[e] !== FILLED && B[(k + 1) * W + e + 1]);
        if (!sufOk) continue;
        fillMark[s] += 1;
        fillMark[e] -= 1;
      }
    }
    let run = 0;
    for (let j = 0; j < n; j++) {
      run += fillMark[j];
      const canFill = run > 0;
      const canEmpty = canEmptyArr[j] === 1;
      if (!canEmpty && !canFill) return -1;
      forced[j] = canFill ? (canEmpty ? UNKNOWN : FILLED) : EMPTY;
    }
    return 0;
  }

  // Per-cell fill fraction over all placements consistent with known[0..n),
  // written into this.frac. Exact counting in Float64 (counts can be huge;
  // relative precision is what the fractions need). A placement's weight is
  // added to every cell its blocks cover via a difference array, so the
  // whole computation is O(blocks x length).
  fillFractions(clue: number[], n: number): void {
    const m = clue.length;
    const Ac = this.Ac; const Bc = this.Bc; const known = this.known;
    const W = this.maxN + 1;
    this.buildPref(n);
    Ac[0] = 1;
    for (let i = 1; i <= n; i++) Ac[i] = known[i - 1] !== FILLED ? Ac[i - 1] : 0;
    for (let k = 1; k <= m; k++) {
      const L = clue[k - 1]!;
      const base = k * W; const prev = (k - 1) * W;
      Ac[base] = 0;
      for (let i = 1; i <= n; i++) {
        let v = known[i - 1] !== FILLED ? Ac[base + i - 1] : 0;
        if (i >= L) {
          const s = i - L;
          if (this.blockOk(s, i)) {
            if (s === 0) { if (k === 1) v += 1; }
            else if (known[s - 1] !== FILLED) v += Ac[prev + s - 1];
          }
        }
        Ac[base + i] = v;
      }
    }
    Bc[m * W + n] = 1;
    for (let i = n - 1; i >= 0; i--) Bc[m * W + i] = known[i] !== FILLED ? Bc[m * W + i + 1] : 0;
    for (let k = m - 1; k >= 0; k--) {
      const L = clue[k]!;
      const base = k * W; const next = (k + 1) * W;
      Bc[base + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = known[i] !== FILLED ? Bc[base + i + 1] : 0;
        if (i + L <= n) {
          const e = i + L;
          if (this.blockOk(i, e)) {
            if (e === n) { if (k + 1 === m) v += 1; }
            else if (known[e] !== FILLED) v += Bc[next + e + 1];
          }
        }
        Bc[base + i] = v;
      }
    }
    const total = Ac[m * W + n];
    const frac = this.frac;
    const diff = this.diff;
    for (let j = 0; j <= n; j++) diff[j] = 0;
    if (total > 0) {
      for (let k = 0; k < m; k++) {
        const L = clue[k]!;
        const preBase = k * W; const sufBase = (k + 1) * W;
        for (let s = 0; s + L <= n; s++) {
          if (!this.blockOk(s, s + L)) continue;
          const pre = s === 0 ? (k === 0 ? 1 : 0) : (known[s - 1] !== FILLED ? Ac[preBase + s - 1] : 0);
          if (!pre) continue;
          const e = s + L;
          const suf = e === n ? (k + 1 === m ? 1 : 0) : (known[e] !== FILLED ? Bc[sufBase + e + 1] : 0);
          if (!suf) continue;
          const ways = pre * suf;
          diff[s] += ways;
          diff[e] -= ways;
        }
      }
    }
    let run = 0;
    for (let j = 0; j < n; j++) {
      run += diff[j];
      if (known[j] === FILLED) frac[j] = 1;
      else if (known[j] === EMPTY) frac[j] = 0;
      else frac[j] = total > 0 ? Math.min(1, Math.max(0, run / total)) : 0.5;
    }
  }

  // Unknown cells of grid ordered by combined row+column fill confidence
  // (belief-propagation log-odds), most confident first, ties by index.
  // Each entry is {cell, value} with value the more likely value (1/0).
  bpOrder(g: Int8Array): { cell: number; value: number }[] {
    const { w, h } = this.p;
    const rowF = new Float64Array(w * h);
    const colF = new Float64Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) this.known[x] = g[y * w + x]!;
      this.fillFractions(this.p.rows[y]!, w);
      for (let x = 0; x < w; x++) rowF[y * w + x] = this.frac[x]!;
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) this.known[y] = g[y * w + x]!;
      this.fillFractions(this.p.cols[x]!, h);
      for (let y = 0; y < h; y++) colF[y * w + x] = this.frac[y]!;
    }
    const out: { cell: number; value: number; conf: number }[] = [];
    for (let i = 0; i < w * h; i++) {
      if (g[i] !== UNKNOWN) continue;
      const pr = Math.min(0.999999, Math.max(0.000001, rowF[i]!));
      const pc = Math.min(0.999999, Math.max(0.000001, colF[i]!));
      const lo = Math.log(pr / (1 - pr)) + Math.log(pc / (1 - pc));
      const pp = 1 / (1 + Math.exp(-lo));
      out.push({ cell: i, value: pp >= 0.5 ? FILLED : EMPTY, conf: Math.max(pp, 1 - pp) });
    }
    out.sort((a, b) => b.conf - a.conf || a.cell - b.cell);
    return out;
  }

  // Propagate line solving to a fixpoint, starting from the given dirty
  // lines (null = all lines). Mutates grid. unknown0 is the count of unknown
  // cells in grid on entry; the count on exit lands in this.lastUnknown.
  // Returns -1 contradiction, 0 ok (unsolved), 1 fully solved. Counts line
  // solves into trialWork when `counted` is set (probing trials).
  propagate(grid: Int8Array, dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null, counted: boolean, unknown0: number): number {
    const { w, h } = this.p;
    const total = h + w;
    const queue = this.queue;
    const inQ = this.inQ;
    inQ.fill(0);
    let qh = 0; let qt = 0;
    const seed = (id: number): void => {
      if (!inQ[id]) { queue[qt++] = id; inQ[id] = 1; }
    };
    if (dirtyRows === null) {
      for (let i = 0; i < total; i++) seed(i);
    } else {
      for (let y = 0; y < h; y++) if (dirtyRows[y]) seed(y);
      for (let x = 0; x < w; x++) if (dirtyCols[x]) seed(h + x);
    }
    let unknown = unknown0;
    while (qh < qt) {
      const id = queue[qh++]!;
      inQ[id] = 0;
      const isRow = id < h;
      const clue = isRow ? this.p.rows[id]! : this.p.cols[id - h]!;
      const n = isRow ? w : h;
      const off = isRow ? id * w : id - h;
      for (let j = 0; j < n; j++) this.known[j] = isRow ? grid[off + j]! : grid[j * w + off]!;
      if (counted) this.trialWork++;
      if (this.lineSolve(clue, n) < 0) { this.lastUnknown = unknown; return -1; }
      for (let j = 0; j < n; j++) {
        const f = this.forced[j]!;
        if (f === UNKNOWN) continue;
        const idx = isRow ? off + j : j * w + off;
        if (grid[idx] === UNKNOWN) {
          grid[idx] = f;
          unknown--;
          seed(isRow ? h + j : j);
        } else if (grid[idx] !== f) { this.lastUnknown = unknown; return -1; }
      }
    }
    this.lastUnknown = unknown;
    return unknown === 0 ? 1 : 0;
  }

  // Count unknown cells of a grid (one scan; callers keep the count after).
  private countUnknown(grid: Int8Array): number {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
    return u;
  }

  // Trial: set one cell and propagate incrementally from its row/col.
  // Returns the trial grid, its status (-1/0/1) and its unknown count.
  private trial(grid: Int8Array, cell: number, value: number, unknown0: number): { g: Int8Array; st: number; unk: number } {
    const { w, h } = this.p;
    const g = grid.slice();
    g[cell] = value;
    const dr = this.trialDr;
    const dc = this.trialDc;
    dr.fill(0);
    dc.fill(0);
    dr[(cell / w) | 0] = 1;
    dc[cell % w] = 1;
    const st = this.propagate(g, dr, dc, true, unknown0 - 1);
    return { g, st, unk: this.lastUnknown };
  }

  // Probing to a fixpoint, in place. `order` lists the cells to probe, in
  // order (null = every unknown cell, index order); `maxPasses` caps
  // fixpoint passes. `seedCell` (>= 0) seeds the initial propagation with
  // only that cell's row and column -- the caller guarantees the rest of
  // the grid is already at a fixpoint. Returns the status of grid:
  // -1 contradiction, 0 stuck, 1 solved.
  probe(grid: Int8Array, order: number[] | null, maxPasses: number, seedCell: number): number {
    const { w, h } = this.p;
    let unknown = this.countUnknown(grid);
    let st: number;
    if (seedCell >= 0) {
      const dr = new Uint8Array(h);
      const dc = new Uint8Array(w);
      dr[(seedCell / w) | 0] = 1;
      dc[seedCell % w] = 1;
      st = this.propagate(grid, dr, dc, false, unknown);
    } else {
      st = this.propagate(grid, null, null, false, unknown);
    }
    unknown = this.lastUnknown;
    if (st !== 0) return st;
    const n = w * h;
    const changedRows = new Uint8Array(h);
    const changedCols = new Uint8Array(w);
    for (let pass = 0; pass < maxPasses; pass++) {
      let moved = false;
      if (this.trialWork >= this.trialLimit) return 0;
      const cells: number[] = [];
      if (order !== null) {
        for (const c of order) if (grid[c] === UNKNOWN) cells.push(c);
      } else {
        for (let c = 0; c < n; c++) if (grid[c] === UNKNOWN) cells.push(c);
      }
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.trialWork >= this.trialLimit) return 0;
        const a = this.trial(grid, cell, FILLED, unknown);
        if (a.st === 1) { grid.set(a.g); return 1; }
        const b = this.trial(grid, cell, EMPTY, unknown);
        if (b.st === 1 && a.st === -1) { grid.set(b.g); return 1; }
        if (a.st === -1 && b.st === -1) return -1;
        let changed = false;
        if (a.st === -1) { grid.set(b.g); unknown = b.unk; changed = true; }
        else if (b.st === -1) { grid.set(a.g); unknown = a.unk; changed = true; }
        else {
          // Both trials agree on some cells: keep the agreement.
          changedRows.fill(0);
          changedCols.fill(0);
          for (let i = 0; i < n; i++) {
            if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
              grid[i] = a.g[i];
              unknown--;
              changed = true;
              changedRows[(i / w) | 0] = 1;
              changedCols[i % w] = 1;
            }
          }
          if (changed) {
            // Incremental propagation from the changed cells' lines only.
            st = this.propagate(grid, changedRows, changedCols, false, unknown);
            unknown = this.lastUnknown;
            if (st !== 0) return st;
          }
        }
        if (changed) moved = true;
      }
      if (!moved) break;
    }
    return 0;
  }

  // Depth-first search, one cell at a time: at each node, order the unknown
  // cells by combined row+column confidence, probe the most confident ones
  // (a bounded pass that both forces cells and catches bad branches early),
  // then branch on the most confident remaining cell, most likely value
  // first. Single-cell moves keep the confidence order fresh -- batch
  // moves go stale and almost always contain an error the search then has
  // to backtrack out of. Probing is the search's strength, so it runs at
  // every node, but only over the most confident cells: those are the ones
  // the search is about to commit to, so verifying them prevents wrong
  // branches where it matters.
  search(grid: Int8Array, depth: number, seedCell: number): Int8Array | null {
    if (this.nodes >= this.nodeLimit) return null;
    this.nodes++;
    const g = grid.slice();
    const order = this.bpOrder(g);
    let st: number;
    const area = this.p.w * this.p.h;
    if (depth === 0) {
      // Full probing at the root pays for itself on small and medium
      // puzzles (it settles much of the grid there); on large puzzles it
      // barely moves anything, so it is capped.
      const cells = area <= 2500 ? order.length : Math.min(400, order.length);
      st = this.probe(g, order.slice(0, cells).map((e) => e.cell), area <= 2500 ? 2 : 1, seedCell);
    } else {
      st = this.probe(g, order.slice(0, Math.min(60, order.length)).map((e) => e.cell), 1, seedCell);
    }
    if (st < 0) return null;
    if (st === 1) return g;
    if (this.nodes >= this.nodeLimit) return null;
    let top: { cell: number; value: number } | null = null;
    for (const e of order) {
      if (g[e.cell] === UNKNOWN) { top = e; break; }
    }
    if (top === null) return null;
    for (const v of [top.value, 1 - top.value]) {
      const child = g.slice();
      child[top.cell] = v;
      const r = this.search(child, depth + 1, top.cell);
      if (r) return r;
      if (this.nodes >= this.nodeLimit) return null;
    }
    return null;
  }

  solve(): Int8Array {
    const { w, h } = this.p;
    const grid = new Int8Array(w * h).fill(UNKNOWN);
    // Work budgets scale with puzzle area; the trial budget is shared across
    // all probing in this puzzle. They bound the wall time by work, never by
    // the clock, so two runs produce identical output. Calibrated so the
    // whole 10-puzzle set finishes in about 15 seconds on this machine,
    // leaving headroom against the 60 second wall on a slower grader:
    // small and medium puzzles get generous budgets (they actually solve),
    // large ones a bounded shot (they almost never solve with this search,
    // so the time is better spent not burning the whole wall on them).
    if (w * h <= 2500) {
      this.nodeLimit = 200 + Math.floor((w * h) / 4);
      this.trialLimit = 30000 + 50 * w * h;
    } else {
      this.nodeLimit = 100 + Math.floor((w * h) / 20);
      this.trialLimit = 15000 + 6 * w * h;
    }
    this.nodes = 0;
    this.trialWork = 0;
    const solved = this.search(grid, 0, -1);
    if (solved) return solved;
    const g = grid.slice();
    this.propagate(g, null, null, false, this.countUnknown(g));
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) g[i] = EMPTY;
    return g;
  }
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const grid = new Solver(p).solve();
    const rows: string[] = [];
    for (let y = 0; y < p.h; y++) {
      let s = '';
      for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === FILLED ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
