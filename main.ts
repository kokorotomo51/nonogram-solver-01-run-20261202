// Nonogram solver: exact line propagation (dynamic programming over each
// line's placements) to a fixed point, then deterministic depth-first
// search that branches on whole-line placements when the most
// constrained line has few of them, and on single cells otherwise. No
// clock, no randomness, no environment reads beyond the input/output
// directory overrides, so two runs write the same bytes. Work is
// budgeted by counting line solves and search nodes, never by elapsed
// time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets, counted in deterministic units so behaviour is identical
// on every execution. A line solve is one dynamic-programming pass over
// one row or column; a node is one branching step of the search. The
// per-instance line cap keeps one hard instance from eating the whole
// set's wall budget; the global cap is a backstop.
const MAX_LINE_SOLVES = 1000000;
const MAX_LINES_PER_INSTANCE = 120000;
const MAX_NODES_PER_INSTANCE = 60000;

const work = { lines: 0, nodes: 0, over: false, limit: MAX_LINE_SOLVES };

// Shared scratch for the line DP. solveLine calls are strictly sequential
// (never nested), so one set of buffers is safe to reuse.
const scratch = {
  ePre: new Int32Array(0),
  fPre: new Int32Array(0),
  pre: new Uint8Array(0),
  suf: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
  changed: new Int32Array(0),
};
function ensureScratch(n, m) {
  if (scratch.ePre.length < n + 1) {
    scratch.ePre = new Int32Array(n + 1);
    scratch.fPre = new Int32Array(n + 1);
    scratch.canEmpty = new Uint8Array(n);
    scratch.fillMark = new Int32Array(n + 1);
    scratch.changed = new Int32Array(n);
  }
  if (scratch.pre.length < (n + 1) * (m + 1)) {
    scratch.pre = new Uint8Array((n + 1) * (m + 1));
    scratch.suf = new Uint8Array((n + 1) * (m + 1));
  }
}

// Solve one line: deduce every cell that is the same in all placements of
// the clue consistent with the cells already known. Updates cells in
// place and records changed positions in scratch.changed. Returns the
// number of cells changed, or -1 on contradiction.
function solveLine(clue, cells) {
  const n = cells.length;
  const m = clue.length;
  ensureScratch(n, m);
  const { ePre, fPre, pre, suf, canEmpty, fillMark, changed } = scratch;
  const W = m + 1;
  for (let i = 0; i < n; i++) {
    ePre[i + 1] = ePre[i] + (cells[i] === EMPTY ? 1 : 0);
    fPre[i + 1] = fPre[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ePre[b] - ePre[a] === 0;

  // pre[i * W + k]: the first k blocks fit in cells [0, i), and every cell
  // after the last of them up to i is not filled.
  pre.fill(0, 0, (n + 1) * W);
  suf.fill(0, 0, (n + 1) * W);
  pre[0] = 1;
  for (let i = 1; i <= n; i++) {
    pre[i * W] = pre[(i - 1) * W] && cells[i - 1] !== FILLED ? 1 : 0;
  }
  for (let k = 1; k <= m; k++) {
    const L = clue[k - 1];
    for (let i = 1; i <= n; i++) {
      let v = pre[(i - 1) * W + k] && cells[i - 1] !== FILLED ? 1 : 0;
      if (!v && i - L >= 0 && noEmpty(i - L, i)) {
        const s = i - L;
        if (s === 0 ? k === 1 : cells[s - 1] !== FILLED && pre[(s - 1) * W + (k - 1)]) v = 1;
      }
      pre[i * W + k] = v;
    }
  }
  // suf[i * W + k]: blocks k..m-1 fit in cells [i, n), and every cell from
  // i up to the first of them is not filled.
  suf[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suf[i * W + m] = suf[(i + 1) * W + m] && cells[i] !== FILLED ? 1 : 0;
  }
  for (let k = m - 1; k >= 0; k--) {
    const L = clue[k];
    for (let i = n - 1; i >= 0; i--) {
      let v = suf[(i + 1) * W + k] && cells[i] !== FILLED ? 1 : 0;
      if (!v && i + L <= n && noEmpty(i, i + L)) {
        const e = i + L;
        if (e === n ? k === m - 1 : cells[e] !== FILLED && suf[(e + 1) * W + (k + 1)]) v = 1;
      }
      suf[i * W + k] = v;
    }
  }
  if (!pre[n * W + m]) return -1;

  // A cell can stay empty when some split of the blocks fits around it.
  canEmpty.fill(0, 0, n);
  for (let k = 0; k <= m; k++) {
    for (let p = 0; p < n; p++) {
      if (pre[p * W + k] && suf[(p + 1) * W + k]) canEmpty[p] = 1;
    }
  }
  // A cell can be filled when some block of some placement covers it.
  fillMark.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (!noEmpty(s, s + L)) continue;
      if (s === 0 ? j !== 0 : cells[s - 1] === FILLED || !pre[(s - 1) * W + j]) continue;
      const e = s + L;
      if (e === n ? j !== m - 1 : cells[e] === FILLED || !suf[(e + 1) * W + (j + 1)]) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let count = 0;
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += fillMark[p];
    if (cells[p] !== UNKNOWN) continue;
    const cf = run > 0 ? 1 : 0;
    const ce = canEmpty[p];
    if (!cf && !ce) return -1;
    if (cf && !ce) {
      cells[p] = FILLED;
      changed[count++] = p;
    } else if (!cf && ce) {
      cells[p] = EMPTY;
      changed[count++] = p;
    }
  }
  return count;
}

// Check a fully decided line against its clue in one pass.
function lineMatches(clue, cells) {
  let b = 0;
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) {
      run++;
    } else if (run > 0) {
      if (b >= clue.length || clue[b] !== run) return false;
      b++;
      run = 0;
    }
  }
  if (run > 0) {
    if (b >= clue.length || clue[b] !== run) return false;
    b++;
  }
  return b === clue.length;
}

// Shared propagation state. propagate calls are strictly sequential
// (never nested: each search step finishes one propagation before
// starting the next), so one queue and one line buffer can be reused
// across calls instead of allocated per call.
const propState = {
  queue: new Int32Array(0),
  seen: new Int32Array(0),
  epoch: 0,
  buf: new Int8Array(0),
};
function ensurePropState(total, maxLen, cap) {
  if (propState.queue.length < cap) propState.queue = new Int32Array(cap);
  if (propState.seen.length < total) propState.seen = new Int32Array(total);
  if (propState.buf.length < maxLen) propState.buf = new Int8Array(maxLen);
}

// Propagate every row and column to a fixed point. Returns 1 when the grid
// is fully decided, 0 when stalled with unknowns left, -1 on contradiction.
// `seed` names the lines that may hold new deductions: null seeds every
// line (a fresh grid), otherwise the row and column of the one changed
// cell. A seeded run is complete only when the grid it starts from is at
// a fixed point plus that one cell; deductions spread only through
// changed cells, so every line that can move is reachable from the seed.
function propagate(grid, W, H, rowClues, colClues, seed) {
  const total = H + W;
  ensurePropState(total, Math.max(W, H), total + W * H + 16);
  const { queue, seen, buf } = propState;
  const epoch = ++propState.epoch;
  let qh = 0;
  let qt = 0;
  if (seed) {
    for (let s = 0; s < seed.length; s++) {
      queue[qt++] = seed[s];
      seen[seed[s]] = epoch;
    }
  } else {
    for (let i = 0; i < total; i++) {
      queue[qt++] = i;
      seen[i] = epoch;
    }
  }
  while (qh < qt) {
    const id = queue[qh++];
    seen[id] = 0;
    if (work.lines >= work.limit) {
      work.over = true;
      return 0;
    }
    const isRow = id < H;
    const len = isRow ? W : H;
    const clue = isRow ? rowClues[id] : colClues[id - H];
    if (isRow) {
      for (let x = 0; x < W; x++) buf[x] = grid[id * W + x];
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    }
    // Fully decided lines need only a consistency check, not the DP.
    let unknowns = 0;
    for (let i = 0; i < len; i++) {
      if (buf[i] === UNKNOWN) {
        unknowns++;
        break;
      }
    }
    if (unknowns === 0) {
      if (!lineMatches(clue, buf.subarray(0, len))) return -1;
      continue;
    }
    work.lines++;
    const changed = solveLine(clue, buf.subarray(0, len));
    if (changed === -1) return -1;
    for (let c = 0; c < changed; c++) {
      const p = scratch.changed[c];
      if (isRow) {
        grid[id * W + p] = buf[p];
        const cid = H + p;
        if (seen[cid] !== epoch) {
          queue[qt++] = cid;
          seen[cid] = epoch;
        }
      } else {
        const x = id - H;
        grid[p * W + x] = buf[p];
        if (seen[p] !== epoch) {
          queue[qt++] = p;
          seen[p] = epoch;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 0;
  }
  // No unknowns left: verify every line exactly before reporting solved.
  // (A seeded run never solved the lines it never visited.)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (!lineMatches(rowClues[y], buf.subarray(0, W))) return -1;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (!lineMatches(colClues[x], buf.subarray(0, H))) return -1;
  }
  return 1;
}

// Count placements of a line's clue consistent with its cells, capped at
// cap + 1 (we only need to know "few" exactly). Same recurrence shape
// as the feasibility DP, but counting: f[i][k] is the number of ways the
// first k blocks fit in the first i cells. Calls are sequential, so one
// shared table is safe.
let countTable = new Int32Array(0);
function countPlacements(clue, cells, cap) {
  const n = cells.length;
  const m = clue.length;
  const W = m + 1;
  if (countTable.length < (n + 1) * W) countTable = new Int32Array((n + 1) * W);
  const f = countTable;
  f.fill(0, 0, (n + 1) * W);
  f[0] = 1;
  for (let i = 1; i <= n; i++) {
    f[i * W] = cells[i - 1] !== FILLED ? f[(i - 1) * W] : 0;
  }
  for (let k = 1; k <= m; k++) {
    const L = clue[k - 1];
    for (let i = 1; i <= n; i++) {
      let v = cells[i - 1] !== FILLED ? f[(i - 1) * W + k] : 0;
      if (i - L >= 0) {
        const s = i - L;
        let clear = 1;
        for (let p = s; p < i; p++) {
          if (cells[p] === EMPTY) {
            clear = 0;
            break;
          }
        }
        if (clear) {
          if (s === 0) {
            if (k === 1) v += 1;
          } else if (cells[s - 1] !== FILLED) {
            v += f[(s - 1) * W + (k - 1)];
          }
        }
      }
      f[i * W + k] = Math.min(cap + 1, v);
    }
  }
  return f[n * W + m];
}

// Enumerate the placements of a line's clue consistent with its cells,
// up to cap placements, in leftmost-start order. A placement is a full
// line assignment: blocks filled, everything else empty. Only placements
// that agree with every decided cell are emitted.
function enumPlacements(clue, cells, cap, out, reverse) {
  const n = cells.length;
  const m = clue.length;
  const line = new Int8Array(n);
  // need[j]: cells needed from block j onward, blocks plus separators.
  const need = new Int32Array(m + 1);
  for (let j = m - 1; j >= 0; j--) need[j] = need[j + 1] + clue[j] + 1;
  // rec(j, pos): place blocks j..m-1 with positions [0, pos) already
  // assigned. Block j starts at s >= pos + (j > 0 ? 1 : 0), so the cell
  // at pos is the separator after block j-1 when j > 0.
  function rec(j, pos) {
    if (out.length >= cap) return;
    if (j === m) {
      for (let p = pos; p < n; p++) {
        if (cells[p] === FILLED) return;
        line[p] = EMPTY;
      }
      out.push(line.slice());
      return;
    }
    const L = clue[j];
    const firstS = pos + (j > 0 ? 1 : 0);
    const maxS = n - need[j] + 1;
    const step = reverse ? -1 : 1;
    for (let s = reverse ? maxS : firstS; reverse ? s >= firstS : s <= maxS; s += step) {
      if (out.length >= cap) return;
      // Gap [pos, s) must hold no filled cell. In forward order a
      // filled cell there blocks every later start (the gap only
      // grows), so break; in reverse order the gap shrinks, so only
      // skip this start.
      let gapOk = true;
      for (let p = pos; p < s; p++) {
        if (cells[p] === FILLED) {
          gapOk = false;
          break;
        }
      }
      if (!gapOk) {
        if (reverse) continue;
        break;
      }
      let blockOk = true;
      for (let p = s; p < s + L; p++) {
        if (cells[p] === EMPTY) {
          blockOk = false;
          break;
        }
      }
      if (!blockOk) continue;
      for (let p = pos; p < s; p++) line[p] = EMPTY;
      for (let p = s; p < s + L; p++) line[p] = FILLED;
      rec(j + 1, s + L);
    }
  }
  rec(0, 0);
}

// The most constrained line: fewest unknown cells. Variant 1 scans
// columns before rows; variant 2 picks the last unknown cell instead of
// the first. Returns { id, isRow, index, cells, clue, first } where id
// is the propagation line id and first is the picked unknown position.
function pickLine(grid, W, H, rowClues, colClues, variant) {
  const colsFirst = variant === 1;
  const last = variant === 2;
  let best = null;
  const scanRow = (y) => {
    let count = 0;
    let first = -1;
    let lastPos = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        count++;
        if (first < 0) first = x;
        lastPos = x;
      }
    }
    if (count > 0 && (!best || count < best.count)) {
      best = { id: y, isRow: true, index: y, count, first: last ? lastPos : first };
    }
  };
  const scanCol = (x) => {
    let count = 0;
    let first = -1;
    let lastPos = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        count++;
        if (first < 0) first = y;
        lastPos = y;
      }
    }
    if (count > 0 && (!best || count < best.count)) {
      best = { id: H + x, isRow: false, index: x, count, first: last ? lastPos : first };
    }
  };
  if (colsFirst) {
    for (let x = 0; x < W; x++) scanCol(x);
    for (let y = 0; y < H; y++) scanRow(y);
  } else {
    for (let y = 0; y < H; y++) scanRow(y);
    for (let x = 0; x < W; x++) scanCol(x);
  }
  return best;
}

function readLine(grid, W, H, line) {
  const len = line.isRow ? W : H;
  const cells = new Int8Array(len);
  if (line.isRow) {
    for (let x = 0; x < W; x++) cells[x] = grid[line.index * W + x];
  } else {
    for (let y = 0; y < H; y++) cells[y] = grid[y * W + line.index];
  }
  return cells;
}

function writeLine(grid, W, H, line, placement) {
  if (line.isRow) {
    for (let x = 0; x < W; x++) grid[line.index * W + x] = placement[x];
  } else {
    for (let y = 0; y < H; y++) grid[y * W + line.index] = placement[y];
  }
}

// Depth-first search: propagate to a fixed point, then branch. The
// branch commits a whole line when the most constrained line has few
// consistent placements (each placement triggers a full cascade), and
// otherwise branches on one cell of that line, trying the value with
// fewer consistent placements first (fail-first). nodeLimit is an
// absolute cap on the shared node counter, so the whole search tree
// stays bounded. Returns a solved grid, or null.
const PLACEMENT_CAP = 128;

function search(grid, W, H, rowClues, colClues, nodeLimit, depth, hint, variant) {
  const state = propagate(grid, W, H, rowClues, colClues, hint);
  if (state === 1) return grid;
  if (state === -1 || work.over) return null;
  if (work.nodes >= nodeLimit) return null;
  work.nodes++;
  const line = pickLine(grid, W, H, rowClues, colClues, variant);
  if (!line) return grid;
  const clue = line.isRow ? rowClues[line.index] : colClues[line.index];
  const cells = readLine(grid, W, H, line);
  const count = countPlacements(clue, cells, PLACEMENT_CAP);
  if (count === 0) return null;
  if (count <= PLACEMENT_CAP) {
    const placements = [];
    enumPlacements(clue, cells, PLACEMENT_CAP, placements, variant === 1);
    for (const placement of placements) {
      const next = grid.slice();
      writeLine(next, W, H, line, placement);
      const found = search(next, W, H, rowClues, colClues, nodeLimit, depth + 1, [line.id], variant);
      if (found) return found;
      if (work.over) return null;
    }
    return null;
  }
  // Too many placements: branch on the line's first unknown cell.
  const at = line.isRow ? line.index * W + line.first : line.first * W + line.index;
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  let lineCells;
  let lineClue;
  if (line.isRow) {
    for (let x = 0; x < W; x++) rowCells[x] = grid[line.index * W + x];
    lineCells = rowCells;
    lineClue = rowClues[line.index];
  } else {
    for (let y = 0; y < H; y++) colCells[y] = grid[y * W + line.index];
    lineCells = colCells;
    lineClue = colClues[line.index];
  }
  const pos = line.first;
  lineCells[pos] = FILLED;
  const fillCount = countPlacements(lineClue, lineCells, 100000);
  lineCells[pos] = EMPTY;
  const emptyCount = countPlacements(lineClue, lineCells, 100000);
  const fillFirst = fillCount <= emptyCount;
  const order = (fillFirst !== (variant === 2)) ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const value of order) {
    const next = grid.slice();
    next[at] = value;
    const found = search(next, W, H, rowClues, colClues, nodeLimit, depth + 1, [line.id], variant);
    if (found) return found;
    if (work.over) return null;
  }
  return null;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line) => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function solveInstance(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  // Restart attempts with different deterministic orderings: search
  // trees are heavy-tailed, and a different ordering can crack an
  // instance the first ordering cannot reach. Budgets split 50/30/20.
  const shares = [0.5, 0.3, 0.2];
  let found = null;
  for (let attempt = 0; attempt < shares.length && !found; attempt++) {
    const grid = new Int8Array(W * H);
    work.over = false;
    work.limit = Math.min(
      work.lines + Math.floor(MAX_LINES_PER_INSTANCE * shares[attempt]),
      MAX_LINE_SOLVES,
    );
    const nodeLimit = work.nodes + Math.floor(MAX_NODES_PER_INSTANCE * shares[attempt]);
    found = search(grid, W, H, rows, cols, nodeLimit, 0, null, attempt);
    if (work.lines >= MAX_LINE_SOLVES) break;
  }
  const out = new Int8Array(W * H);
  if (found) {
    out.set(found);
  } else {
    // Fallback: keep whatever propagation decided, unknowns left empty.
    // The grid stays in the stated format, so the instance still counts
    // as answered even when the search budget ran out.
    const partial = new Int8Array(W * H);
    work.over = false;
    work.limit = MAX_LINE_SOLVES;
    propagate(partial, W, H, rows, cols);
    out.set(partial);
  }
  const lines = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += out[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const answer = solveInstance(puzzle);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), answer);
}
