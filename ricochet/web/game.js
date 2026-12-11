const N = 8, CELLS = 64, STEP = [-8, 1, 8, -1], BIT = [1, 2, 4, 8], OPP = [2, 3, 0, 1];

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function addWall(walls, cell, d) {
  const r = Math.floor(cell / N), c = cell % N;
  walls[cell] |= BIT[d];
  const nr = r + [-1, 0, 1, 0][d], nc = c + [0, 1, 0, -1][d];
  if (nr >= 0 && nr < N && nc >= 0 && nc < N) walls[nr * N + nc] |= BIT[OPP[d]];
}

function sample(rand, n, k) {
  const a = [...Array(n).keys()];
  for (let i = 0; i < k; i++) { const j = i + Math.floor(rand() * (n - i)); [a[i], a[j]] = [a[j], a[i]]; }
  return a.slice(0, k);
}

function generatePuzzle(rand) {
  const walls = new Uint8Array(CELLS);
  for (let i = 0; i < N; i++) { walls[i] |= 1; walls[56 + i] |= 4; walls[i * N] |= 8; walls[i * N + 7] |= 2; }
  const corners = sample(rand, CELLS, 6 + Math.floor(rand() * 4));
  for (const cell of corners) {
    addWall(walls, cell, rand() < 0.5 ? 0 : 2);
    addWall(walls, cell, rand() < 0.5 ? 1 : 3);
  }
  const singles = 2 + Math.floor(rand() * 4);
  for (let i = 0; i < singles; i++) addWall(walls, Math.floor(rand() * CELLS), Math.floor(rand() * 4));
  const target = corners[Math.floor(rand() * corners.length)];
  const targetRobot = Math.floor(rand() * 4);
  let robots;
  do { robots = sample(rand, CELLS, 4); } while (robots[targetRobot] === target);
  return { walls: Array.from(walls), robots, target, target_robot: targetRobot };
}

function wallStop(walls) {
  const stop = new Int32Array(CELLS * 4);
  for (let cell = 0; cell < CELLS; cell++)
    for (let d = 0; d < 4; d++) {
      let cur = cell;
      while (!(walls[cur] & BIT[d])) cur += STEP[d];
      stop[cell * 4 + d] = cur;
    }
  return stop;
}


function moveRobots(stop, robots, a) {
  const r = a >> 2, d = a & 3, p = robots[r], s = stop[p * 4 + d];
  let cur = p;
  while (cur !== s) {
    const nxt = cur + STEP[d];
    if (robots.includes(nxt)) break;
    cur = nxt;
  }
  if (cur === p) return null;
  const out = robots.slice(); out[r] = cur; return out;
}

const encodeState = (R) => R[0] + R[1] * 64 + R[2] * 4096 + R[3] * 262144;
const decodeState = (c) => [c & 63, (c >> 6) & 63, (c >> 12) & 63, (c >> 18) & 63];


function bfsSolve(pz, maxDepth, movable = [0, 1, 2, 3]) {
  const stop = wallStop(pz.walls), tr = pz.target_robot;
  const start = encodeState(pz.robots);
  const parent = new Map([[start, -1]]);
  let frontier = [start];
  for (let depth = 1; depth <= maxDepth; depth++) {
    const next = [];
    for (const code of frontier) {
      const R = decodeState(code);
      for (let a = 0; a < 16; a++) {
        if (!movable.includes(a >> 2)) continue;
        const Q = moveRobots(stop, R, a);
        if (!Q) continue;
        const c = encodeState(Q);
        if (parent.has(c)) continue;
        parent.set(c, code * 16 + a);
        if (Q[tr] === pz.target) {
          const path = [];
          let cur = c;
          while (cur !== start) { const v = parent.get(cur); path.push(v % 16); cur = Math.floor(v / 16); }
          return path.reverse();
        }
        next.push(c);
      }
    }
    if (parent.size > 1500000 || !next.length) return null;
    frontier = next;
  }
  return null;
}


function minRobots(pz, depth) {
  const tr = pz.target_robot, others = [0, 1, 2, 3].filter((r) => r !== tr);
  const bySize = [[[]], others.map((r) => [r]),
    [[others[0], others[1]], [others[0], others[2]], [others[1], others[2]]]];
  for (let k = 0; k < 3; k++)
    for (const sub of bySize[k]) {
      const sol = bfsSolve(pz, depth, [tr, ...sub]);
      if (sol && sol.length === depth) return k + 1;
    }
  return 4;
}
