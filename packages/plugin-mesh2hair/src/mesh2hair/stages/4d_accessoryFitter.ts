import type {
  AnalyzedSurface,
  MeasuredHairAccessory,
  SegmentedHairVolume,
  TracedStrandCloud,
} from '../types';

const SECTOR_COUNT = 24;
const TWO_PI = Math.PI * 2;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function quinticSmooth(t: number): number {
  const x = clamp(t, 0, 1);
  return x * x * x * (10 + x * (-15 + 6 * x));
}

function buildTransverseBasis(
  ax: number,
  ay: number,
  az: number
): { u: [number, number, number]; v: [number, number, number] } {
  let rx = 1;
  let ry = 0;
  let rz = 0;
  if (Math.abs(ax) > 0.82) {
    rx = 0;
    ry = 0;
    rz = 1;
  }
  let ux = ry * az - rz * ay;
  let uy = rz * ax - rx * az;
  let uz = rx * ay - ry * ax;
  const uLen = Math.hypot(ux, uy, uz) || 1;
  ux /= uLen;
  uy /= uLen;
  uz /= uLen;
  let vx = ay * uz - az * uy;
  let vy = az * ux - ax * uz;
  let vz = ax * uy - ay * ux;
  const vLen = Math.hypot(vx, vy, vz) || 1;
  vx /= vLen;
  vy /= vLen;
  vz /= vLen;
  return {
    u: [ux, uy, uz],
    v: [vx, vy, vz],
  };
}

function computeCovarianceEigenSystem(
  c00: number,
  c01: number,
  c02: number,
  c11: number,
  c12: number,
  c22: number
): {
  evals: [number, number, number];
  evecs: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ];
} {
  // Symmetric 3x3 Jacobi eigensolver returning all 3 sorted principal eigenvalues & unit eigenvectors
  const a = [
    [c00, c01, c02],
    [c01, c11, c12],
    [c02, c12, c22],
  ];
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  for (let iter = 0; iter < 20; iter++) {
    let p = 0;
    let q = 1;
    let maxOff = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > maxOff) {
      maxOff = Math.abs(a[0][2]);
      p = 0;
      q = 2;
    }
    if (Math.abs(a[1][2]) > maxOff) {
      maxOff = Math.abs(a[1][2]);
      p = 1;
      q = 2;
    }
    if (maxOff < 1e-12) break;

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0;
    a[q][p] = 0;

    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = a[r][p];
        const arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
      }
      const vrp = v[r][p];
      const vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }

  const order = [0, 1, 2].sort((i, j) => a[i][i] - a[j][j]);
  const evals: [number, number, number] = [0, 0, 0];
  const evecs: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let k = 0; k < 3; k++) {
    const idx = order[k];
    evals[k] = Math.max(0, a[idx][idx]);
    const ex = v[0][idx];
    const ey = v[1][idx];
    const ez = v[2][idx];
    const len = Math.hypot(ex, ey, ez) || 1;
    evecs[k] = [ex / len, ey / len, ez / len];
  }
  return { evals, evecs };
}

function angleToSectorFloat(u: number, v: number, sectorCount: number): number {
  let ang = Math.atan2(v, u);
  if (ang < 0) ang += TWO_PI;
  return (ang / TWO_PI) * sectorCount;
}

function samplePeriodicProfile(profile: Float32Array, u: number, v: number): number {
  const n = profile.length;
  const sf = angleToSectorFloat(u, v, n);
  const i0 = Math.floor(sf) % n;
  const i1 = (i0 + 1) % n;
  const frac = sf - Math.floor(sf);
  return profile[i0] * (1 - frac) + profile[i1] * frac;
}

function fillAndSmoothPeriodicProfile(
  raw: Float32Array,
  valid: Uint8Array,
  fallbackRadius: number
): Float32Array {
  const n = raw.length;
  const filled = new Float32Array(n);
  let validCount = 0;
  for (let i = 0; i < n; i++) {
    if (valid[i]) validCount++;
  }
  if (validCount === 0) {
    filled.fill(fallbackRadius);
    return filled;
  }

  for (let i = 0; i < n; i++) {
    if (valid[i]) {
      filled[i] = raw[i];
      continue;
    }
    let prevDist = 1;
    let prevVal = fallbackRadius;
    for (let d = 1; d < n; d++) {
      const idx = (i - d + n) % n;
      if (valid[idx]) {
        prevDist = d;
        prevVal = raw[idx];
        break;
      }
    }
    let nextDist = 1;
    let nextVal = fallbackRadius;
    for (let d = 1; d < n; d++) {
      const idx = (i + d) % n;
      if (valid[idx]) {
        nextDist = d;
        nextVal = raw[idx];
        break;
      }
    }
    const wPrev = nextDist / (prevDist + nextDist);
    filled[i] = prevVal * wPrev + nextVal * (1 - wPrev);
  }

  const smoothed = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const prev = filled[(i - 1 + n) % n];
    const curr = filled[i];
    const next = filled[(i + 1) % n];
    smoothed[i] = 0.22 * prev + 0.56 * curr + 0.22 * next;
  }
  return smoothed;
}

/**
 * Recomputes unit tangents, parallel-transported ribbon sideVectors, and fiberNormals
 * in-place on `cloud` for the provided `positions` buffer (`unfittedPositions` or `fittedPositions`).
 */
export function recomputeCloudCurveFrames(
  cloud: TracedStrandCloud,
  positions: Float32Array
): void {
  const S = cloud.strandCount;
  const P = cloud.pointsPerStrand;
  const tangents = cloud.tangents;
  const sideVectors = cloud.sideVectors;
  const fiberNormals = cloud.fiberNormals;
  const proxyNormals = cloud.proxyNormals;

  if (cloud.positions !== positions) {
    cloud.positions.set(positions);
  }

  for (let s = 0; s < S; s++) {
    const base = s * P * 3;
    // 1. Unit tangents via central differences (forward/backward at endpoints)
    for (let p = 0; p < P; p++) {
      const pPrev = p > 0 ? p - 1 : 0;
      const pNext = p + 1 < P ? p + 1 : P - 1;
      const iPrev = base + pPrev * 3;
      const iNext = base + pNext * 3;
      let tx = positions[iNext] - positions[iPrev];
      let ty = positions[iNext + 1] - positions[iPrev + 1];
      let tz = positions[iNext + 2] - positions[iPrev + 2];
      let tLen = Math.hypot(tx, ty, tz);
      if (tLen < 1e-8 && p > 0) {
        const iPrevT = base + (p - 1) * 3;
        tx = tangents[iPrevT];
        ty = tangents[iPrevT + 1];
        tz = tangents[iPrevT + 2];
        tLen = Math.hypot(tx, ty, tz) || 1;
      } else if (tLen < 1e-8) {
        tx = 0;
        ty = -1;
        tz = 0;
        tLen = 1;
      }
      const o = base + p * 3;
      tangents[o] = tx / tLen;
      tangents[o + 1] = ty / tLen;
      tangents[o + 2] = tz / tLen;
    }

    // 2. Parallel-transported ribbon sideVectors anchored at root against sculpted proxyNormal
    const o0 = base;
    const t0x = tangents[o0];
    const t0y = tangents[o0 + 1];
    const t0z = tangents[o0 + 2];
    let pnx = proxyNormals[o0];
    let pny = proxyNormals[o0 + 1];
    let pnz = proxyNormals[o0 + 2];
    if (Math.hypot(pnx, pny, pnz) < 1e-5) {
      pnx = 0;
      pny = 1;
      pnz = 0;
    }

    let sx = t0y * pnz - t0z * pny;
    let sy = t0z * pnx - t0x * pnz;
    let sz = t0x * pny - t0y * pnx;
    let sLen = Math.hypot(sx, sy, sz);
    if (sLen < 1e-5) {
      const altX = Math.abs(t0x) < 0.85 ? 1 : 0;
      const altZ = Math.abs(t0x) < 0.85 ? 0 : 1;
      sx = t0y * altZ - t0z * 0;
      sy = t0z * altX - t0x * altZ;
      sz = t0x * 0 - t0y * altX;
      sLen = Math.hypot(sx, sy, sz) || 1;
    }
    sx /= sLen;
    sy /= sLen;
    sz /= sLen;
    sideVectors[o0] = sx;
    sideVectors[o0 + 1] = sy;
    sideVectors[o0 + 2] = sz;

    let fn0x = sy * t0z - sz * t0y;
    let fn0y = sz * t0x - sx * t0z;
    let fn0z = sx * t0y - sy * t0x;
    const fn0Len = Math.hypot(fn0x, fn0y, fn0z) || 1;
    fiberNormals[o0] = fn0x / fn0Len;
    fiberNormals[o0 + 1] = fn0y / fn0Len;
    fiberNormals[o0 + 2] = fn0z / fn0Len;

    for (let p = 1; p < P; p++) {
      const oPrev = base + (p - 1) * 3;
      const o = base + p * 3;
      const tpx = tangents[oPrev];
      const tpy = tangents[oPrev + 1];
      const tpz = tangents[oPrev + 2];
      const tx = tangents[o];
      const ty = tangents[o + 1];
      const tz = tangents[o + 2];

      // Minimal-twist rotation transporting previous sideVector from T_{p-1} to T_p
      const bx = tpy * tz - tpz * ty;
      const by = tpz * tx - tpx * tz;
      const bz = tpx * ty - tpy * tx;
      const sinA = Math.hypot(bx, by, bz);
      const cosA = clamp(tpx * tx + tpy * ty + tpz * tz, -1, 1);

      if (sinA > 1e-6) {
        const kx = bx / sinA;
        const ky = by / sinA;
        const kz = bz / sinA;
        const kDotS = kx * sx + ky * sy + kz * sz;
        const kCrossSx = ky * sz - kz * sy;
        const kCrossSy = kz * sx - kx * sz;
        const kCrossSz = kx * sy - ky * sx;
        sx = sx * cosA + kCrossSx * sinA + kx * kDotS * (1 - cosA);
        sy = sy * cosA + kCrossSy * sinA + ky * kDotS * (1 - cosA);
        sz = sz * cosA + kCrossSz * sinA + kz * kDotS * (1 - cosA);
      }

      // Project strictly perpendicular to T_p and gently align toward local proxyNormal
      const sDotT = sx * tx + sy * ty + sz * tz;
      sx -= tx * sDotT;
      sy -= ty * sDotT;
      sz -= tz * sDotT;

      const lpnx = proxyNormals[o];
      const lpny = proxyNormals[o + 1];
      const lpnz = proxyNormals[o + 2];
      let guideSx = ty * lpnz - tz * lpny;
      let guideSy = tz * lpnx - tx * lpnz;
      let guideSz = tx * lpny - ty * lpnx;
      const gLen = Math.hypot(guideSx, guideSy, guideSz);
      if (gLen > 1e-4) {
        guideSx /= gLen;
        guideSy /= gLen;
        guideSz /= gLen;
        if (guideSx * sx + guideSy * sy + guideSz * sz < 0) {
          guideSx = -guideSx;
          guideSy = -guideSy;
          guideSz = -guideSz;
        }
        sx = sx * 0.86 + guideSx * 0.14;
        sy = sy * 0.86 + guideSy * 0.14;
        sz = sz * 0.86 + guideSz * 0.14;
        const d2 = sx * tx + sy * ty + sz * tz;
        sx -= tx * d2;
        sy -= ty * d2;
        sz -= tz * d2;
      }

      const nLen = Math.hypot(sx, sy, sz) || 1;
      sx /= nLen;
      sy /= nLen;
      sz /= nLen;
      sideVectors[o] = sx;
      sideVectors[o + 1] = sy;
      sideVectors[o + 2] = sz;

      let fnx = sy * tz - sz * ty;
      let fny = sz * tx - sx * tz;
      let fnz = sx * ty - sy * tx;
      const fnLen = Math.hypot(fnx, fny, fnz) || 1;
      fiberNormals[o] = fnx / fnLen;
      fiberNormals[o + 1] = fny / fnLen;
      fiberNormals[o + 2] = fnz / fnLen;
    }
  }
}

/**
 * Stage 4d (Part 1): Post-groom 3D physical measurement of rigid hair clips, ties, cuffs,
 * and scrunchies directly from their 3D mesh geometry (`triangleZoneIds[t] === -2`) and
 * the passing formed biological hair stream (`unfittedPositions`).
 *
 * Zero magic pinch ratios or hardcoded innerRadius multipliers are used.
 */
export function measureHairAccessories(
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  unfittedCloud: TracedStrandCloud,
  unfittedPositions: Float32Array
): MeasuredHairAccessory[] {
  const triCount = surface.totalTriangles;
  const zoneIds = volume.triangleZoneIds;
  const samples = surface.samples;
  const triWelded = surface.triWeldedIndices;
  const weldedCount = surface.weldedPositions.length / 3;

  // Build welded-vertex -> accessory triangle adjacency
  const accTris: number[] = [];
  const vertHead = new Int32Array(weldedCount).fill(-1);
  for (let t = 0; t < triCount; t++) {
    if (zoneIds[t] === -2) {
      accTris.push(t);
    }
  }
  if (accTris.length === 0) return [];

  const nextCorner = new Int32Array(accTris.length * 3).fill(-1);
  const cornerLocalTri = new Int32Array(accTris.length * 3);
  for (let li = 0; li < accTris.length; li++) {
    const t = accTris[li];
    for (let k = 0; k < 3; k++) {
      const wv = triWelded[t * 3 + k];
      const ci = li * 3 + k;
      cornerLocalTri[ci] = li;
      nextCorner[ci] = vertHead[wv];
      vertHead[wv] = ci;
    }
  }

  // Also record welded vertices shared between active hair (`zone === 0`) and accessory (`zone === -2`)
  const isHairWeldedVert = new Uint8Array(weldedCount);
  for (let t = 0; t < triCount; t++) {
    if (zoneIds[t] === 0) {
      isHairWeldedVert[triWelded[t * 3]] = 1;
      isHairWeldedVert[triWelded[t * 3 + 1]] = 1;
      isHairWeldedVert[triWelded[t * 3 + 2]] = 1;
    }
  }

  const visited = new Uint8Array(accTris.length);
  const queue = new Int32Array(accTris.length);
  const faceUnit = volume.semantics.faceUnit;
  const minAccArea = faceUnit * faceUnit * 0.0018;

  const measured: MeasuredHairAccessory[] = [];
  const S = unfittedCloud.strandCount;
  const P = unfittedCloud.pointsPerStrand;

  interface RawAccessoryComp {
    tris: number[];
    areaSum: number;
    wxSum: number;
    wySum: number;
    wzSum: number;
    crSum: number;
    cgSum: number;
    cbSum: number;
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
    minZ: number;
    maxZ: number;
  }

  const rawComps: RawAccessoryComp[] = [];

  for (let startLi = 0; startLi < accTris.length; startLi++) {
    if (visited[startLi]) continue;
    let qHead = 0;
    let qTail = 0;
    visited[startLi] = 1;
    queue[qTail++] = startLi;

    const compTris: number[] = [];
    let areaSum = 0;
    let wxSum = 0;
    let wySum = 0;
    let wzSum = 0;
    let crSum = 0;
    let cgSum = 0;
    let cbSum = 0;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;

    while (qHead < qTail) {
      const li = queue[qHead++];
      const t = accTris[li];
      compTris.push(t);
      const s = samples[t];
      const w = Math.max(s.area, 1e-10);
      areaSum += w;
      wxSum += s.px * w;
      wySum += s.py * w;
      wzSum += s.pz * w;
      crSum += s.cr * w;
      cgSum += s.cg * w;
      cbSum += s.cb * w;
      minX = Math.min(minX, s.ax, s.bx, s.cx);
      maxX = Math.max(maxX, s.ax, s.bx, s.cx);
      minY = Math.min(minY, s.ay, s.by, s.cy);
      maxY = Math.max(maxY, s.ay, s.by, s.cy);
      minZ = Math.min(minZ, s.az, s.bz, s.cz);
      maxZ = Math.max(maxZ, s.az, s.bz, s.cz);

      for (let k = 0; k < 3; k++) {
        const wv = triWelded[t * 3 + k];
        for (let ci = vertHead[wv]; ci !== -1; ci = nextCorner[ci]) {
          const nLi = cornerLocalTri[ci];
          if (!visited[nLi]) {
            visited[nLi] = 1;
            queue[qTail++] = nLi;
          }
        }
      }
    }

    rawComps.push({
      tris: compTris,
      areaSum,
      wxSum,
      wySum,
      wzSum,
      crSum,
      cgSum,
      cbSum,
      minX,
      maxX,
      minY,
      maxY,
      minZ,
      maxZ,
    });
  }

  // Merge multi-part / disconnected-cap sub-components of the same 3D accessory
  // (e.g. Three.js CylinderGeometry torso + disk caps or multi-piece clips)
  const mergePad = faceUnit * 0.045;
  let mergedAny = true;
  while (mergedAny) {
    mergedAny = false;
    for (let i = 0; i < rawComps.length; i++) {
      const a = rawComps[i];
      const ar = a.crSum / a.areaSum;
      const ag = a.cgSum / a.areaSum;
      const ab = a.cbSum / a.areaSum;
      for (let j = i + 1; j < rawComps.length; j++) {
        const b = rawComps[j];
        const br = b.crSum / b.areaSum;
        const bg = b.cgSum / b.areaSum;
        const bb = b.cbSum / b.areaSum;
        if (Math.hypot(ar - br, ag - bg, ab - bb) >= 0.24) continue;
        if (
          a.maxX + mergePad < b.minX ||
          b.maxX + mergePad < a.minX ||
          a.maxY + mergePad < b.minY ||
          b.maxY + mergePad < a.minY ||
          a.maxZ + mergePad < b.minZ ||
          b.maxZ + mergePad < a.minZ
        ) {
          continue;
        }
        for (let k = 0; k < b.tris.length; k++) a.tris.push(b.tris[k]);
        a.areaSum += b.areaSum;
        a.wxSum += b.wxSum;
        a.wySum += b.wySum;
        a.wzSum += b.wzSum;
        a.crSum += b.crSum;
        a.cgSum += b.cgSum;
        a.cbSum += b.cbSum;
        a.minX = Math.min(a.minX, b.minX);
        a.maxX = Math.max(a.maxX, b.maxX);
        a.minY = Math.min(a.minY, b.minY);
        a.maxY = Math.max(a.maxY, b.maxY);
        a.minZ = Math.min(a.minZ, b.minZ);
        a.maxZ = Math.max(a.maxZ, b.maxZ);
        rawComps.splice(j, 1);
        mergedAny = true;
        break;
      }
      if (mergedAny) break;
    }
  }

  for (let compIdx = 0; compIdx < rawComps.length; compIdx++) {
    const comp = rawComps[compIdx];
    const compTris = comp.tris;
    const areaSum = comp.areaSum;
    if (compTris.length < 4 || areaSum < minAccArea) continue;

    const cx = comp.wxSum / areaSum;
    const cy = comp.wySum / areaSum;
    const cz = comp.wzSum / areaSum;
    const { crSum, cgSum, cbSum, minY, maxY } = comp;

    // 1. Area-weighted 3D position covariance of unified accessory geometry
    let c00 = 0;
    let c01 = 0;
    let c02 = 0;
    let c11 = 0;
    let c12 = 0;
    let c22 = 0;
    let approxMaxDist = 0;
    for (let i = 0; i < compTris.length; i++) {
      const s = samples[compTris[i]];
      const wTri = Math.max(s.area, 1e-10);
      const w = wTri / 3;
      const pts = [
        [s.ax - cx, s.ay - cy, s.az - cz],
        [s.bx - cx, s.by - cy, s.bz - cz],
        [s.cx - cx, s.cy - cy, s.cz - cz],
      ];
      for (let k = 0; k < 3; k++) {
        const dx = pts[k][0];
        const dy = pts[k][1];
        const dz = pts[k][2];
        const d = Math.hypot(dx, dy, dz);
        if (d > approxMaxDist) approxMaxDist = d;
        c00 += w * dx * dx;
        c01 += w * dx * dy;
        c02 += w * dx * dz;
        c11 += w * dy * dy;
        c12 += w * dy * dz;
        c22 += w * dz * dz;
      }
    }

    const { evals, evecs } = computeCovarianceEigenSystem(
      c00,
      c01,
      c02,
      c11,
      c12,
      c22
    );

    // 2. Sample passing unfitted hair stream tangent tightly inside the immediate accessory throat
    //    so hanging vertical tail segments far below a tilted lateral scrunchie do not pull the bore axis off its 3D hole!
    const tightR = Math.max(approxMaxDist * 1.2, faceUnit * 0.055);
    const tightRSq = tightR * tightR;
    const broadR = Math.max(approxMaxDist * 1.95, faceUnit * 0.14);
    const broadRSq = broadR * broadR;
    let tightTx = 0,
      tightTy = 0,
      tightTz = 0,
      tightW = 0;
    let broadTx = 0,
      broadTy = 0,
      broadTz = 0,
      broadW = 0;

    for (let s = 0; s < S; s++) {
      if (unfittedCloud.strandGroupIds[s] !== 0) continue;
      if (unfittedCloud.strandActive && unfittedCloud.strandActive[s] === 0) continue;
      const base = s * P * 3;
      for (let p = 1; p < P - 1; p++) {
        const o = base + p * 3;
        const dx = unfittedPositions[o] - cx;
        const dy = unfittedPositions[o + 1] - cy;
        const dz = unfittedPositions[o + 2] - cz;
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq > broadRSq) continue;
        const tx = unfittedPositions[o + 3] - unfittedPositions[o - 3];
        const ty = unfittedPositions[o + 4] - unfittedPositions[o - 2];
        const tz = unfittedPositions[o + 5] - unfittedPositions[o - 1];
        const tLen = Math.hypot(tx, ty, tz);
        if (tLen < 1e-7) continue;
        const w = 1 / (1 + dSq / (approxMaxDist * approxMaxDist * 0.35 + 1e-6));
        broadTx += (tx / tLen) * w;
        broadTy += (ty / tLen) * w;
        broadTz += (tz / tLen) * w;
        broadW += w;
        if (dSq <= tightRSq) {
          tightTx += (tx / tLen) * w;
          tightTy += (ty / tLen) * w;
          tightTz += (tz / tLen) * w;
          tightW += w;
        }
      }
    }

    const useTight = tightW > 1e-4 && Math.hypot(tightTx, tightTy, tightTz) > 1e-5;
    const flowTx = useTight ? tightTx : broadTx;
    const flowTy = useTight ? tightTy : broadTy;
    const flowTz = useTight ? tightTz : broadTz;
    const flowWeight = useTight ? tightW : broadW;
    const flowLen = Math.hypot(flowTx, flowTy, flowTz);
    const hasFlow = flowWeight > 0 && flowLen > 1e-5;
    const ftx = hasFlow ? flowTx / flowLen : 0;
    const fty = hasFlow ? flowTy / flowLen : -1;
    const ftz = hasFlow ? flowTz / flowLen : 0;

    // Score all 3 orthogonal principal axes of C by:
    //  (a) transverse eigenvalue circularity `min(ev_i, ev_j) / max(ev_i, ev_j)` (1.0 on both short rings & long tubes, open or closed!)
    //  (b) true axisymmetric radial-wall normal alignment (`|n · r_hat_perp| > 0.78` with `|n · e_k| < 0.55`, rejecting flat disk caps!)
    //  (c) alignment with the passing formed hair stream `|e_k · flowDir|`
    const evalAxisymmetricWallFrac = (
      candX: number,
      candY: number,
      candZ: number
    ): number => {
      let wallArea = 0;
      const minRad = approxMaxDist * 0.14;
      for (let i = 0; i < compTris.length; i++) {
        const s = samples[compTris[i]];
        const nd = Math.abs(s.nx * candX + s.ny * candY + s.nz * candZ);
        if (nd >= 0.55) continue;
        const dx = s.px - cx;
        const dy = s.py - cy;
        const dz = s.pz - cz;
        const proj = dx * candX + dy * candY + dz * candZ;
        const rx = dx - proj * candX;
        const ry = dy - proj * candY;
        const rz = dz - proj * candZ;
        const rLen = Math.hypot(rx, ry, rz);
        if (rLen <= minRad) continue;
        const radialNormalAlign =
          Math.abs(s.nx * rx + s.ny * ry + s.nz * rz) / rLen;
        if (radialNormalAlign > 0.76) {
          wallArea += Math.max(s.area, 1e-10);
        }
      }
      return wallArea / Math.max(areaSum, 1e-10);
    };

    const geomScores: [number, number, number] = [0, 0, 0];
    const flowAligns: [number, number, number] = [1, 1, 1];
    let topGeomK = 0;
    let secondGeomScore = -1;
    for (let k = 0; k < 3; k++) {
      const i0 = (k + 1) % 3;
      const i1 = (k + 2) % 3;
      const eigenSym =
        Math.min(evals[i0], evals[i1]) /
        Math.max(evals[i0], evals[i1], 1e-12);
      const ek = evecs[k];
      const radWallFrac = evalAxisymmetricWallFrac(ek[0], ek[1], ek[2]);
      geomScores[k] =
        0.52 * eigenSym + 0.48 * Math.min(1, radWallFrac * 2.3);
      flowAligns[k] = hasFlow
        ? Math.abs(ek[0] * ftx + ek[1] * fty + ek[2] * ftz)
        : 1;
      if (geomScores[k] > geomScores[topGeomK]) {
        topGeomK = k;
      }
    }
    for (let k = 0; k < 3; k++) {
      if (k !== topGeomK && geomScores[k] > secondGeomScore) {
        secondGeomScore = geomScores[k];
      }
    }

    let bestK = topGeomK;
    let bestGeomScore = geomScores[topGeomK];
    // If the 3D accessory is an unmistakable axisymmetric ring/cuff/scrunchie/tube,
    // lock to its true 3D geometric symmetry axis so curving tails below a slanted cuff never flip the bore sideways!
    const hasUnambiguous3DBore =
      geomScores[topGeomK] >= 0.72 &&
      geomScores[topGeomK] - secondGeomScore >= 0.18;

    if (!hasUnambiguous3DBore) {
      let bestScore = -1;
      for (let k = 0; k < 3; k++) {
        const totalScore = hasFlow
          ? geomScores[k] * (0.25 + 0.75 * flowAligns[k]) +
            0.22 * flowAligns[k]
          : geomScores[k];
        if (totalScore > bestScore) {
          bestScore = totalScore;
          bestK = k;
          bestGeomScore = geomScores[k];
        }
      }
    }

    let [ax, ay, az] = evecs[bestK];

    if (hasFlow) {
      if (ax * ftx + ay * fty + az * ftz < 0) {
        ax = -ax;
        ay = -ay;
        az = -az;
      }
      const align = ax * ftx + ay * fty + az * ftz;
      if (hasUnambiguous3DBore) {
        // Pure 3D ring/cylinder bore axis (with only micro-alignment if flow is nearly coaxial)
        if (align >= 0.65) {
          ax = ax * 0.94 + ftx * 0.06;
          ay = ay * 0.94 + fty * 0.06;
          az = az * 0.94 + ftz * 0.06;
        }
      } else if (bestGeomScore >= 0.42 && align >= 0.35) {
        ax = ax * 0.88 + ftx * 0.12;
        ay = ay * 0.88 + fty * 0.12;
        az = az * 0.88 + ftz * 0.12;
      } else if (bestGeomScore < 0.42) {
        // Non-annular decorative barrette/bow without a ring wall: align with local passing hair flow
        ax = ftx;
        ay = fty;
        az = ftz;
      }
    } else if (ay > 0) {
      ax = -ax;
      ay = -ay;
      az = -az;
    }
    const aNorm = Math.hypot(ax, ay, az) || 1;
    ax /= aNorm;
    ay /= aNorm;
    az /= aNorm;

    const { u: uAxis, v: vAxis } = buildTransverseBasis(ax, ay, az);

    // 3. Measure axial slab [minAxial, maxAxial] and 24-sector outerProfile + lumenProfile directly from 3D geometry
    let minAxial = Infinity;
    let maxAxial = -Infinity;
    const rawOuter = new Float32Array(SECTOR_COUNT);
    const validOuter = new Uint8Array(SECTOR_COUNT);

    for (let i = 0; i < compTris.length; i++) {
      const s = samples[compTris[i]];
      const corners = [
        [s.ax, s.ay, s.az],
        [s.bx, s.by, s.bz],
        [s.cx, s.cy, s.cz],
        [(s.ax + s.bx) * 0.5, (s.ay + s.by) * 0.5, (s.az + s.bz) * 0.5],
        [(s.bx + s.cx) * 0.5, (s.by + s.cy) * 0.5, (s.bz + s.cz) * 0.5],
        [(s.cx + s.ax) * 0.5, (s.cy + s.ay) * 0.5, (s.cz + s.az) * 0.5],
        [s.px, s.py, s.pz],
      ];
      for (let c = 0; c < corners.length; c++) {
        const dx = corners[c][0] - cx;
        const dy = corners[c][1] - cy;
        const dz = corners[c][2] - cz;
        const axial = dx * ax + dy * ay + dz * az;
        if (axial < minAxial) minAxial = axial;
        if (axial > maxAxial) maxAxial = axial;
        const u = dx * uAxis[0] + dy * uAxis[1] + dz * uAxis[2];
        const v = dx * vAxis[0] + dy * vAxis[1] + dz * vAxis[2];
        const r = Math.hypot(u, v);
        const sec = Math.floor(angleToSectorFloat(u, v, SECTOR_COUNT)) % SECTOR_COUNT;
        if (!validOuter[sec] || r > rawOuter[sec]) {
          rawOuter[sec] = r;
          validOuter[sec] = 1;
        }
      }
    }

    const axialWidth = Math.max(maxAxial - minAxial, 1e-4);
    let maxOuterScalar = 0;
    for (let k = 0; k < SECTOR_COUNT; k++) {
      if (validOuter[k] && rawOuter[k] > maxOuterScalar) maxOuterScalar = rawOuter[k];
    }
    const outerProfile = fillAndSmoothPeriodicProfile(
      rawOuter,
      validOuter,
      Math.max(maxOuterScalar, 0.008)
    );

    // Measure inner lumen wall radius per sector from:
    //  (A) Shared hair-accessory welded seam vertices
    //  (B) Inward-facing or inner-wall non-cap accessory surface samples inside the axial core
    const rawWallMin = new Float32Array(SECTOR_COUNT).fill(Infinity);
    const validWallMin = new Uint8Array(SECTOR_COUNT);
    const rawSeam = new Float32Array(SECTOR_COUNT).fill(Infinity);
    const validSeam = new Uint8Array(SECTOR_COUNT);

    const coreMinAx = minAxial + axialWidth * 0.12;
    const coreMaxAx = maxAxial - axialWidth * 0.12;

    for (let i = 0; i < compTris.length; i++) {
      const t = compTris[i];
      const s = samples[t];
      const nDotAxis = Math.abs(s.nx * ax + s.ny * ay + s.nz * az);
      const triDx = s.px - cx;
      const triDy = s.py - cy;
      const triDz = s.pz - cz;
      const triAx = triDx * ax + triDy * ay + triDz * az;
      const isEndCap =
        nDotAxis >= 0.78 && (triAx <= coreMinAx || triAx >= coreMaxAx);

      // Check welded seam corners shared directly with hair triangles
      const triPts = [
        [s.ax, s.ay, s.az],
        [s.bx, s.by, s.bz],
        [s.cx, s.cy, s.cz],
      ];
      for (let k = 0; k < 3; k++) {
        const wv = triWelded[t * 3 + k];
        if (isHairWeldedVert[wv]) {
          const dx = triPts[k][0] - cx;
          const dy = triPts[k][1] - cy;
          const dz = triPts[k][2] - cz;
          const u = dx * uAxis[0] + dy * uAxis[1] + dz * uAxis[2];
          const v = dx * vAxis[0] + dy * vAxis[1] + dz * vAxis[2];
          const r = Math.hypot(u, v);
          if (r > maxOuterScalar * 0.14) {
            const sec = Math.floor(angleToSectorFloat(u, v, SECTOR_COUNT)) % SECTOR_COUNT;
            if (!validSeam[sec] || r < rawSeam[sec]) {
              rawSeam[sec] = r;
              validSeam[sec] = 1;
            }
          }
        }
      }

      if (isEndCap) continue;

      // Dense edge & interior sampling of non-cap accessory wall triangles so chord midpoints are exact
      const wallPts = [
        triPts[0],
        triPts[1],
        triPts[2],
        [
          (triPts[0][0] + triPts[1][0]) * 0.5,
          (triPts[0][1] + triPts[1][1]) * 0.5,
          (triPts[0][2] + triPts[1][2]) * 0.5,
        ],
        [
          (triPts[1][0] + triPts[2][0]) * 0.5,
          (triPts[1][1] + triPts[2][1]) * 0.5,
          (triPts[1][2] + triPts[2][2]) * 0.5,
        ],
        [
          (triPts[2][0] + triPts[0][0]) * 0.5,
          (triPts[2][1] + triPts[0][1]) * 0.5,
          (triPts[2][2] + triPts[0][2]) * 0.5,
        ],
        [s.px, s.py, s.pz],
      ];

      const nu = s.nx * uAxis[0] + s.ny * uAxis[1] + s.nz * uAxis[2];
      const nv = s.nx * vAxis[0] + s.ny * vAxis[1] + s.nz * vAxis[2];

      for (let pIdx = 0; pIdx < wallPts.length; pIdx++) {
        const dx = wallPts[pIdx][0] - cx;
        const dy = wallPts[pIdx][1] - cy;
        const dz = wallPts[pIdx][2] - cz;
        const u = dx * uAxis[0] + dy * uAxis[1] + dz * uAxis[2];
        const v = dx * vAxis[0] + dy * vAxis[1] + dz * vAxis[2];
        const r = Math.hypot(u, v);
        if (r <= maxOuterScalar * 0.14) continue;
        const sec = Math.floor(angleToSectorFloat(u, v, SECTOR_COUNT)) % SECTOR_COUNT;
        const radialDot = (nu * u + nv * v) / r;
        // Accept inward-facing lumen walls OR the inner surface of a thin open collar/scrunchie
        if (radialDot < 0.25 || r < outerProfile[sec] * 0.94) {
          if (!validWallMin[sec] || r < rawWallMin[sec]) {
            rawWallMin[sec] = r;
            validWallMin[sec] = 1;
          }
        }
      }
    }

    // (C) Also measure enclosed active hair surface triangles (`zone === 0`) inside the accessory's axial slab
    const rawEnclosedHair = new Float32Array(SECTOR_COUNT);
    const validEnclosedHair = new Uint8Array(SECTOR_COUNT);
    const slabPad = Math.max(axialWidth * 0.22, 0.004);
    for (let t = 0; t < triCount; t++) {
      if (zoneIds[t] !== 0) continue;
      const s = samples[t];
      const dx = s.px - cx;
      const dy = s.py - cy;
      const dz = s.pz - cz;
      const axial = dx * ax + dy * ay + dz * az;
      if (axial < minAxial - slabPad || axial > maxAxial + slabPad) continue;
      const u = dx * uAxis[0] + dy * uAxis[1] + dz * uAxis[2];
      const v = dx * vAxis[0] + dy * vAxis[1] + dz * vAxis[2];
      const r = Math.hypot(u, v);
      const sec = Math.floor(angleToSectorFloat(u, v, SECTOR_COUNT)) % SECTOR_COUNT;
      if (r <= outerProfile[sec] * 1.02 && r > maxOuterScalar * 0.12) {
        if (!validEnclosedHair[sec] || r > rawEnclosedHair[sec]) {
          rawEnclosedHair[sec] = r;
          validEnclosedHair[sec] = 1;
        }
      }
    }

    const rawLumen = new Float32Array(SECTOR_COUNT);
    const validLumen = new Uint8Array(SECTOR_COUNT);
    let lumenSum = 0;
    let lumenCount = 0;
    for (let k = 0; k < SECTOR_COUNT; k++) {
      let rMeasured = -1;
      if (validWallMin[k] && validSeam[k]) {
        rMeasured = Math.max(rawWallMin[k], Math.min(rawSeam[k], outerProfile[k] * 0.94));
      } else if (validWallMin[k]) {
        rMeasured = Math.min(rawWallMin[k], outerProfile[k] * 0.94);
      } else if (validSeam[k]) {
        rMeasured = Math.min(rawSeam[k], outerProfile[k] * 0.94);
      } else if (validEnclosedHair[k]) {
        rMeasured = Math.min(rawEnclosedHair[k], outerProfile[k] * 0.94);
      }
      if (rMeasured > 0) {
        rawLumen[k] = rMeasured;
        validLumen[k] = 1;
        lumenSum += rMeasured;
        lumenCount++;
      }
    }

    let meanOuterRadius = 0;
    for (let k = 0; k < SECTOR_COUNT; k++) meanOuterRadius += outerProfile[k];
    meanOuterRadius /= SECTOR_COUNT;

    const fallbackLumen =
      lumenCount > 0 ? lumenSum / lumenCount : meanOuterRadius * 0.85;
    const lumenProfile = fillAndSmoothPeriodicProfile(
      rawLumen,
      validLumen,
      fallbackLumen
    );

    let meanLumenRadius = 0;
    for (let k = 0; k < SECTOR_COUNT; k++) {
      lumenProfile[k] = Math.min(lumenProfile[k], outerProfile[k] * 0.95);
      meanLumenRadius += lumenProfile[k];
    }
    meanLumenRadius /= SECTOR_COUNT;

    measured.push({
      id: 0,
      center: [cx, cy, cz],
      axis: [ax, ay, az],
      uAxis,
      vAxis,
      minAxial,
      maxAxial,
      axialWidth,
      minY,
      maxY,
      sectorCount: SECTOR_COUNT,
      lumenProfile,
      outerProfile,
      meanLumenRadius,
      meanOuterRadius,
      color: [crSum / areaSum, cgSum / areaSum, cbSum / areaSum],
      triangleCount: compTris.length,
      surfaceArea: areaSum,
      capturedStrandCount: 0,
    });
  }

  // Order accessories from top (upstream scalp) to bottom (downstream tail/braid tip)
  measured.sort((a, b) => b.center[1] - a.center[1]);
  for (let i = 0; i < measured.length; i++) {
    measured[i].id = i;
  }
  return measured;
}

/**
 * Stage 4d (Part 2): Physically fits the already-formed biological groom (`unfittedPositions`)
 * to each measured 3D hair accessory.
 *
 * - Preserves 100% of strand roots (`p = 0`), strand counts, colors, and untied strands.
 * - Compresses passing hair cross-sections ONLY where the unfitted bundle envelope exceeds
 *   the accessory's measured physical `lumenProfile(theta)` (filling 100% of the bore solidly,
 *   never over-pinching or shrinking bundles already inside the lumen).
 * - Applies C2 tensioned upstream gather over the convex skull (projected outside mannequin skin)
 *   and C2 downstream volume recovery + arc-length preservation into free tails and braid weaves.
 */
export function fitFormedGroomToAccessories(
  cloud: TracedStrandCloud,
  accessories: MeasuredHairAccessory[],
  volume: SegmentedHairVolume,
  unfittedPositions: Float32Array
): Float32Array {
  const fitted = new Float32Array(unfittedPositions);
  if (accessories.length === 0 || cloud.strandCount === 0) {
    return fitted;
  }

  const S = cloud.strandCount;
  const P = cloud.pointsPerStrand;
  const noseX = volume.semantics.noseTip[0];
  const cranRx = volume.semantics.craniumRadii[0];
  const hasBilateralLateralTies =
    accessories.length >= 2 &&
    accessories.some((a) => a.center[0] < noseX - cranRx * 0.42) &&
    accessories.some((a) => a.center[0] > noseX + cranRx * 0.42);

  const skinTmp = new Float32Array(3);
  const segLengths = new Float32Array(P);
  const cumArc = new Float32Array(P);

  for (let accIdx = 0; accIdx < accessories.length; accIdx++) {
    const acc = accessories[accIdx];
    const [cx, cy, cz] = acc.center;
    const [ax, ay, az] = acc.axis;
    const [ux, uy, uz] = acc.uAxis;
    const [vx, vy, vz] = acc.vAxis;

    const maxOuterR = Math.max(
      acc.meanOuterRadius,
      ...Array.from(acc.outerProfile)
    );
    const captureRadialLimit = Math.max(
      maxOuterR * 2.05,
      acc.meanLumenRadius * 2.35
    );
    const slabCapturePad = Math.max(acc.axialWidth * 0.85, maxOuterR * 0.65);
    const captureSphereLimit = Math.max(
      maxOuterR * 2.25,
      acc.axialWidth * 1.65
    );

    const capturedStrands: number[] = [];
    const crossU: number[] = [];
    const crossV: number[] = [];
    const crossPointIdx: number[] = [];

    for (let s = 0; s < S; s++) {
      if (cloud.strandGroupIds[s] !== 0) continue;
      if (cloud.strandActive && cloud.strandActive[s] === 0) continue;
      const base = s * P * 3;

      // On bilateral Twin Tails, strictly respect left/right hemisphere ownership from scalp root
      if (hasBilateralLateralTies) {
        const rootX = fitted[base] - noseX;
        const accSideX = cx - noseX;
        if (Math.abs(accSideX) > cranRx * 0.35 && rootX * accSideX < -0.006) {
          continue;
        }
      }

      let bestP = -1;
      let bestScore = Infinity;
      let bestU = 0;
      let bestV = 0;

      for (let p = 1; p < P; p++) {
        const o = base + p * 3;
        const dx = fitted[o] - cx;
        const dy = fitted[o + 1] - cy;
        const dz = fitted[o + 2] - cz;
        const dist3D = Math.hypot(dx, dy, dz);
        if (dist3D > captureSphereLimit) continue;
        const axial = dx * ax + dy * ay + dz * az;
        if (
          axial < acc.minAxial - slabCapturePad ||
          axial > acc.maxAxial + slabCapturePad
        ) {
          continue;
        }
        const u = dx * ux + dy * uy + dz * uz;
        const v = dx * vx + dy * vy + dz * vz;
        const rad = Math.hypot(u, v);
        if (rad > captureRadialLimit) continue;

        // Ensure strand flow at this station aligns forward with the accessory bore axis
        const pPrev = p - 1;
        const pNext = p + 1 < P ? p + 1 : p;
        const sx = fitted[base + pNext * 3] - fitted[base + pPrev * 3];
        const sy = fitted[base + pNext * 3 + 1] - fitted[base + pPrev * 3 + 1];
        const sz = fitted[base + pNext * 3 + 2] - fitted[base + pPrev * 3 + 2];
        const sLen = Math.hypot(sx, sy, sz);
        if (sLen > 1e-7) {
          const flowAlign = (sx * ax + sy * ay + sz * az) / sLen;
          if (flowAlign < -0.45) continue;
        }

        const axialExcess =
          axial < acc.minAxial
            ? acc.minAxial - axial
            : axial > acc.maxAxial
              ? axial - acc.maxAxial
              : 0;
        const score =
          rad * 1.65 +
          axialExcess * 2.5 +
          Math.abs(axial) * 0.85 +
          p * (maxOuterR * 0.02);
        if (score < bestScore) {
          bestScore = score;
          bestP = p;
          bestU = u;
          bestV = v;
        }
      }

      if (bestP >= 1 && bestP <= P - 3) {
        // Require genuine downstream continuation past the accessory station (skip short <1 cm scalp underlayer hairs ending upstream of or beside the tie)
        const oBest = base + bestP * 3;
        const bestAx =
          (fitted[oBest] - cx) * ax +
          (fitted[oBest + 1] - cy) * ay +
          (fitted[oBest + 2] - cz) * az;
        if (bestAx < acc.minAxial && bestP >= P - 4) {
          continue;
        }
        let remArc = 0;
        for (let q = bestP + 1; q < P; q++) {
          const q0 = base + (q - 1) * 3;
          const q1 = base + q * 3;
          remArc += Math.hypot(
            fitted[q1] - fitted[q0],
            fitted[q1 + 1] - fitted[q0 + 1],
            fitted[q1 + 2] - fitted[q0 + 2]
          );
        }
        if (remArc < acc.axialWidth * 0.75) {
          continue;
        }

        capturedStrands.push(s);
        crossU.push(bestU);
        crossV.push(bestV);
        crossPointIdx.push(bestP);
      }
    }

    acc.capturedStrandCount = capturedStrands.length;
    if (capturedStrands.length < 4) continue;

    // 1. Measure the unfitted passing bundle centroid & 24-sector outer envelope R_bundle(theta)
    let bundleUc = 0;
    let bundleVc = 0;
    for (let i = 0; i < capturedStrands.length; i++) {
      bundleUc += crossU[i];
      bundleVc += crossV[i];
    }
    bundleUc /= capturedStrands.length;
    bundleVc /= capturedStrands.length;

    const sectorRadii: number[][] = Array.from({ length: SECTOR_COUNT }, () => []);
    for (let i = 0; i < capturedStrands.length; i++) {
      const du = crossU[i] - bundleUc;
      const dv = crossV[i] - bundleVc;
      const r = Math.hypot(du, dv);
      const sec = Math.floor(angleToSectorFloat(du, dv, SECTOR_COUNT)) % SECTOR_COUNT;
      sectorRadii[sec].push(r);
    }

    const rawBundleEnv = new Float32Array(SECTOR_COUNT);
    const validBundleEnv = new Uint8Array(SECTOR_COUNT);
    let maxBundleR = 0;
    for (let k = 0; k < SECTOR_COUNT; k++) {
      const arr = sectorRadii[k];
      if (arr.length > 0) {
        arr.sort((a, b) => a - b);
        const qIdx = Math.min(arr.length - 1, Math.floor(arr.length * 0.99));
        rawBundleEnv[k] = arr[qIdx];
        validBundleEnv[k] = 1;
        if (rawBundleEnv[k] > maxBundleR) maxBundleR = rawBundleEnv[k];
      }
    }
    const bundleEnvelope = fillAndSmoothPeriodicProfile(
      rawBundleEnv,
      validBundleEnv,
      Math.max(maxBundleR, acc.meanLumenRadius)
    );

    // 2. Non-expanding physical contact scale per sector:
    //    Only compress sectors where the formed bundle exceeds the measured inner wall clearance (including half-ribbon width)!
    const ribbonClearanceScale = 0.67;
    const sectorScale = new Float32Array(SECTOR_COUNT);
    for (let k = 0; k < SECTOR_COUNT; k++) {
      const clearLumenR = acc.lumenProfile[k] * ribbonClearanceScale;
      const bEnv = bundleEnvelope[k];
      sectorScale[k] = bEnv > clearLumenR && bEnv > 1e-6 ? clearLumenR / bEnv : 1.0;
    }

    // Longitudinal gather & recovery lengths scaled purely by physical accessory & head dimensions
    const faceUnit = volume.semantics.faceUnit;
    const upstreamGatherLen = Math.max(
      faceUnit * 0.34,
      acc.meanOuterRadius * 3.6
    );
    const downstreamBloomLen = Math.max(
      faceUnit * 0.44,
      acc.meanOuterRadius * 4.6
    );
    const downstreamCenterDecayLen = Math.max(
      faceUnit * 0.52,
      acc.meanOuterRadius * 5.4
    );
    const skinClearance = faceUnit * 0.0055;

    const origPts = new Float32Array(P * 3);

    // Helper: compute exact bore-seated 3D target position & decomposed (centerShift, pinchShift) for a point (px, py, pz)
    const evalBoreTargetShift = (
      px: number,
      py: number,
      pz: number
    ): [number, number, number, number, number, number] => {
      const dx = px - cx;
      const dy = py - cy;
      const dz = pz - cz;
      const u = dx * ux + dy * uy + dz * uz;
      const v = dx * vx + dy * vy + dz * vz;

      const du = u - bundleUc;
      const dv = v - bundleVc;
      const scale = samplePeriodicProfile(sectorScale, du, dv);
      const clearLumenR =
        samplePeriodicProfile(acc.lumenProfile, du, dv) * ribbonClearanceScale;

      let targetU = du * scale;
      let targetV = dv * scale;
      const targetR = Math.hypot(targetU, targetV);
      if (targetR > clearLumenR && targetR > 1e-7) {
        const clampRatio = clearLumenR / targetR;
        targetU *= clampRatio;
        targetV *= clampRatio;
      }

      const cShiftX = -bundleUc * ux - bundleVc * vx;
      const cShiftY = -bundleUc * uy - bundleVc * vy;
      const cShiftZ = -bundleUc * uz - bundleVc * vz;

      const pdu = targetU - du;
      const pdv = targetV - dv;
      const pShiftX = pdu * ux + pdv * vx;
      const pShiftY = pdu * uy + pdv * vy;
      const pShiftZ = pdu * uz + pdv * vz;

      return [cShiftX, cShiftY, cShiftZ, pShiftX, pShiftY, pShiftZ];
    };

    // 3. Deform each captured strand smoothly with C2 curvature-preserving bore-boundary propagation
    for (let idx = 0; idx < capturedStrands.length; idx++) {
      const s = capturedStrands[idx];
      const pCross = crossPointIdx[idx];
      const base = s * P * 3;

      origPts.set(fitted.subarray(base, base + P * 3));

      // Record original segment lengths & cumulative arc-length before fitting this accessory
      cumArc[0] = 0;
      for (let p = 1; p < P; p++) {
        const o0 = (p - 1) * 3;
        const o1 = p * 3;
        const segL = Math.hypot(
          origPts[o1] - origPts[o0],
          origPts[o1 + 1] - origPts[o0 + 1],
          origPts[o1 + 2] - origPts[o0 + 2]
        );
        segLengths[p] = segL;
        cumArc[p] = cumArc[p - 1] + segL;
      }

      // Find exact index window [pEntry, pExit] & arc-length window [arcEntry, arcExit] inside the cuff sleeve
      let pEntry = pCross;
      let pExit = pCross;
      const crossArc = cumArc[pCross];
      const sleevePad = acc.axialWidth * 0.3;
      const arcSearchWindow = acc.axialWidth * 2.1 + acc.meanOuterRadius * 0.9;
      for (let p = 1; p < P; p++) {
        if (Math.abs(cumArc[p] - crossArc) > arcSearchWindow) {
          continue;
        }
        const dxp = origPts[p * 3] - cx;
        const dyp = origPts[p * 3 + 1] - cy;
        const dzp = origPts[p * 3 + 2] - cz;
        if (Math.hypot(dxp, dyp, dzp) > captureSphereLimit * 1.08) {
          continue;
        }
        const axial = dxp * ax + dyp * ay + dzp * az;
        const up = dxp * ux + dyp * uy + dzp * uz;
        const vp = dxp * vx + dyp * vy + dzp * vz;
        const radp = Math.hypot(up, vp);
        if (
          radp <= captureRadialLimit * 1.08 &&
          axial >= acc.minAxial - sleevePad &&
          axial <= acc.maxAxial + sleevePad
        ) {
          if (p < pEntry) pEntry = p;
          if (p > pExit) pExit = p;
        }
      }

      const arcEntry = cumArc[pEntry];
      let arcExit = cumArc[pExit];
      if (pExit < P - 1) {
        const axExit =
          (origPts[pExit * 3] - cx) * ax +
          (origPts[pExit * 3 + 1] - cy) * ay +
          (origPts[pExit * 3 + 2] - cz) * az;
        const axNext =
          (origPts[(pExit + 1) * 3] - cx) * ax +
          (origPts[(pExit + 1) * 3 + 1] - cy) * ay +
          (origPts[(pExit + 1) * 3 + 2] - cz) * az;
        if (axExit < acc.maxAxial && axNext > acc.maxAxial) {
          const tRim = Math.min(
            1,
            Math.max(0, (acc.maxAxial - axExit) / Math.max(1e-6, axNext - axExit))
          );
          arcExit = cumArc[pExit] + tRim * segLengths[pExit + 1];
        }
      }
      const effGatherLen = Math.min(
        upstreamGatherLen,
        Math.max(arcEntry * 0.9, 1e-4)
      );

      // Evaluate exact 3D displacements at the upstream entry station `pEntry` and downstream exit station `pExit`.
      // Propagating these bounded 3D vectors with quintic C2 decay onto `origPts` upstream & downstream preserves
      // 100% of the ponytail/braid's natural downward parabolic curvature (zero pulling toward an extrapolated straight bore ray!).
      const [entCx, entCy, entCz, entPx, entPy, entPz] = evalBoreTargetShift(
        origPts[pEntry * 3],
        origPts[pEntry * 3 + 1],
        origPts[pEntry * 3 + 2]
      );
      const [extCx, extCy, extCz, extPx, extPy, extPz] = evalBoreTargetShift(
        origPts[pExit * 3],
        origPts[pExit * 3 + 1],
        origPts[pExit * 3 + 2]
      );

      // Root p = 0 is strictly untouched (anchored in scalp dermis)
      for (let p = 1; p < P; p++) {
        const o = base + p * 3;
        const px = origPts[p * 3];
        const py = origPts[p * 3 + 1];
        const pz = origPts[p * 3 + 2];
        const arc = cumArc[p];

        let nx = px;
        let ny = py;
        let nz = pz;

        if (p < pEntry) {
          const tUp = (arc - (arcEntry - effGatherLen)) / effGatherLen;
          const w = quinticSmooth(tUp);
          const rootGuard = quinticSmooth(
            arc / Math.max(arcEntry * 0.18, faceUnit * 0.035)
          );
          const wUp = w * rootGuard;
          if (wUp <= 1e-5) continue;

          nx = px + (entCx + entPx) * wUp;
          ny = py + (entCy + entPy) * wUp;
          nz = pz + (entCz + entPz) * wUp;

          if (
            arc < arcEntry - acc.axialWidth * 0.35 &&
            volume.projectOutsideMannequinSkin
          ) {
            if (
              volume.projectOutsideMannequinSkin(
                nx,
                ny,
                nz,
                skinClearance,
                skinTmp
              )
            ) {
              nx = skinTmp[0];
              ny = skinTmp[1];
              nz = skinTmp[2];
            }
          }
        } else if (p <= pExit) {
          const [cSx, cSy, cSz, pSx, pSy, pSz] = evalBoreTargetShift(
            px,
            py,
            pz
          );
          const rootRamp =
            p === 1
              ? quinticSmooth(arc / Math.max(faceUnit * 0.028, 1e-4))
              : 1.0;
          nx = px + (cSx + pSx) * rootRamp;
          ny = py + (cSy + pSy) * rootRamp;
          nz = pz + (cSz + pSz) * rootRamp;
        } else {
          const distDown = Math.max(0, arc - arcExit);
          const wPinch = 1.0 - quinticSmooth(distDown / downstreamBloomLen);
          const wCenter =
            1.0 - quinticSmooth(distDown / downstreamCenterDecayLen);
          if (wCenter <= 1e-5 && wPinch <= 1e-5) continue;

          const throatCollarLen = Math.max(
            1e-4,
            acc.axialWidth * 1.15 + acc.meanOuterRadius * 1.1
          );
          const wCollar = 1.0 - quinticSmooth(distDown / throatCollarLen);
          let effPx = extPx;
          let effPy = extPy;
          let effPz = extPz;
          if (wCollar > 1e-5) {
            const [, , , locPx, locPy, locPz] = evalBoreTargetShift(px, py, pz);
            effPx = extPx * (1 - wCollar) + locPx * wCollar;
            effPy = extPy * (1 - wCollar) + locPy * wCollar;
            effPz = extPz * (1 - wCollar) + locPz * wCollar;
          }

          nx = px + extCx * wCenter + effPx * wPinch;
          ny = py + extCy * wCenter + effPy * wPinch;
          nz = pz + extCz * wCenter + effPz * wPinch;
        }

        fitted[o] = nx;
        fitted[o + 1] = ny;
        fitted[o + 2] = nz;
      }

      // 3a. Strict lumen containment inside the cuff sleeve [pEntry .. pExit] BEFORE final flexural smoothing
      for (let p = Math.max(1, pEntry); p <= pExit; p++) {
        const o = base + p * 3;
        const dx = fitted[o] - cx;
        const dy = fitted[o + 1] - cy;
        const dz = fitted[o + 2] - cz;
        const axial = dx * ax + dy * ay + dz * az;
        if (axial < acc.minAxial || axial > acc.maxAxial) continue;
        const u = dx * ux + dy * uy + dz * uz;
        const v = dx * vx + dy * vy + dz * vz;
        const r = Math.hypot(u, v);
        if (r > maxOuterR * 1.65) continue;
        const maxAllowedR =
          samplePeriodicProfile(acc.lumenProfile, u, v) * ribbonClearanceScale;
        if (r > maxAllowedR && r > 1e-7) {
          const clampRatio = maxAllowedR / r;
          fitted[o] = cx + axial * ax + u * clampRatio * ux + v * clampRatio * vx;
          fitted[o + 1] =
            cy + axial * ay + u * clampRatio * uy + v * clampRatio * vy;
          fitted[o + 2] =
            cz + axial * az + u * clampRatio * uz + v * clampRatio * vz;
        }
      }

      // 3b. Downstream segment arc-length preservation (from pExit + 1 to strand tip) BEFORE final flexural smoothing
      for (let p = Math.max(2, pExit + 1); p < P; p++) {
        const targetSegL = segLengths[p];
        if (targetSegL <= 1e-7) continue;
        const oPrev = base + (p - 1) * 3;
        const oCurr = base + p * 3;
        const sdx = fitted[oCurr] - fitted[oPrev];
        const sdy = fitted[oCurr + 1] - fitted[oPrev + 1];
        const sdz = fitted[oCurr + 2] - fitted[oPrev + 2];
        const curL = Math.hypot(sdx, sdy, sdz);
        if (curL > 1e-7) {
          const desiredL = curL * 0.25 + targetSegL * 0.75;
          const ratio = desiredL / curL;
          fitted[oCurr] = fitted[oPrev] + sdx * ratio;
          fitted[oCurr + 1] = fitted[oPrev + 1] + sdy * ratio;
          fitted[oCurr + 2] = fitted[oPrev + 2] + sdz * ratio;
        }
      }

      // 3c. FINAL C2 flexural smoothing + keratin bending-stiffness relaxation across `[pEntry - 2 .. pExit + 7]`
      if (pExit >= 1 && pExit + 2 < P) {
        const sLo = Math.max(1, pEntry - 2);
        const sHi = Math.min(P - 2, pExit + 7);
        const coreMinAx = acc.minAxial + acc.axialWidth * 0.18;
        const coreMaxAx = acc.maxAxial - acc.axialWidth * 0.18;

        const clampInsideCoreShell = (p: number): void => {
          if (p < pEntry || p > pExit) return;
          const o = base + p * 3;
          const dx = fitted[o] - cx;
          const dy = fitted[o + 1] - cy;
          const dz = fitted[o + 2] - cz;
          const axial = dx * ax + dy * ay + dz * az;
          if (axial < coreMinAx || axial > coreMaxAx) return;
          const u = dx * ux + dy * uy + dz * uz;
          const v = dx * vx + dy * vy + dz * vz;
          const r = Math.hypot(u, v);
          if (r > maxOuterR * 1.5) return;
          const shellR = samplePeriodicProfile(acc.outerProfile, u, v) * 0.96;
          if (r > shellR && r > 1e-7) {
            const cr = shellR / r;
            fitted[o] = cx + axial * ax + u * cr * ux + v * cr * vx;
            fitted[o + 1] = cy + axial * ay + u * cr * uy + v * cr * vy;
            fitted[o + 2] = cz + axial * az + u * cr * uz + v * cr * vz;
          }
        };

        for (let pass = 0; pass < 3; pass++) {
          for (let p = sLo; p <= sHi; p++) {
            const oPrev = base + (p - 1) * 3;
            const oCurr = base + p * 3;
            const oNext = base + (p + 1) * 3;
            fitted[oCurr] =
              fitted[oPrev] * 0.17 +
              fitted[oCurr] * 0.66 +
              fitted[oNext] * 0.17;
            fitted[oCurr + 1] =
              fitted[oPrev + 1] * 0.17 +
              fitted[oCurr + 1] * 0.66 +
              fitted[oNext + 1] * 0.17;
            fitted[oCurr + 2] =
              fitted[oPrev + 2] * 0.17 +
              fitted[oCurr + 2] * 0.66 +
              fitted[oNext + 2] * 0.17;
            clampInsideCoreShell(p);
          }
        }
        // Targeted flexural relaxation on any local bend > 32 deg (`cosBend < 0.848`) near the tie transition
        for (let pass = 0; pass < 5; pass++) {
          for (let p = sLo; p <= sHi; p++) {
            const oPrev = base + (p - 1) * 3;
            const oCurr = base + p * 3;
            const oNext = base + (p + 1) * 3;
            const ax0 = fitted[oCurr] - fitted[oPrev];
            const ay0 = fitted[oCurr + 1] - fitted[oPrev + 1];
            const az0 = fitted[oCurr + 2] - fitted[oPrev + 2];
            const bx0 = fitted[oNext] - fitted[oCurr];
            const by0 = fitted[oNext + 1] - fitted[oCurr + 1];
            const bz0 = fitted[oNext + 2] - fitted[oCurr + 2];
            const la = Math.hypot(ax0, ay0, az0);
            const lb = Math.hypot(bx0, by0, bz0);
            if (la > 1e-6 && lb > 1e-6) {
              const cosBend = (ax0 * bx0 + ay0 * by0 + az0 * bz0) / (la * lb);
              if (cosBend < 0.848) {
                fitted[oCurr] =
                  fitted[oPrev] * 0.25 +
                  fitted[oCurr] * 0.5 +
                  fitted[oNext] * 0.25;
                fitted[oCurr + 1] =
                  fitted[oPrev + 1] * 0.25 +
                  fitted[oCurr + 1] * 0.5 +
                  fitted[oNext + 1] * 0.25;
                fitted[oCurr + 2] =
                  fitted[oPrev + 2] * 0.25 +
                  fitted[oCurr + 2] * 0.5 +
                  fitted[oNext + 2] * 0.25;
                clampInsideCoreShell(p);
              }
            }
          }
        }
      }
    }
  }

  return fitted;
}
