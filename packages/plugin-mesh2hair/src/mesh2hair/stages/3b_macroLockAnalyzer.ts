import * as THREE from 'three';
import type {
  AnalyzedSurface,
  ExtractedMacroLock,
  FacialSemanticAnalysis,
  MacroLockDecomposition,
  RigidCuffAnchor,
  SurfaceSample,
  TiedGatherHub,
} from '../types';

// Harmonious muted studio palette inspired by @uni15g procedural macro-lock visualization
const LOCK_PREVIEW_PALETTE: [number, number, number][] = [
  [0.84, 0.48, 0.58], // dusty rose
  [0.48, 0.72, 0.54], // sage olive
  [0.54, 0.56, 0.82], // periwinkle lavender
  [0.88, 0.62, 0.42], // warm apricot
  [0.42, 0.74, 0.76], // muted teal
  [0.78, 0.52, 0.76], // orchid plum
  [0.74, 0.76, 0.44], // chartreuse moss
  [0.86, 0.46, 0.44], // coral terracotta
  [0.48, 0.66, 0.86], // cerulean slate
  [0.84, 0.72, 0.48], // ochre sand
];

const GRID_BUCKETS = 16384;
const GRID_MASK = GRID_BUCKETS - 1;

function hashGrid3D(ix: number, iy: number, iz: number): number {
  return (
    (Math.imul(ix, 73856093) ^
      Math.imul(iy, 19349663) ^
      Math.imul(iz, 83492791)) &
    GRID_MASK
  );
}

function smoothstepMacro(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0 || 1e-6)));
  return t * t * (3 - 2 * t);
}

/**
 * Exact closest point on 3D triangle (A, B, C) to query point P (zero heap allocations).
 */
function closestPointOnTriangle(
  px: number,
  py: number,
  pz: number,
  s: SurfaceSample,
  out: Float64Array
): number {
  const ax = s.ax,
    ay = s.ay,
    az = s.az;
  const bx = s.bx,
    by = s.by,
    bz = s.bz;
  const cx = s.cx,
    cy = s.cy,
    cz = s.cz;

  const abx = bx - ax,
    aby = by - ay,
    abz = bz - az;
  const acx = cx - ax,
    acy = cy - ay,
    acz = cz - az;
  const apx = px - ax,
    apy = py - ay,
    apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    out[0] = ax;
    out[1] = ay;
    out[2] = az;
    return apx * apx + apy * apy + apz * apz;
  }

  const bpx = px - bx,
    bpy = py - by,
    bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    out[0] = bx;
    out[1] = by;
    out[2] = bz;
    return bpx * bpx + bpy * bpy + bpz * bpz;
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3 || 1);
    const qx = ax + v * abx;
    const qy = ay + v * aby;
    const qz = az + v * abz;
    out[0] = qx;
    out[1] = qy;
    out[2] = qz;
    const dx = px - qx,
      dy = py - qy,
      dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const cpx = px - cx,
    cpy = py - cy,
    cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    out[0] = cx;
    out[1] = cy;
    out[2] = cz;
    return cpx * cpx + cpy * cpy + cpz * cpz;
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6 || 1);
    const qx = ax + w * acx;
    const qy = ay + w * acy;
    const qz = az + w * acz;
    out[0] = qx;
    out[1] = qy;
    out[2] = qz;
    const dx = px - qx,
      dy = py - qy,
      dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6) || 1);
    const qx = bx + w * (cx - bx);
    const qy = by + w * (cy - by);
    const qz = bz + w * (cz - bz);
    out[0] = qx;
    out[1] = qy;
    out[2] = qz;
    const dx = px - qx,
      dy = py - qy,
      dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const denom = 1 / (va + vb + vc || 1);
  const v = vb * denom;
  const w = vc * denom;
  const qx = ax + abx * v + acx * w;
  const qy = ay + aby * v + acy * w;
  const qz = az + abz * v + acz * w;
  out[0] = qx;
  out[1] = qy;
  out[2] = qz;
  const dx = px - qx,
    dy = py - qy,
    dz = pz - qz;
  return dx * dx + dy * dy + dz * dz;
}

interface RawTracedLock {
  /** 3D points from root to tip: length nPts * 3 */
  pts: Float32Array;
  /** Owning scalp triangle index (0..M-1) per point: length nPts */
  triIndices: Int32Array;
  nPts: number;
  arcLength: number;
}

/**
 * Stage 3b: Flow-Directed Surface-Constrained Macro-Lock Engine (`Пряди -> Длина -> Детали`).
 *
 * Works identically on both long S-curved hairstyles (`gitl hair.glb`) and
 * multi-tuft swept-back short/medium hairstyles (`Tripo-raw-head-hair-beard.glb`):
 * 1. Refines per-triangle lock tangent flow using:
 *    - Open free-hanging ribbon boundary edges (so narrow face-framing S-locks track 100% of their curve), AND
 *    - Length-adaptive Behind-the-Ear Tuck boundary & multi-ring temple diffusion (`закладывание за ухо`):
 *      hair NEVER crashes dead-end into or lays over an exposed ear cutout; on long below-neck hair it curves
 *      diagonally around and behind the ear into the posterior hair column, while on short nape-length haircuts
 *      temple locks sweep backward behind the upper-rear ear margin and terminate naturally there.
 * 2. Traces bidirectional surface-projected streamlines (`-flow` upstream to exact hairline/parting root,
 *    `+flow` downstream to sculpted lock tip) supporting swept-back pompadours (`от лба назад`).
 * 3. Partitions 100% of active scalp triangles onto `locks[0..K-1]` and smooths per-station dermal root spines.
 */
export function extractMacroLocks(
  surface: AnalyzedSurface,
  semantics: FacialSemanticAnalysis,
  activeSampleIndices: Uint32Array,
  sampleGroupIds: Uint8Array,
  inferredRootPositions: Float32Array,
  sampleCleanColors: Float32Array,
  sampleFlowDirections?: Float32Array,
  activeTriangleMask?: Uint8Array,
  cranialPolarityDirections?: Float32Array,
  dermalUnderlayerMask?: Uint8Array,
  templeUnderlayerFill = 0.85,
  cuffAnchors?: RigidCuffAnchor[],
  detachedHairMask?: Uint8Array,
  isEmptyExteriorAirBetween?: (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number
  ) => boolean,
  tiedGatherHubs?: TiedGatherHub[],
  triangleZoneIds?: Int8Array
): MacroLockDecomposition {
  const { samples, totalTriangles, triWeldedIndices, weldedPositions } =
    surface;
  const WN = weldedPositions.length / 3;
  const triangleLockIds = new Int32Array(totalTriangles).fill(-1);

  if (WN === 0 || activeSampleIndices.length === 0) {
    return { locks: [], triangleLockIds };
  }

  // Collect active outer sculpted scalp triangles (groupId === 0, excluding bare dermal underlayer skin)
  const scalpActivePosList: number[] = [];
  for (let i = 0; i < activeSampleIndices.length; i++) {
    if (sampleGroupIds[i] !== 0) continue;
    const tIdx = activeSampleIndices[i];
    if (dermalUnderlayerMask && dermalUnderlayerMask[tIdx] === 1) continue;
    scalpActivePosList.push(i);
  }

  const M = scalpActivePosList.length;
  if (M === 0) {
    return { locks: [], triangleLockIds };
  }

  const scalpActivePos = new Uint32Array(scalpActivePosList);
  const scalpTriIdx = new Uint32Array(M);
  for (let m = 0; m < M; m++) {
    scalpTriIdx[m] = activeSampleIndices[scalpActivePos[m]];
  }

  const [noseX, , noseZ] = semantics.noseTip;
  const {
    chinY,
    browY,
    foreheadHairlineY,
    faceUnit,
    craniumCenter,
    craniumRadii,
    earCenter,
    earRadii,
  } = semantics;
  const [cranCx, cranCy, cranCz] = craniumCenter;
  const [cranRx, cranRy, cranRz] = craniumRadii;
  const [earCx, earCy, earCz] = earCenter;
  const [earRx, earRy, earRz] = earRadii;
  const templeFill = THREE.MathUtils.clamp(templeUnderlayerFill, 0, 1);

  // Gender-neutral hairstyle length heuristic (based on actual posterior hair vertical span relative to chin/neck):
  // - Long below-neck hair (`ниже шеи`, male or female, e.g. `gitl hair.glb`) -> `earTuckLengthFactor ≈ 1.0`
  // - Short nape-length cut (`по затылок`, e.g. `Tripo`) -> `earTuckLengthFactor ≈ 0.08..0.25`
  const isDetachedM = new Uint8Array(M);
  let detachedCount = 0;
  let scalpMinY = Infinity;
  let scalpMaxY = -Infinity;
  let posteriorScalpMinY = Infinity;
  let lateralAttachedMinY = Infinity;
  for (let m = 0; m < M; m++) {
    const t = scalpTriIdx[m];
    const s = samples[t];
    if (detachedHairMask && detachedHairMask[t] === 1) {
      isDetachedM[m] = 1;
      detachedCount++;
    }
    if (s.py < scalpMinY) scalpMinY = s.py;
    if (s.py > scalpMaxY) scalpMaxY = s.py;
    if (s.pz <= noseZ - faceUnit * 0.28 && s.py < posteriorScalpMinY) {
      posteriorScalpMinY = s.py;
    }
    if (
      !isDetachedM[m] &&
      Math.abs(s.px - noseX) >= cranRx * 0.42 &&
      s.pz >= earCz - earRz * 1.6 &&
      s.py < lateralAttachedMinY
    ) {
      lateralAttachedMinY = s.py;
    }
  }
  const hasDetachedBraidOrTail = detachedCount > Math.max(8, M * 0.035);
  const templeIsShortSwept =
    hasDetachedBraidOrTail &&
    (!Number.isFinite(lateralAttachedMinY) ||
      lateralAttachedMinY > chinY + faceUnit * 0.04);
  const refPosteriorMinY = Number.isFinite(posteriorScalpMinY)
    ? posteriorScalpMinY
    : scalpMinY;
  const drapeBelowChinUnits =
    (chinY - refPosteriorMinY) / Math.max(0.05, faceUnit);
  const earTuckLengthFactor = smoothstepMacro(-0.08, 0.52, drapeBelowChinUnits);

  const hasTiedGatherHubs = Boolean(
    tiedGatherHubs &&
      tiedGatherHubs.length > 0 &&
      !semantics.isCustomRootPoints
  );
  const isBilateralTwinTailHubs = Boolean(
    hasTiedGatherHubs && tiedGatherHubs && tiedGatherHubs.length >= 2
  );
  const twinTailPartX =
    isBilateralTwinTailHubs && tiedGatherHubs
      ? 0.5 *
        (tiedGatherHubs[0].throatCenter[0] + tiedGatherHubs[1].throatCenter[0])
      : noseX;
  const selectTargetGatherHub = (px: number): TiedGatherHub | null => {
    if (!hasTiedGatherHubs || !tiedGatherHubs || tiedGatherHubs.length === 0) {
      return null;
    }
    if (tiedGatherHubs.length >= 2) {
      const h0 = tiedGatherHubs[0];
      const h1 = tiedGatherHubs[1];
      const leftH = h0.throatCenter[0] <= h1.throatCenter[0] ? h0 : h1;
      const rightH = h0.throatCenter[0] <= h1.throatCenter[0] ? h1 : h0;
      return px >= twinTailPartX ? rightH : leftH;
    }
    return tiedGatherHubs[0];
  };

  // Mark welded vertices touching keyed bare-skin triangles vs rigid hair-tie cuff triangles (`triangleZoneIds[t] === -2`)
  const vertTouchesKeyed = new Uint8Array(WN);
  const vertTouchesCuff = new Uint8Array(WN);
  if (triangleZoneIds) {
    for (let t = 0; t < totalTriangles; t++) {
      if (triangleZoneIds[t] === -2) {
        vertTouchesCuff[triWeldedIndices[t * 3]] = 1;
        vertTouchesCuff[triWeldedIndices[t * 3 + 1]] = 1;
        vertTouchesCuff[triWeldedIndices[t * 3 + 2]] = 1;
      }
    }
  }
  if (activeTriangleMask) {
    for (let t = 0; t < totalTriangles; t++) {
      if (
        activeTriangleMask[t] === 0 &&
        !(triangleZoneIds && triangleZoneIds[t] === -2)
      ) {
        vertTouchesKeyed[triWeldedIndices[t * 3]] = 1;
        vertTouchesKeyed[triWeldedIndices[t * 3 + 1]] = 1;
        vertTouchesKeyed[triWeldedIndices[t * 3 + 2]] = 1;
      }
    }
  } else {
    const isScalpTri = new Uint8Array(totalTriangles);
    for (let m = 0; m < M; m++) isScalpTri[scalpTriIdx[m]] = 1;
    for (let t = 0; t < totalTriangles; t++) {
      if (!isScalpTri[t] && samples[t].greenScore > 0.12) {
        vertTouchesKeyed[triWeldedIndices[t * 3]] = 1;
        vertTouchesKeyed[triWeldedIndices[t * 3 + 1]] = 1;
        vertTouchesKeyed[triWeldedIndices[t * 3 + 2]] = 1;
      }
    }
  }

  // Build welded-vertex -> incident scalp triangles CSR table
  const vertCounts = new Uint32Array(WN);
  for (let m = 0; m < M; m++) {
    const t = scalpTriIdx[m];
    vertCounts[triWeldedIndices[t * 3]]++;
    vertCounts[triWeldedIndices[t * 3 + 1]]++;
    vertCounts[triWeldedIndices[t * 3 + 2]]++;
  }
  const vertOffsets = new Uint32Array(WN + 1);
  for (let w = 0; w < WN; w++) {
    vertOffsets[w + 1] = vertOffsets[w] + vertCounts[w];
  }
  const vertScalpTris = new Uint32Array(vertOffsets[WN]);
  vertCounts.fill(0);
  for (let m = 0; m < M; m++) {
    const t = scalpTriIdx[m];
    for (let k = 0; k < 3; k++) {
      const w = triWeldedIndices[t * 3 + k];
      vertScalpTris[vertOffsets[w] + vertCounts[w]++] = m;
    }
  }

  // Detect boundary edges of the active scalp mesh (`count === 1` among scalp triangles)
  const edgeMap = new Map<number, number>(); // key -> first scalp tri m (or -2 if shared by >= 2 tris)
  for (let m = 0; m < M; m++) {
    const t = scalpTriIdx[m];
    const w0 = triWeldedIndices[t * 3];
    const w1 = triWeldedIndices[t * 3 + 1];
    const w2 = triWeldedIndices[t * 3 + 2];
    const pairs: [number, number][] = [
      [w0, w1],
      [w1, w2],
      [w2, w0],
    ];
    for (let p = 0; p < 3; p++) {
      let a = pairs[p][0];
      let b = pairs[p][1];
      if (a === b) continue;
      if (a > b) {
        const tmp = a;
        a = b;
        b = tmp;
      }
      const key = a * WN + b;
      const prev = edgeMap.get(key);
      if (prev === undefined) {
        edgeMap.set(key, m);
      } else if (prev >= 0 && prev !== m) {
        edgeMap.set(key, -2);
      }
    }
  }

  // Compute initial per-scalp-triangle directed lock flow (root -> tip)
  let lockFlow = new Float32Array(M * 3);
  const ribbonBoundaryDir = new Float32Array(M * 3);
  const hasRibbonBoundary = new Uint8Array(M);

  for (let m = 0; m < M; m++) {
    const aPos = scalpActivePos[m];
    const s = samples[scalpTriIdx[m]];
    const bfx = sampleFlowDirections ? sampleFlowDirections[aPos * 3] : s.fgx;
    const bfy = sampleFlowDirections
      ? sampleFlowDirections[aPos * 3 + 1]
      : s.fgy;
    const bfz = sampleFlowDirections
      ? sampleFlowDirections[aPos * 3 + 2]
      : s.fgz;

    let uvx = s.ftx;
    let uvy = s.fty;
    let uvz = s.ftz;
    if (uvx * bfx + uvy * bfy + uvz * bfz < 0) {
      uvx = -uvx;
      uvy = -uvy;
      uvz = -uvz;
    }

    const flowBaseW = semantics.isCustomRootPoints ? 0.86 : 0.68;
    const flowUvW = 1 - flowBaseW;
    let fx = bfx * flowBaseW + uvx * flowUvW;
    let fy = bfy * flowBaseW + uvy * flowUvW;
    let fz = bfz * flowBaseW + uvz * flowUvW;

    // Project onto smooth proxy tangent plane
    const fDotN = fx * s.pnx + fy * s.pny + fz * s.pnz;
    fx -= fDotN * s.pnx;
    fy -= fDotN * s.pny;
    fz -= fDotN * s.pnz;
    const fl = Math.hypot(fx, fy, fz);
    if (fl > 1e-5) {
      lockFlow[m * 3] = fx / fl;
      lockFlow[m * 3 + 1] = fy / fl;
      lockFlow[m * 3 + 2] = fz / fl;
    } else {
      lockFlow[m * 3] = bfx;
      lockFlow[m * 3 + 1] = bfy;
      lockFlow[m * 3 + 2] = bfz;
    }
    // On detached hanging braid lobes & brush tails, orient root-to-tip flow consistently downward while preserving diagonal weave azimuth
    if (
      isDetachedM[m] === 1 &&
      s.py < earCy + earRy * 0.55 &&
      lockFlow[m * 3 + 1] > 0.12
    ) {
      lockFlow[m * 3] = -lockFlow[m * 3];
      lockFlow[m * 3 + 1] = -lockFlow[m * 3 + 1];
      lockFlow[m * 3 + 2] = -lockFlow[m * 3 + 2];
    }
  }

  // 1. Accumulate exact free-hanging open ribbon boundary tangents (locks S-curved cards like cheek tendrils 100% onto their ribbon)
  // 2. Simultaneously collect chroma-keyed Temple & Ear-Cutout boundary tangents + inward hair-domain cushion
  //    so temple/supra-auricular locks NEVER crash dead-end into or step across an exposed ear cutout!
  const earCutoutDir = new Float32Array(M * 3);
  const earCutoutWeight = new Float32Array(M);
  const hasEarCutoutBoundary = new Uint8Array(M);

  edgeMap.forEach((ownerM, key) => {
    if (ownerM < 0) return;
    const b = key % WN;
    const a = (key - b) / WN;
    const ax = weldedPositions[a * 3];
    const ay = weldedPositions[a * 3 + 1];
    const az = weldedPositions[a * 3 + 2];
    const bx = weldedPositions[b * 3];
    const by = weldedPositions[b * 3 + 1];
    const bz = weldedPositions[b * 3 + 2];

    let ex = bx - ax;
    let ey = by - ay;
    let ez = bz - az;
    const el = Math.hypot(ex, ey, ez);
    if (el < 1e-5) return;
    ex /= el;
    ey /= el;
    ez /= el;

    // Hair-tie cuff rim edges are choke portals (not free-hanging ribbon side edges or bare-skin ear cutouts) — never deflect tangentially along cuff rims!
    if (vertTouchesCuff[a] || vertTouchesCuff[b]) {
      return;
    }

    if (!vertTouchesKeyed[a] && !vertTouchesKeyed[b]) {
      const fx = lockFlow[ownerM * 3];
      const fy = lockFlow[ownerM * 3 + 1];
      const fz = lockFlow[ownerM * 3 + 2];
      const dot = ex * fx + ey * fy + ez * fz;
      if (dot < -0.08 || (Math.abs(dot) <= 0.08 && ey > 0)) {
        ex = -ex;
        ey = -ey;
        ez = -ez;
      }

      ribbonBoundaryDir[ownerM * 3] += ex * el;
      ribbonBoundaryDir[ownerM * 3 + 1] += ey * el;
      ribbonBoundaryDir[ownerM * 3 + 2] += ez * el;
      hasRibbonBoundary[ownerM] = 1;
      return;
    }

    // Keyed skin boundary edge: check if it lies along the lateral temple / ear cutout OR (on tied scalps) lower occipital nape hairline!
    if (semantics.isCustomRootPoints) return;
    const mx = 0.5 * (ax + bx);
    const my = 0.5 * (ay + by);
    const mz = 0.5 * (az + bz);
    const sideSign = mx >= noseX ? 1 : -1;
    const hasSideEar =
      sideSign >= 0
        ? (semantics.hasExposedRightEar ?? true)
        : (semantics.hasExposedLeftEar ?? true);
    const absDx = Math.abs(mx - noseX);
    const isTiedScalpOwner = hasTiedGatherHubs && isDetachedM[ownerM] === 0;

    if (isTiedScalpOwner) {
      const isTiedEarOrTempleRim =
        hasSideEar &&
        absDx >= cranRx * 0.42 &&
        my >= chinY - faceUnit * 0.52 &&
        my <= foreheadHairlineY + faceUnit * 0.03 &&
        mz <= noseZ - faceUnit * 0.34;
      const isTiedLowerNapeRim =
        my >= chinY - faceUnit * 0.55 &&
        my <= earCy + earRy * 0.25 &&
        mz <= earCz + earRz * 0.15 &&
        (!isBilateralTwinTailHubs || Math.abs(mx - twinTailPartX) >= 0.012);
      if (!isTiedEarOrTempleRim && !isTiedLowerNapeRim) {
        return;
      }

      // Orient hairline glide tangent strictly into the tie-ward Cranial Polarity hemisphere (+Y/+tie behind ear & along nape!)
      const aPos = scalpActivePos[ownerM];
      const pcx = cranialPolarityDirections
        ? cranialPolarityDirections[aPos * 3]
        : lockFlow[ownerM * 3];
      const pcy = cranialPolarityDirections
        ? cranialPolarityDirections[aPos * 3 + 1]
        : lockFlow[ownerM * 3 + 1];
      const pcz = cranialPolarityDirections
        ? cranialPolarityDirections[aPos * 3 + 2]
        : lockFlow[ownerM * 3 + 2];
      if (ex * pcx + ey * pcy + ez * pcz < 0) {
        ex = -ex;
        ey = -ey;
        ez = -ez;
      }

      const sTri = samples[scalpTriIdx[ownerM]];
      let inX = sTri.px - mx;
      let inY = sTri.py - my;
      let inZ = sTri.pz - mz;
      const inDotE = inX * ex + inY * ey + inZ * ez;
      inX -= inDotE * ex;
      inY -= inDotE * ey;
      inZ -= inDotE * ez;
      const inDotN = inX * sTri.pnx + inY * sTri.pny + inZ * sTri.pnz;
      inX -= inDotN * sTri.pnx;
      inY -= inDotN * sTri.pny;
      inZ -= inDotN * sTri.pnz;
      const inL = Math.hypot(inX, inY, inZ);
      if (inL > 1e-5) {
        inX /= inL;
        inY /= inL;
        inZ /= inL;
        const cushion = inZ > 0.25 ? 0.08 : 0.24;
        ex = ex * (1 - cushion) + inX * cushion;
        ey = ey * (1 - cushion) + inY * cushion;
        ez = ez * (1 - cushion) + inZ * cushion;
      }

      // Blend smoothly with tie-ward polarity so lower-nape borders lift directly up into the sweep rather than running horizontally forever
      ex = ex * 0.62 + pcx * 0.38;
      ey = ey * 0.62 + pcy * 0.38;
      ez = ez * 0.62 + pcz * 0.38;

      const eDotN = ex * sTri.pnx + ey * sTri.pny + ez * sTri.pnz;
      ex -= eDotN * sTri.pnx;
      ey -= eDotN * sTri.pny;
      ez -= eDotN * sTri.pnz;
      const eNorm = Math.hypot(ex, ey, ez);
      if (eNorm < 1e-5) return;
      ex /= eNorm;
      ey /= eNorm;
      ez /= eNorm;

      earCutoutDir[ownerM * 3] += ex * el;
      earCutoutDir[ownerM * 3 + 1] += ey * el;
      earCutoutDir[ownerM * 3 + 2] += ez * el;
      hasEarCutoutBoundary[ownerM] = 1;
      return;
    }

    if (!hasSideEar) return;

    if (
      absDx < cranRx * 0.42 ||
      my < earCy - earRy * 1.25 ||
      my > foreheadHairlineY + faceUnit * 0.03 ||
      mz > noseZ - faceUnit * 0.34 ||
      mz < earCz - earRz * 1.85
    ) {
      return;
    }

    // Monotonic behind-the-ear boundary tangent orientation along temple -> ear arch -> retro-auricular sulcus:
    // - In front of / over the ear arch (`mz >= earCz - earRz * 0.72`): always progress BACKWARD (`ez < 0`), even where the arch rises upward over the helix!
    // - Behind the ear (`mz < earCz - earRz * 0.72`): always progress DOWNWARD (`ey < 0`) into the back hair column!
    const isBehindEarArch = mz < earCz - earRz * 0.72;
    if (isBehindEarArch ? ey > 0 : ez > 0) {
      ex = -ex;
      ey = -ey;
      ez = -ez;
    }

    // Add ~24% inward hair-domain normal cushion (pointing from the cutout edge into `ownerM`'s interior, away from the ear)
    // so discrete surface steps glide smoothly inside the hair sheet around the convex ear arch without stepping into the hole!
    const sTri = samples[scalpTriIdx[ownerM]];
    let inX = sTri.px - mx;
    let inY = sTri.py - my;
    let inZ = sTri.pz - mz;
    // Also bias away from the 3D ear center
    const earWorldX = noseX + sideSign * earCx;
    inX = inX * 0.65 + (mx - earWorldX) * 0.35;
    inY = inY * 0.65 + (my - earCy) * 0.35;
    inZ = inZ * 0.65 + (mz - earCz) * 0.35;
    const inDotE = inX * ex + inY * ey + inZ * ez;
    inX -= inDotE * ex;
    inY -= inDotE * ey;
    inZ -= inDotE * ez;
    const inDotN = inX * sTri.pnx + inY * sTri.pny + inZ * sTri.pnz;
    inX -= inDotN * sTri.pnx;
    inY -= inDotN * sTri.pny;
    inZ -= inDotN * sTri.pnz;
    const inL = Math.hypot(inX, inY, inZ);
    if (inL > 1e-5) {
      inX /= inL;
      inY /= inL;
      inZ /= inL;
      // Only add inward cushion if it doesn't push forward (+Z) toward the face
      const cushion = inZ > 0.25 ? 0.08 : 0.24;
      ex = ex * (1 - cushion) + inX * cushion;
      ey = ey * (1 - cushion) + inY * cushion;
      ez = ez * (1 - cushion) + inZ * cushion;
    }

    const eDotN = ex * sTri.pnx + ey * sTri.pny + ez * sTri.pnz;
    ex -= eDotN * sTri.pnx;
    ey -= eDotN * sTri.pny;
    ez -= eDotN * sTri.pnz;
    const eNorm = Math.hypot(ex, ey, ez);
    if (eNorm < 1e-5) return;
    ex /= eNorm;
    ey /= eNorm;
    ez /= eNorm;

    earCutoutDir[ownerM * 3] += ex * el;
    earCutoutDir[ownerM * 3 + 1] += ey * el;
    earCutoutDir[ownerM * 3 + 2] += ez * el;
    hasEarCutoutBoundary[ownerM] = 1;
  });

  // Blend open ribbon boundary alignment across boundary & 1-ring interior strip triangles
  for (let m = 0; m < M; m++) {
    let rx = ribbonBoundaryDir[m * 3];
    let ry = ribbonBoundaryDir[m * 3 + 1];
    let rz = ribbonBoundaryDir[m * 3 + 2];
    let blendWeight = hasRibbonBoundary[m] ? 0.76 : 0;

    if (!hasRibbonBoundary[m]) {
      const t = scalpTriIdx[m];
      const s = samples[t];
      for (let k = 0; k < 3; k++) {
        const w = triWeldedIndices[t * 3 + k];
        for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
          const nb = vertScalpTris[ptr];
          if (!hasRibbonBoundary[nb]) continue;
          const snb = samples[scalpTriIdx[nb]];
          if (s.pnx * snb.pnx + s.pny * snb.pny + s.pnz * snb.pnz < 0.4) {
            continue;
          }
          rx += ribbonBoundaryDir[nb * 3];
          ry += ribbonBoundaryDir[nb * 3 + 1];
          rz += ribbonBoundaryDir[nb * 3 + 2];
        }
      }
      if (rx * rx + ry * ry + rz * rz > 1e-9) {
        blendWeight = 0.52;
        hasRibbonBoundary[m] = 2; // 1-ring adjacent to open ribbon edge
      }
    }

    if (blendWeight > 0) {
      const rl = Math.hypot(rx, ry, rz);
      if (rl > 1e-5) {
        rx /= rl;
        ry /= rl;
        rz /= rl;
        const fx = lockFlow[m * 3];
        const fy = lockFlow[m * 3 + 1];
        const fz = lockFlow[m * 3 + 2];
        if (rx * fx + ry * fy + rz * fz < 0) {
          rx = -rx;
          ry = -ry;
          rz = -rz;
        }
        const s = samples[scalpTriIdx[m]];
        let mx = fx * (1 - blendWeight) + rx * blendWeight;
        let my = fy * (1 - blendWeight) + ry * blendWeight;
        let mz = fz * (1 - blendWeight) + rz * blendWeight;
        const mdn = mx * s.pnx + my * s.pny + mz * s.pnz;
        mx -= mdn * s.pnx;
        my -= mdn * s.pny;
        mz -= mdn * s.pnz;
        const ml = Math.hypot(mx, my, mz);
        if (ml > 1e-5) {
          lockFlow[m * 3] = mx / ml;
          lockFlow[m * 3 + 1] = my / ml;
          lockFlow[m * 3 + 2] = mz / ml;
        }
      }
    }
  }

  // Normalize Ring-0 Ear-Cutout boundary vectors and diffuse 10 topological rings inward across the temple/parietal dome
  // so parallel diagonal temple locks sweep harmoniously behind the ear (never crashing dead-end into the ear rim!)
  const interiorTuckStrength =
    (0.32 + 0.68 * templeFill) * (0.48 + 0.52 * earTuckLengthFactor);
  for (let m = 0; m < M; m++) {
    if (!hasEarCutoutBoundary[m] || hasRibbonBoundary[m] > 0) {
      hasEarCutoutBoundary[m] = 0;
      continue;
    }
    const dl = Math.hypot(
      earCutoutDir[m * 3],
      earCutoutDir[m * 3 + 1],
      earCutoutDir[m * 3 + 2]
    );
    if (dl > 1e-5) {
      earCutoutDir[m * 3] /= dl;
      earCutoutDir[m * 3 + 1] /= dl;
      earCutoutDir[m * 3 + 2] /= dl;
      // Boundary non-penetration is ALWAYS enforced so hair never lays over an exposed ear
      earCutoutWeight[m] = 0.97;
    } else {
      hasEarCutoutBoundary[m] = 0;
    }
  }

  if (!semantics.isCustomRootPoints) {
    const nextDir = new Float32Array(M * 3);
    const nextWeight = new Float32Array(M);
    for (let ring = 1; ring <= 12; ring++) {
      nextDir.set(earCutoutDir);
      nextWeight.set(earCutoutWeight);
      const decay = Math.pow(0.88, ring) * interiorTuckStrength;

      for (let m = 0; m < M; m++) {
        if (hasRibbonBoundary[m] > 0 || hasEarCutoutBoundary[m] === 1) continue;
        const t = scalpTriIdx[m];
        const s = samples[t];
        const sideSign = s.px >= noseX ? 1 : -1;
        const hasSideEar =
          sideSign >= 0
            ? (semantics.hasExposedRightEar ?? true)
            : (semantics.hasExposedLeftEar ?? true);
        if (!hasSideEar) continue;

        const absDx = Math.abs(s.px - noseX);
        const isTiedScalpM = hasTiedGatherHubs && isDetachedM[m] === 0;
        if (isTiedScalpM) {
          if (
            s.py < chinY - faceUnit * 0.55 ||
            s.py > foreheadHairlineY + faceUnit * 0.06 ||
            s.pz > noseZ - faceUnit * 0.35 ||
            (isBilateralTwinTailHubs && Math.abs(s.px - twinTailPartX) < 0.012)
          ) {
            continue;
          }
        } else {
          if (
            absDx < cranRx * 0.38 ||
            s.py < earCy - earRy * 1.15 ||
            s.py > foreheadHairlineY + faceUnit * 0.08 ||
            s.pz > noseZ - faceUnit * 0.35 ||
            s.pz < earCz - earRz * 2.05
          ) {
            continue;
          }
        }

        let accX = earCutoutDir[m * 3] * earCutoutWeight[m] * 1.5;
        let accY = earCutoutDir[m * 3 + 1] * earCutoutWeight[m] * 1.5;
        let accZ = earCutoutDir[m * 3 + 2] * earCutoutWeight[m] * 1.5;
        let maxNbW = earCutoutWeight[m];

        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[t * 3 + k];
          for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
            const nb = vertScalpTris[ptr];
            const nbW = earCutoutWeight[nb];
            if (nbW <= 1e-4) continue;
            if (isTiedScalpM && isDetachedM[nb] !== 0) continue;
            const snb = samples[scalpTriIdx[nb]];
            if (
              isTiedScalpM &&
              isBilateralTwinTailHubs &&
              (s.px - twinTailPartX) * (snb.px - twinTailPartX) <= 0
            ) {
              continue;
            }
            const nDot = s.pnx * snb.pnx + s.pny * snb.pny + s.pnz * snb.pnz;
            if (nDot < 0.36) continue;
            accX += earCutoutDir[nb * 3] * nbW * nDot;
            accY += earCutoutDir[nb * 3 + 1] * nbW * nDot;
            accZ += earCutoutDir[nb * 3 + 2] * nbW * nDot;
            if (nbW > maxNbW) maxNbW = nbW;
          }
        }

        const adn = accX * s.pnx + accY * s.pny + accZ * s.pnz;
        accX -= adn * s.pnx;
        accY -= adn * s.pny;
        accZ -= adn * s.pnz;
        const al = Math.hypot(accX, accY, accZ);
        if (al > 1e-5 && maxNbW > 1e-4) {
          nextDir[m * 3] = accX / al;
          nextDir[m * 3 + 1] = accY / al;
          nextDir[m * 3 + 2] = accZ / al;
          const heightFade =
            1 -
            smoothstepMacro(
              foreheadHairlineY - faceUnit * 0.04,
              foreheadHairlineY + faceUnit * 0.08,
              s.py
            );
          nextWeight[m] = Math.max(
            earCutoutWeight[m],
            Math.min(0.86, decay * heightFade)
          );
        }
      }
      earCutoutDir.set(nextDir);
      earCutoutWeight.set(nextWeight);
    }
  }

  const applyEarCutoutTuckField = () => {
    for (let m = 0; m < M; m++) {
      const w = earCutoutWeight[m];
      if (w <= 1e-4) continue;
      const s = samples[scalpTriIdx[m]];
      const ex = earCutoutDir[m * 3];
      const ey = earCutoutDir[m * 3 + 1];
      const ez = earCutoutDir[m * 3 + 2];
      let fx = lockFlow[m * 3];
      let fy = lockFlow[m * 3 + 1];
      let fz = lockFlow[m * 3 + 2];
      if (fx * ex + fy * ey + fz * ez < -0.15) {
        fx = -fx;
        fy = -fy;
        fz = -fz;
      }
      let mx = fx * (1 - w) + ex * w;
      let my = fy * (1 - w) + ey * w;
      let mz = fz * (1 - w) + ez * w;
      const mdn = mx * s.pnx + my * s.pny + mz * s.pnz;
      mx -= mdn * s.pnx;
      my -= mdn * s.pny;
      mz -= mdn * s.pnz;
      const ml = Math.hypot(mx, my, mz);
      if (ml > 1e-5) {
        lockFlow[m * 3] = mx / ml;
        lockFlow[m * 3 + 1] = my / ml;
        lockFlow[m * 3 + 2] = mz / ml;
      }
    }
  };

  applyEarCutoutTuckField();

  // 2 directed tangent-smoothing passes (never mixes opposite-flowing locks across partings)
  let smoothScratch = new Float32Array(M * 3);
  for (let pass = 0; pass < 2; pass++) {
    for (let m = 0; m < M; m++) {
      const t = scalpTriIdx[m];
      const s = samples[t];
      const fx = lockFlow[m * 3];
      const fy = lockFlow[m * 3 + 1];
      const fz = lockFlow[m * 3 + 2];
      let sx = fx * 2.2;
      let sy = fy * 2.2;
      let sz = fz * 2.2;

      for (let k = 0; k < 3; k++) {
        const w = triWeldedIndices[t * 3 + k];
        for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
          const nb = vertScalpTris[ptr];
          if (nb === m) continue;
          const snb = samples[scalpTriIdx[nb]];
          if (s.pnx * snb.pnx + s.pny * snb.pny + s.pnz * snb.pnz < 0.35) {
            continue;
          }
          const nfx = lockFlow[nb * 3];
          const nfy = lockFlow[nb * 3 + 1];
          const nfz = lockFlow[nb * 3 + 2];
          const fDot = fx * nfx + fy * nfy + fz * nfz;
          if (fDot > 0.2) {
            sx += nfx * fDot;
            sy += nfy * fDot;
            sz += nfz * fDot;
          }
        }
      }

      const sdn = sx * s.pnx + sy * s.pny + sz * s.pnz;
      sx -= sdn * s.pnx;
      sy -= sdn * s.pny;
      sz -= sdn * s.pnz;
      const sl = Math.hypot(sx, sy, sz);
      if (sl > 1e-5) {
        smoothScratch[m * 3] = sx / sl;
        smoothScratch[m * 3 + 1] = sy / sl;
        smoothScratch[m * 3 + 2] = sz / sl;
      } else {
        smoothScratch[m * 3] = fx;
        smoothScratch[m * 3 + 1] = fy;
        smoothScratch[m * 3 + 2] = fz;
      }
    }
    const tmp = lockFlow;
    lockFlow = smoothScratch;
    smoothScratch = tmp;
  }

  // Guarantee every attached cranial lockFlow vector stays inside a coherent anatomical sweep cone around Cranial Polarity
  if (cranialPolarityDirections) {
    const isShortMale = semantics.resolvedHairstyle === 'shortMedium';
    for (let m = 0; m < M; m++) {
      const aPos = scalpActivePos[m];
      const s = samples[scalpTriIdx[m]];
      if (isDetachedM[m] === 1) {
        if (s.py < earCy + earRy * 0.55 && lockFlow[m * 3 + 1] > 0.12) {
          lockFlow[m * 3] = -lockFlow[m * 3];
          lockFlow[m * 3 + 1] = -lockFlow[m * 3 + 1];
          lockFlow[m * 3 + 2] = -lockFlow[m * 3 + 2];
        }
        continue;
      }
      const minAttachedPolY = hasTiedGatherHubs
        ? chinY - faceUnit * 0.55
        : chinY;
      if (s.py < minAttachedPolY) continue;
      let pcx = cranialPolarityDirections[aPos * 3];
      let pcy = cranialPolarityDirections[aPos * 3 + 1];
      let pcz = cranialPolarityDirections[aPos * 3 + 2];
      // Project polarity onto local proxy tangent plane
      const pDotN = pcx * s.pnx + pcy * s.pny + pcz * s.pnz;
      pcx -= pDotN * s.pnx;
      pcy -= pDotN * s.pny;
      pcz -= pDotN * s.pnz;
      const pcl = Math.hypot(pcx, pcy, pcz);
      if (pcl > 1e-5) {
        pcx /= pcl;
        pcy /= pcl;
        pcz /= pcl;
      }

      let fx = lockFlow[m * 3];
      let fy = lockFlow[m * 3 + 1];
      let fz = lockFlow[m * 3 + 2];
      let pDot = fx * pcx + fy * pcy + fz * pcz;
      if (pDot < 0 && hasRibbonBoundary[m] === 0) {
        fx = -fx;
        fy = -fy;
        fz = -fz;
        pDot = -pDot;
      }
      if (isShortMale) {
        // Gentle hemisphere guard (~±80°) so dramatic lateral 50°–75° sculpted wave swoops are preserved intact
        const minConeCos = 0.18;
        if (pDot < minConeCos) {
          const pull = THREE.MathUtils.clamp(
            0.32 + 0.38 * (minConeCos - pDot),
            0.32,
            0.72
          );
          fx = fx * (1 - pull) + pcx * pull;
          fy = fy * (1 - pull) + pcy * pull;
          fz = fz * (1 - pull) + pcz * pull;
          const fdn = fx * s.pnx + fy * s.pny + fz * s.pnz;
          fx -= fdn * s.pnx;
          fy -= fdn * s.pny;
          fz -= fdn * s.pnz;
          const fl = Math.hypot(fx, fy, fz) || 1;
          fx /= fl;
          fy /= fl;
          fz /= fl;
        }
      }
      lockFlow[m * 3] = fx;
      lockFlow[m * 3 + 1] = fy;
      lockFlow[m * 3 + 2] = fz;
    }
  }

  // Re-enforce ear-cutout non-penetration & behind-the-ear tuck tangency after global smoothing
  applyEarCutoutTuckField();

  // Flat-array 3D spatial hash over all M active scalp triangles (zero GC, 100% recall)
  const triCellSize = 0.034;
  const triCellHead = new Int32Array(GRID_BUCKETS).fill(-1);
  const triCellNext = new Int32Array(M).fill(-1);
  for (let m = 0; m < M; m++) {
    const s = samples[scalpTriIdx[m]];
    const h = hashGrid3D(
      Math.floor(s.px / triCellSize),
      Math.floor(s.py / triCellSize),
      Math.floor(s.pz / triCellSize)
    );
    triCellNext[m] = triCellHead[h];
    triCellHead[h] = m;
  }

  const visitStamp = new Uint32Array(M);
  let curStamp = 1;
  const ring1Buf = new Uint32Array(256);
  const projScratch = new Float64Array(3);
  const probeScratch = new Float64Array(3);

  const isInsideExposedEarVolume = (
    qx: number,
    qy: number,
    qz: number
  ): boolean => {
    const sideSign = qx >= noseX ? 1 : -1;
    const hasSideEar =
      sideSign >= 0
        ? (semantics.hasExposedRightEar ?? true)
        : (semantics.hasExposedLeftEar ?? true);
    if (!hasSideEar) return false;
    const absDx = Math.abs(qx - noseX);
    // Allow hair tucked medially inside the retro-auricular groove behind the ear attachment
    if (qz < earCz + earRz * 0.42 && absDx < earCx - earRx * 0.42) {
      return false;
    }
    if (absDx < earCx - earRx * 0.45 || absDx > earCx + earRx * 1.58) {
      return false;
    }
    const eqx =
      absDx > earCx
        ? (absDx - earCx) / Math.max(1e-4, earRx * 1.52)
        : (absDx - earCx) / Math.max(1e-4, earRx * 0.85);
    const eqy = (qy - earCy) / Math.max(1e-4, earRy * 1.08);
    const eqz = (qz - earCz) / Math.max(1e-4, earRz * 1.02);
    return eqx * eqx + eqy * eqy + eqz * eqz < 1.0;
  };

  /**
   * Projects a tangent step `P + dir * stepSize` onto the active hair mesh:
   * - Priority 1: Topological 2-ring walk (stays strictly on the connected sculpted ribbon/sheet).
   * - Priority 2: Tight co-directional overlapping tuft bridge (`<= 14.5mm` upstream, `<= 14mm` across
   *   retro-auricular tuck waist / `<= 8.5mm` in front of face) so multi-tuft hair and behind-the-ear
   *   locks cross narrow cutout notches cleanly without ever entering the ear or jumping across air gaps.
   */
  const stepAlongSurface = (
    px: number,
    py: number,
    pz: number,
    mCur: number,
    dirX: number,
    dirY: number,
    dirZ: number,
    dirSign: number,
    stepSize: number,
    outState: Float64Array // [qx, qy, qz, mNext, tunneledThroughCuff]
  ): boolean => {
    outState[4] = 0;
    const candX = px + dirX * stepSize;
    const candY = py + dirY * stepSize;
    const candZ = pz + dirZ * stepSize;

    const sCur = samples[scalpTriIdx[mCur]];
    curStamp = (curStamp + 1) >>> 0 || 1;
    const stamp = curStamp;

    let bestM = -1;
    let bestD2 = Infinity;
    let bestQx = 0,
      bestQy = 0,
      bestQz = 0;

    const nearGatherHub = hasTiedGatherHubs ? selectTargetGatherHub(px) : null;
    const isCurDetached = isDetachedM[mCur] === 1;
    // When `hasTiedGatherHubs` is active, keep cranial scalp (`isDetachedM === 0`) and detached plume (`isDetachedM === 1`)
    // cleanly separated during surface tracing so 100% of scalp-to-plume locks weld smoothly via Pass W1 + Pass W2!
    const canCrossGatherPlumeSeam = false && nearGatherHub !== null;

    const evalCandidate = (
      mCand: number,
      minNormalDot: number,
      minFlowDot: number
    ) => {
      if (hasTiedGatherHubs && isDetachedM[mCand] !== isDetachedM[mCur]) {
        const allowSeam =
          canCrossGatherPlumeSeam &&
          ((!isCurDetached && isDetachedM[mCand] === 1 && dirSign > 0) ||
            (isCurDetached && isDetachedM[mCand] === 0 && dirSign < 0));
        if (!allowSeam) {
          return;
        }
      }
      const sCand = samples[scalpTriIdx[mCand]];
      if (
        sCur.pnx * sCand.pnx + sCur.pny * sCand.pny + sCur.pnz * sCand.pnz <
        minNormalDot
      ) {
        return;
      }
      const cfx = lockFlow[mCand * 3] * dirSign;
      const cfy = lockFlow[mCand * 3 + 1] * dirSign;
      const cfz = lockFlow[mCand * 3 + 2] * dirSign;
      if (cfx * dirX + cfy * dirY + cfz * dirZ < minFlowDot) {
        return;
      }
      const d2 = closestPointOnTriangle(candX, candY, candZ, sCand, projScratch);
      if (d2 < bestD2) {
        if (isInsideExposedEarVolume(projScratch[0], projScratch[1], projScratch[2])) {
          return;
        }
        bestD2 = d2;
        bestM = mCand;
        bestQx = projScratch[0];
        bestQy = projScratch[1];
        bestQz = projScratch[2];
      }
    };

    // Pass 1: 1-ring and 2-ring topological neighborhood
    visitStamp[mCur] = stamp;
    evalCandidate(mCur, -0.25, -0.05);

    let r1Count = 0;
    const tCur = scalpTriIdx[mCur];
    for (let k = 0; k < 3; k++) {
      const w = triWeldedIndices[tCur * 3 + k];
      for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
        const nb = vertScalpTris[ptr];
        if (visitStamp[nb] === stamp) continue;
        visitStamp[nb] = stamp;
        evalCandidate(nb, -0.15, 0.02);
        if (r1Count < ring1Buf.length) {
          ring1Buf[r1Count++] = nb;
        }
      }
    }

    if (bestD2 > 0.0025 * 0.0025) {
      for (let i = 0; i < r1Count; i++) {
        const t1 = scalpTriIdx[ring1Buf[i]];
        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[t1 * 3 + k];
          for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
            const nb2 = vertScalpTris[ptr];
            if (visitStamp[nb2] === stamp) continue;
            visitStamp[nb2] = stamp;
            evalCandidate(nb2, -0.1, 0.05);
          }
        }
      }
    }

    const topoAdvance =
      bestM >= 0
        ? (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ
        : -1;

    // Pass 2: Tight co-directional overlapping tuft bridge (strictly blocked from crossing exterior open air!)
    let tunneledThroughCuff = false;
    const isNearEarTuckPassage =
      pz < noseZ - faceUnit * 0.36 &&
      pz > earCz - earRz * 1.9 &&
      py >= earCy - earRy * 1.25 &&
      py <= foreheadHairlineY;
    if (bestD2 > 0.0045 * 0.0045 || topoAdvance < stepSize * 0.45) {
      const maxBridge =
        dirSign < 0 ? 0.015 : isNearEarTuckPassage ? 0.0145 : 0.0088;
      const maxBridgeSq = maxBridge * maxBridge;
      const gx = Math.floor(candX / triCellSize);
      const gy = Math.floor(candY / triCellSize);
      const gz = Math.floor(candZ / triCellSize);

      let bridgeM = -1;
      let bridgeD2 = maxBridgeSq;
      let bQx = 0,
        bQy = 0,
        bQz = 0;

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            let mCand = triCellHead[hashGrid3D(gx + dx, gy + dy, gz + dz)];
            while (mCand !== -1) {
              if (visitStamp[mCand] !== stamp) {
                const isCandDetached = isDetachedM[mCand] === 1;
                const allowDetachedTransition = hasTiedGatherHubs
                  ? isCandDetached === isCurDetached ||
                    (canCrossGatherPlumeSeam &&
                      ((!isCurDetached && isCandDetached && dirSign > 0) ||
                        (isCurDetached && !isCandDetached && dirSign < 0)))
                  : !(!isCurDetached && isCandDetached && dirSign > 0);
                if (allowDetachedTransition) {
                  const sCand = samples[scalpTriIdx[mCand]];
                  if (
                    sCur.pnx * sCand.pnx +
                      sCur.pny * sCand.pny +
                      sCur.pnz * sCand.pnz >
                    0.36
                  ) {
                    const cfx = lockFlow[mCand * 3] * dirSign;
                    const cfy = lockFlow[mCand * 3 + 1] * dirSign;
                    const cfz = lockFlow[mCand * 3 + 2] * dirSign;
                    if (cfx * dirX + cfy * dirY + cfz * dirZ > 0.42) {
                      const d2 = closestPointOnTriangle(
                        candX,
                        candY,
                        candZ,
                        sCand,
                        projScratch
                      );
                      if (
                        d2 < bridgeD2 &&
                        !isInsideExposedEarVolume(
                          projScratch[0],
                          projScratch[1],
                          projScratch[2]
                        ) &&
                        !(
                          detachedCount > 0 &&
                          isEmptyExteriorAirBetween &&
                          isEmptyExteriorAirBetween(
                            px,
                            py,
                            pz,
                            projScratch[0],
                            projScratch[1],
                            projScratch[2]
                          )
                        )
                      ) {
                        const adv =
                          (projScratch[0] - px) * dirX +
                          (projScratch[1] - py) * dirY +
                          (projScratch[2] - pz) * dirZ;
                        if (adv >= stepSize * 0.34) {
                          bridgeD2 = d2;
                          bridgeM = mCand;
                          bQx = projScratch[0];
                          bQy = projScratch[1];
                          bQz = projScratch[2];
                        }
                      }
                    }
                  }
                }
              }
              mCand = triCellNext[mCand];
            }
          }
        }
      }

      if (
        bridgeM >= 0 &&
        (topoAdvance < stepSize * 0.38 || bridgeD2 < bestD2 * 0.65)
      ) {
        bestM = bridgeM;
        bestD2 = bridgeD2;
        bestQx = bQx;
        bestQy = bQy;
        bestQz = bQz;
      }
    }

    // Pass 2a: Alternating Braid Lobe Overlap Continuation (tracks each lock smoothly across V-grooves into the next weave lobe without crossing open air)
    const curAdvanceAfterP2 =
      bestM >= 0
        ? (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ
        : -1;
    if (
      isCurDetached &&
      (bestM < 0 ||
        bestD2 > 0.0055 * 0.0055 ||
        curAdvanceAfterP2 < stepSize * 0.34)
    ) {
      const vertDirY = dirSign > 0 ? -0.82 : 0.82;
      let oDx = dirX * 0.42;
      let oDy = dirY * 0.35 + vertDirY * 0.65;
      let oDz = dirZ * 0.42;
      const oDl = Math.hypot(oDx, oDy, oDz) || 1;
      oDx /= oDl;
      oDy /= oDl;
      oDz /= oDl;

      const oCandX = px + oDx * stepSize;
      const oCandY = py + oDy * stepSize;
      const oCandZ = pz + oDz * stepSize;
      const maxOverlapR = Math.max(0.022, faceUnit * 0.11);
      const maxOverlapSq = maxOverlapR * maxOverlapR;
      const ovSearchR = Math.max(1, Math.ceil(maxOverlapR / triCellSize));
      const gx = Math.floor(oCandX / triCellSize);
      const gy = Math.floor(oCandY / triCellSize);
      const gz = Math.floor(oCandZ / triCellSize);

      let overM = -1;
      let overD2 = maxOverlapSq;
      let oQx = 0,
        oQy = 0,
        oQz = 0;

      for (let dz = -ovSearchR; dz <= ovSearchR; dz++) {
        for (let dy = -ovSearchR; dy <= ovSearchR; dy++) {
          for (let dx = -ovSearchR; dx <= ovSearchR; dx++) {
            let mCand = triCellHead[hashGrid3D(gx + dx, gy + dy, gz + dz)];
            while (mCand !== -1) {
              if (mCand !== mCur) {
                const isCandDetached = isDetachedM[mCand] === 1;
                if (isCandDetached || (!hasTiedGatherHubs && dirSign < 0)) {
                  const sCand = samples[scalpTriIdx[mCand]];
                  const pnDot =
                    sCur.pnx * sCand.pnx +
                    sCur.pny * sCand.pny +
                    sCur.pnz * sCand.pnz;
                  if (pnDot > -0.22) {
                    const cfy = lockFlow[mCand * 3 + 1] * dirSign;
                    if (dirSign > 0 ? cfy < -0.1 : cfy > 0.1) {
                      const d2 = closestPointOnTriangle(
                        oCandX,
                        oCandY,
                        oCandZ,
                        sCand,
                        projScratch
                      );
                      if (
                        d2 < overD2 &&
                        !isInsideExposedEarVolume(
                          projScratch[0],
                          projScratch[1],
                          projScratch[2]
                        ) &&
                        !(
                          isEmptyExteriorAirBetween &&
                          isEmptyExteriorAirBetween(
                            px,
                            py,
                            pz,
                            projScratch[0],
                            projScratch[1],
                            projScratch[2]
                          )
                        )
                      ) {
                        const vertProg =
                          (projScratch[1] - py) * (dirSign > 0 ? -1 : 1);
                        const oAdv =
                          (projScratch[0] - px) * oDx +
                          (projScratch[1] - py) * oDy +
                          (projScratch[2] - pz) * oDz;
                        if (
                          vertProg >= stepSize * 0.22 &&
                          oAdv >= stepSize * 0.26
                        ) {
                          overD2 = d2;
                          overM = mCand;
                          oQx = projScratch[0];
                          oQy = projScratch[1];
                          oQz = projScratch[2];
                        }
                      }
                    }
                  }
                }
              }
              mCand = triCellNext[mCand];
            }
          }
        }
      }

      if (overM >= 0) {
        bestM = overM;
        bestD2 = overD2;
        bestQx = oQx;
        bestQy = oQy;
        bestQz = oQz;
        tunneledThroughCuff = true;
      }
    }

    const curAdvanceAfterP2a =
      bestM >= 0
        ? (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ
        : -1;

    // Pass 2b: Un-Pinched Masked-Accessory Seam Bridge (zero hole-funneling, zero radial waist clamping).
    // When non-hair accessory triangles (`triangleZoneIds[t] === -2`) were masked out, hair locks glide straight across
    // the masked gap along their natural stream tangent while preserving their full transverse offset.
    const touchesMaskedAccessorySeam =
      vertTouchesCuff[triWeldedIndices[tCur * 3]] === 1 ||
      vertTouchesCuff[triWeldedIndices[tCur * 3 + 1]] === 1 ||
      vertTouchesCuff[triWeldedIndices[tCur * 3 + 2]] === 1;
    let ring1TouchesAccessory = touchesMaskedAccessorySeam;
    if (!ring1TouchesAccessory) {
      for (let i = 0; i < r1Count; i++) {
        const tNb = scalpTriIdx[ring1Buf[i]];
        if (
          vertTouchesCuff[triWeldedIndices[tNb * 3]] === 1 ||
          vertTouchesCuff[triWeldedIndices[tNb * 3 + 1]] === 1 ||
          vertTouchesCuff[triWeldedIndices[tNb * 3 + 2]] === 1
        ) {
          ring1TouchesAccessory = true;
          break;
        }
      }
    }

    if (
      (ring1TouchesAccessory || canCrossGatherPlumeSeam) &&
      (bestM < 0 ||
        bestD2 > 0.0058 * 0.0058 ||
        curAdvanceAfterP2a < stepSize * 0.35)
    ) {
      let bDx = dirX;
      let bDy = dirY;
      let bDz = dirZ;
      if (
        canCrossGatherPlumeSeam &&
        nearGatherHub &&
        ((!isCurDetached && dirSign > 0) || (isCurDetached && dirSign < 0))
      ) {
        const streamDir = nearGatherHub.exitFlowDir ?? nearGatherHub.outSkullDir;
        const sgn = dirSign > 0 ? 1 : -1;
        bDx = dirX * 0.58 + streamDir[0] * sgn * 0.42;
        bDy = dirY * 0.58 + streamDir[1] * sgn * 0.42;
        bDz = dirZ * 0.58 + streamDir[2] * sgn * 0.42;
        const bDl = Math.hypot(bDx, bDy, bDz) || 1;
        bDx /= bDl;
        bDy /= bDl;
        bDz /= bDl;
      }

      const maxSpan = nearGatherHub
        ? Math.max(0.038, faceUnit * 0.2, nearGatherHub.outerRadius * 1.95)
        : Math.max(0.032, faceUnit * 0.16);
      const maxLateralSq = Math.pow(Math.max(0.024, maxSpan * 0.72), 2);
      let exitM = -1;
      let exitScore = Infinity;
      let eQx = 0,
        eQy = 0,
        eQz = 0;

      for (let pStep = 1; pStep <= 3; pStep++) {
        const probeD = (maxSpan * pStep) / 3;
        const probeX = px + bDx * probeD;
        const probeY = py + bDy * probeD;
        const probeZ = pz + bDz * probeD;
        const searchR = Math.max(0.024, maxSpan * 0.65);
        const minGx = Math.floor((probeX - searchR) / triCellSize);
        const maxGx = Math.floor((probeX + searchR) / triCellSize);
        const minGy = Math.floor((probeY - searchR) / triCellSize);
        const maxGy = Math.floor((probeY + searchR) / triCellSize);
        const minGz = Math.floor((probeZ - searchR) / triCellSize);
        const maxGz = Math.floor((probeZ + searchR) / triCellSize);

        for (let gz = minGz; gz <= maxGz; gz++) {
          for (let gy = minGy; gy <= maxGy; gy++) {
            for (let gx = minGx; gx <= maxGx; gx++) {
              let mCand = triCellHead[hashGrid3D(gx, gy, gz)];
              while (mCand !== -1) {
                if (mCand !== mCur) {
                  const candIsDet = isDetachedM[mCand] === 1;
                  const domainOk = hasTiedGatherHubs
                    ? (isCurDetached && candIsDet) ||
                      (canCrossGatherPlumeSeam &&
                        ((!isCurDetached && candIsDet && dirSign > 0) ||
                          (isCurDetached && !candIsDet && dirSign < 0)))
                    : candIsDet === isCurDetached;
                  const partOk =
                    !isBilateralTwinTailHubs ||
                    (px - twinTailPartX) *
                      (samples[scalpTriIdx[mCand]].px - twinTailPartX) >=
                      -1e-4;
                  if (domainOk && partOk) {
                    const sCand = samples[scalpTriIdx[mCand]];
                    const d2 = closestPointOnTriangle(
                      probeX,
                      probeY,
                      probeZ,
                      sCand,
                      projScratch
                    );
                    if (
                      d2 <= searchR * searchR &&
                      !isInsideExposedEarVolume(
                        projScratch[0],
                        projScratch[1],
                        projScratch[2]
                      )
                    ) {
                      const relX = projScratch[0] - px;
                      const relY = projScratch[1] - py;
                      const relZ = projScratch[2] - pz;
                      const fwd = relX * bDx + relY * bDy + relZ * bDz;
                      const latX = relX - fwd * bDx;
                      const latY = relY - fwd * bDy;
                      const latZ = relZ - fwd * bDz;
                      const latSq = latX * latX + latY * latY + latZ * latZ;
                      if (
                        fwd >= stepSize * 0.45 &&
                        fwd <= maxSpan * 1.15 &&
                        latSq <= maxLateralSq
                      ) {
                        const cfx = lockFlow[mCand * 3] * dirSign;
                        const cfy = lockFlow[mCand * 3 + 1] * dirSign;
                        const cfz = lockFlow[mCand * 3 + 2] * dirSign;
                        const fCos = cfx * bDx + cfy * bDy + cfz * bDz;
                        if (fCos > -0.22) {
                          const score =
                            latSq * 2.4 + fwd * fwd * 0.35 - fCos * 0.0004;
                          if (score < exitScore) {
                            exitScore = score;
                            exitM = mCand;
                            eQx = projScratch[0];
                            eQy = projScratch[1];
                            eQz = projScratch[2];
                          }
                        }
                      }
                    }
                  }
                }
                mCand = triCellNext[mCand];
              }
            }
          }
        }
      }

      if (exitM >= 0) {
        const toEx = eQx - px;
        const toEy = eQy - py;
        const toEz = eQz - pz;
        const dToExit = Math.hypot(toEx, toEy, toEz);
        if (dToExit <= stepSize * 1.35) {
          bestQx = eQx;
          bestQy = eQy;
          bestQz = eQz;
        } else {
          bestQx = px + (toEx / dToExit) * stepSize;
          bestQy = py + (toEy / dToExit) * stepSize;
          bestQz = pz + (toEz / dToExit) * stepSize;
        }
        bestM = exitM;
        bestD2 = 0;
        tunneledThroughCuff = true;
      }
    }

    // Pass 3: Curved Ear-Cutout Rim Glide Fallback — if right on an ear-cutout boundary triangle and `cand` stepped
    // slightly past a tight convex corner of the cutout rim, slide along `earCutoutDir` inside the 1-ring hair sheet!
    if (
      (bestM < 0 ||
        bestD2 > 0.0155 * 0.0155 ||
        (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ <
          stepSize * 0.24) &&
      !tunneledThroughCuff &&
      dirSign > 0 &&
      earCutoutWeight[mCur] > 0.5
    ) {
      const rdx = earCutoutDir[mCur * 3];
      const rdy = earCutoutDir[mCur * 3 + 1];
      const rdz = earCutoutDir[mCur * 3 + 2];
      const halfStep = stepSize * 0.72;
      const hx = px + rdx * halfStep;
      const hy = py + rdy * halfStep;
      const hz = pz + rdz * halfStep;
      for (let i = 0; i < r1Count; i++) {
        const nb = ring1Buf[i];
        const snb = samples[scalpTriIdx[nb]];
        const d2 = closestPointOnTriangle(hx, hy, hz, snb, projScratch);
        if (
          d2 < 0.012 * 0.012 &&
          !isInsideExposedEarVolume(
            projScratch[0],
            projScratch[1],
            projScratch[2]
          )
        ) {
          const adv =
            (projScratch[0] - px) * rdx +
            (projScratch[1] - py) * rdy +
            (projScratch[2] - pz) * rdz;
          if (adv >= stepSize * 0.22) {
            bestM = nb;
            bestD2 = d2;
            bestQx = projScratch[0];
            bestQy = projScratch[1];
            bestQz = projScratch[2];
            break;
          }
        }
      }
    }

    if (bestM < 0 || bestD2 > 0.016 * 0.016) {
      return false;
    }

    const advance =
      (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ;
    if (
      advance < stepSize * 0.22 &&
      earCutoutWeight[bestM] <= 0.5 &&
      !tunneledThroughCuff
    ) {
      return false;
    }
    if (Math.hypot(bestQx - px, bestQy - py, bestQz - pz) < stepSize * 0.18) {
      return false;
    }

    // Gentle medial-axis centering on narrow free-hanging ribbons so S-curved cards never drift off their side edge
    // AND inward ear-rim cushion on ear-cutout boundary triangles so streamlines stay safely inside the hair sheet
    if (
      !tunneledThroughCuff &&
      (hasRibbonBoundary[bestM] > 0 || hasEarCutoutBoundary[bestM] > 0)
    ) {
      const sNext = samples[scalpTriIdx[bestM]];
      let wx = dirY * sNext.pnz - dirZ * sNext.pny;
      let wy = dirZ * sNext.pnx - dirX * sNext.pnz;
      let wz = dirX * sNext.pny - dirY * sNext.pnx;
      const wl = Math.hypot(wx, wy, wz);
      if (wl > 1e-5) {
        wx /= wl;
        wy /= wl;
        wz /= wl;
        const probeDist = 0.0085;
        let minPlusD2 = Infinity;
        let minMinusD2 = Infinity;
        const tNext = scalpTriIdx[bestM];
        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[tNext * 3 + k];
          for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
            const nb = vertScalpTris[ptr];
            const snb = samples[scalpTriIdx[nb]];
            const dp = closestPointOnTriangle(
              bestQx + wx * probeDist,
              bestQy + wy * probeDist,
              bestQz + wz * probeDist,
              snb,
              probeScratch
            );
            if (dp < minPlusD2) minPlusD2 = dp;
            const dm = closestPointOnTriangle(
              bestQx - wx * probeDist,
              bestQy - wy * probeDist,
              bestQz - wz * probeDist,
              snb,
              probeScratch
            );
            if (dm < minMinusD2) minMinusD2 = dm;
          }
        }
        // Push away from whichever lateral side left the active hair surface (free ribbon edge or ear cutout hole!)
        const errPlus = Math.sqrt(minPlusD2);
        const errMinus = Math.sqrt(minMinusD2);
        if (Math.abs(errPlus - errMinus) > 0.0012) {
          const shift = THREE.MathUtils.clamp(
            (errMinus - errPlus) * 0.42,
            -0.0032,
            0.0032
          );
          closestPointOnTriangle(
            bestQx + wx * shift,
            bestQy + wy * shift,
            bestQz + wz * shift,
            sNext,
            probeScratch
          );
          if (
            !isInsideExposedEarVolume(
              probeScratch[0],
              probeScratch[1],
              probeScratch[2]
            )
          ) {
            bestQx = probeScratch[0];
            bestQy = probeScratch[1];
            bestQz = probeScratch[2];
          }
        }
      }
    }

    outState[0] = bestQx;
    outState[1] = bestQy;
    outState[2] = bestQz;
    outState[3] = bestM;
    outState[4] = tunneledThroughCuff ? 1 : 0;
    return true;
  };

  const stepState = new Float64Array(5);
  const upPtsBuf = new Float32Array(320 * 3);
  const upTriBuf = new Int32Array(320);
  const dnPtsBuf = new Float32Array(320 * 3);
  const dnTriBuf = new Int32Array(320);

  // Physical lock arc-length ceiling derived from actual active hair vertical span relative to cranium
  // (includes S-curve detour budget for behind-the-ear tucked locks on long hairstyles)
  const cranBottomY = cranCy - cranRy;
  const drapeBelowSkull = Math.max(0, cranBottomY - scalpMinY);
  const maxPhysicalLockArc =
    cranRy * (1.08 + 0.16 * earTuckLengthFactor) + drapeBelowSkull * 1.44;
  const isShortHaircut = semantics.resolvedHairstyle === 'shortMedium';

  /**
   * Traces a Macro-Lock passing through active scalp triangle `mSeed`:
   * upstream (`-lockFlow`) to its regional scalp root, and downstream (`+lockFlow`) to its sculpted tip.
   */
  const traceBidirectionalLock = (mSeed: number): RawTracedLock => {
    const s0 = samples[scalpTriIdx[mSeed]];
    const stepSize = 0.008;

    // Regional anatomical tuft length calibration on short/medium haircuts (`Tripo`):
    // Prevents concatenating 45-54cm forehead-to-nape ropes; produces authentic 10-17.5cm layered shingled tufts!
    let localMaxLockArc = maxPhysicalLockArc;
    if (
      isShortHaircut &&
      earTuckLengthFactor < 0.35 &&
      !semantics.isCustomRootPoints
    ) {
      const absSeedDx = Math.abs(s0.px - noseX);
      const crownHeightAlpha = smoothstepMacro(
        earCy - faceUnit * 0.05,
        foreheadHairlineY + faceUnit * 0.08,
        s0.py
      );
      const frontPompadourAlpha = smoothstepMacro(
        cranCz - cranRz * 0.15,
        cranCz + cranRz * 0.65,
        s0.pz
      );
      const lateralTempleAlpha = smoothstepMacro(
        cranRx * 0.52,
        cranRx * 0.86,
        absSeedDx
      );
      const dSkull = Math.max(
        0,
        Math.hypot(
          (s0.px - cranCx) / cranRx,
          (s0.py - cranCy) / cranRy,
          (s0.pz - cranCz) / cranRz
        ) - 1.0
      );
      const regionalUnit =
        0.33 +
        0.14 * crownHeightAlpha +
        0.09 * frontPompadourAlpha * crownHeightAlpha +
        Math.min(0.22, dSkull * 0.65) -
        0.05 * lateralTempleAlpha * (1 - 0.5 * crownHeightAlpha);
      localMaxLockArc = Math.min(
        maxPhysicalLockArc,
        Math.max(0.095, faceUnit * regionalUnit)
      );
    }

    if (
      hasTiedGatherHubs &&
      tiedGatherHubs &&
      !semantics.isCustomRootPoints
    ) {
      let maxHubSpanY = drapeBelowSkull;
      for (let hi = 0; hi < tiedGatherHubs.length; hi++) {
        maxHubSpanY = Math.max(
          maxHubSpanY,
          tiedGatherHubs[hi].cuffCenter[1] - scalpMinY
        );
      }
      localMaxLockArc = Math.max(
        localMaxLockArc,
        cranRy * 2.25 + maxHubSpanY * 1.65
      );
    }

    const maxUpArc =
      isShortHaircut && earTuckLengthFactor < 0.35
        ? localMaxLockArc * 0.58
        : localMaxLockArc * 0.85;
    const maxUpSteps = Math.min(
      260,
      Math.max(16, Math.ceil(maxUpArc / stepSize))
    );
    const maxDnSteps = Math.min(
      305,
      Math.max(20, Math.ceil((localMaxLockArc * 0.96) / stepSize))
    );

    // 1. Upstream trace (-lockFlow -> root / frontal hairline / crown parting)
    let upCount = 0;
    let upLen = 0;
    {
      let px = s0.px,
        py = s0.py,
        pz = s0.pz;
      let mCur = mSeed;
      let dx = -lockFlow[mSeed * 3];
      let dy = -lockFlow[mSeed * 3 + 1];
      let dz = -lockFlow[mSeed * 3 + 2];
      let attachedUpstreamArcAfterCuff = 0;

      for (let step = 0; step < maxUpSteps; step++) {
        if (
          !stepAlongSurface(px, py, pz, mCur, dx, dy, dz, -1, stepSize, stepState)
        ) {
          break;
        }
        const qx = stepState[0],
          qy = stepState[1],
          qz = stepState[2];
        const mNext = stepState[3] | 0;
        const stepTunneled = stepState[4] > 0.5;

        if (semantics.isCustomRootPoints && semantics.hairRootPoints.length > 0) {
          let curMinD = Infinity;
          let nextMinD = Infinity;
          const roots = semantics.hairRootPoints;
          for (let k = 0; k < roots.length; k++) {
            const rp = roots[k];
            const dc = Math.hypot(px - rp[0], py - rp[1], pz - rp[2]);
            const dn = Math.hypot(qx - rp[0], qy - rp[1], qz - rp[2]);
            if (dc < curMinD) curMinD = dc;
            if (dn < nextMinD) nextMinD = dn;
          }
          if (
            nextMinD < 0.032 ||
            (curMinD < 0.24 && nextMinD > curMinD + 0.0025)
          ) {
            break;
          }
        } else if (isShortHaircut) {
          // On swept-back short/medium haircuts (`Tripo`), allow upstream tracing over the crown and down
          // the front pompadour slope all the way to the frontal hairline (`от лба назад`), stopping only below brow level
          if (qy < browY - faceUnit * 0.08) {
            break;
          }
          // On the lower back of the head (`qz < cranCz - cranRz * 0.35`), upstream (-lockFlow) should climb upward, never down the neck
          if (
            qz < cranCz - cranRz * 0.35 &&
            py < earCy + faceUnit * 0.25 &&
            qy < py - 0.003
          ) {
            break;
          }
        } else if (hasTiedGatherHubs && isDetachedM[mSeed] === 0) {
          if (
            detachedCount > 16 &&
            isDetachedM[mNext] === 1 &&
            Math.abs(samples[scalpTriIdx[mNext]].ny) > 0.82
          ) {
            break;
          }
          if (
            isDetachedM[mNext] === 0 &&
            qy < foreheadHairlineY - faceUnit * 0.04 &&
            Math.abs(samples[scalpTriIdx[mNext]].ny) > 0.88
          ) {
            break;
          }
          // Prevent upstream root search from walking backward INTO the gather hub sink (`cuffCenter`) or crossing opposite crown/nape gather polarity
          const upHub = selectTargetGatherHub(s0.px);
          if (upHub && isDetachedM[mCur] === 0 && isDetachedM[mNext] === 0) {
            const fromCuffX = px - upHub.cuffCenter[0];
            const fromCuffY = py - upHub.cuffCenter[1];
            const fromCuffZ = pz - upHub.cuffCenter[2];
            const dPrevCuff = Math.hypot(fromCuffX, fromCuffY, fromCuffZ);
            const dNextCuff = Math.hypot(
              qx - upHub.cuffCenter[0],
              qy - upHub.cuffCenter[1],
              qz - upHub.cuffCenter[2]
            );
            const stepAwayDot =
              (qx - px) * fromCuffX +
              (qy - py) * fromCuffY +
              (qz - pz) * fromCuffZ;
            if (
              dPrevCuff <= upHub.outerRadius * 1.65 &&
              (dNextCuff < dPrevCuff - faceUnit * 0.001 || stepAwayDot <= 0)
            ) {
              break;
            }
            if (cranialPolarityDirections) {
              const polYSeed =
                cranialPolarityDirections[scalpActivePos[mSeed] * 3 + 1];
              const polYNext =
                cranialPolarityDirections[scalpActivePos[mNext] * 3 + 1];
              if (
                pz < cranCz + cranRz * 0.05 &&
                Math.abs(polYSeed) > 0.22 &&
                Math.abs(polYNext) > 0.22 &&
                polYSeed * polYNext < -0.05
              ) {
                break;
              }
            }
          }
          // On bilateral Twin Tails, keep left and right locks cleanly parted along the sagittal crown & posterior skull midline!
          if (isBilateralTwinTailHubs) {
            const onCrownOrPosterior =
              py > foreheadHairlineY - faceUnit * 0.06 ||
              pz < cranCz + cranRz * 0.08;
            if (
              onCrownOrPosterior &&
              (px - twinTailPartX) * (qx - twinTailPartX) <= 0
            ) {
              break;
            }
          }
          // On single occipital braid/ponytail, allow upstream tracing all the way forward over the crown to the frontal hairline
          if (qy < browY - faceUnit * 0.08 && qz > cranCz) {
            break;
          }
        } else if (hasTiedGatherHubs && isDetachedM[mSeed] === 1) {
          if (
            detachedCount > 16 &&
            isDetachedM[mNext] === 1 &&
            Math.abs(samples[scalpTriIdx[mNext]].ny) > 0.82
          ) {
            break;
          }
          if (!stepTunneled) {
            const sPrevUp = samples[scalpTriIdx[mCur]];
            const sNextUp = samples[scalpTriIdx[mNext]];
            const rawDotUp =
              sPrevUp.nx * sNextUp.nx +
              sPrevUp.ny * sNextUp.ny +
              sPrevUp.nz * sNextUp.nz;
            if (
              rawDotUp < 0.32 &&
              Math.abs(Math.abs(sPrevUp.ny) - Math.abs(sNextUp.ny)) > 0.45
            ) {
              break;
            }
          }
          // On single rear braid, once a detached braid weave lock tunnels upstream under the top tie onto the occipital skull,
          // tuck it ~3.2 cm smoothly underneath the tie so zero flat-cut braid roots ever jut out below the tie!
          if (isDetachedM[mNext] === 0) {
            attachedUpstreamArcAfterCuff += Math.hypot(
              qx - px,
              qy - py,
              qz - pz
            );
          }
        } else {
          // On parted long hairstyles (`gitl hair.glb`), stop upstream ONLY at the upper sagittal crown parting
          // so lateral temple/ear-tucked locks trace cleanly up to the parting without crossing to the opposite side!
          const crossedSagittalMidline =
            py > foreheadHairlineY - faceUnit * 0.06 &&
            (px - noseX) * (qx - noseX) <= 0;
          const descendingPastCrownParting =
            py > foreheadHairlineY - faceUnit * 0.03 &&
            Math.abs(qx - noseX) < cranRx * 0.28 &&
            qy < py - 0.0024;
          if (crossedSagittalMidline || descendingPastCrownParting) {
            break;
          }
        }

        // Swirl / closed-loop guard: ensure net progress over a 14-step (11.2cm) window
        if (upCount >= 14) {
          const prev14Idx = (upCount - 14) * 3;
          const netDisp = Math.hypot(
            qx - upPtsBuf[prev14Idx],
            qy - upPtsBuf[prev14Idx + 1],
            qz - upPtsBuf[prev14Idx + 2]
          );
          if (netDisp < stepSize * 5.6) break;
        }

        const segD = Math.hypot(qx - px, qy - py, qz - pz);
        if (upLen + segD > maxUpArc) break;
        upLen += segD;

        upPtsBuf[upCount * 3] = qx;
        upPtsBuf[upCount * 3 + 1] = qy;
        upPtsBuf[upCount * 3 + 2] = qz;
        upTriBuf[upCount] = mNext;
        upCount++;

        if (attachedUpstreamArcAfterCuff >= faceUnit * 0.14) {
          break;
        }

        const nfx = -lockFlow[mNext * 3];
        const nfy = -lockFlow[mNext * 3 + 1];
        const nfz = -lockFlow[mNext * 3 + 2];
        const upDot = nfx * dx + nfy * dy + nfz * dz;
        const allowBraidWeaveTurnUp =
          isDetachedM[mNext] === 1 && nfy > 0.14 && upDot > -0.26;
        if (!stepTunneled && upDot < 0.2 && !allowBraidWeaveTurnUp) {
          // Reached crown parting line or whorl origin
          break;
        }

        const blendNew = stepTunneled ? 0.85 : 0.72;
        const blendOld = 1 - blendNew;
        dx = dx * blendOld + nfx * blendNew;
        dy = dy * blendOld + nfy * blendNew;
        dz = dz * blendOld + nfz * blendNew;
        const dl = Math.hypot(dx, dy, dz) || 1;
        dx /= dl;
        dy /= dl;
        dz /= dl;
        px = qx;
        py = qy;
        pz = qz;
        mCur = mNext;
      }
    }

    // Determine the traced root position so short-hair temple locks know whether they started on the temple
    const rootX = upCount > 0 ? upPtsBuf[(upCount - 1) * 3] : s0.px;
    const rootY = upCount > 0 ? upPtsBuf[(upCount - 1) * 3 + 1] : s0.py;
    const rootZ = upCount > 0 ? upPtsBuf[(upCount - 1) * 3 + 2] : s0.pz;
    const isLateralTempleOrigin =
      Math.abs(rootX - noseX) >= cranRx * 0.54 &&
      rootY <= foreheadHairlineY + faceUnit * 0.04 &&
      rootZ >= earCz - earRz * 0.35;

    // 2. Downstream trace (+lockFlow -> sculpted lock tip or cranial tie throat)
    let dnCount = 0;
    let dnLen = 0;
    {
      let px = s0.px,
        py = s0.py,
        pz = s0.pz;
      let mCur = mSeed;
      let dx = lockFlow[mSeed * 3];
      let dy = lockFlow[mSeed * 3 + 1];
      let dz = lockFlow[mSeed * 3 + 2];
      const isTiedAttachedSeed = hasTiedGatherHubs && isDetachedM[mSeed] === 0;
      const seedTargetHub = isTiedAttachedSeed
        ? selectTargetGatherHub(s0.px)
        : null;

      for (let step = 0; step < maxDnSteps; step++) {
        if (
          !stepAlongSurface(px, py, pz, mCur, dx, dy, dz, 1, stepSize, stepState)
        ) {
          break;
        }
        const qx = stepState[0],
          qy = stepState[1],
          qz = stepState[2];
        const mNext = stepState[3] | 0;
        const stepTunneled = stepState[4] > 0.5;
        const curStillOnAttachedScalp =
          isDetachedM[mCur] === 0 && isDetachedM[mNext] === 0;

        if (
          detachedCount > 16 &&
          isDetachedM[mNext] === 1 &&
          Math.abs(samples[scalpTriIdx[mNext]].ny) > 0.82
        ) {
          break;
        }

        if (isTiedAttachedSeed && seedTargetHub && curStillOnAttachedScalp) {
          if (
            qy < foreheadHairlineY - faceUnit * 0.04 &&
            Math.abs(samples[scalpTriIdx[mNext]].ny) > 0.88
          ) {
            break;
          }
          if (
            isBilateralTwinTailHubs &&
            (px - twinTailPartX) * (qx - twinTailPartX) <= 0
          ) {
            break;
          }
          // Block forward climb onto forehead/face, while allowing full upward nape & behind-ear climb into the tie throat!
          if (
            qz > noseZ - faceUnit * 0.36 &&
            py < foreheadHairlineY &&
            qy > py + 0.0042 &&
            qz > pz + 0.0012
          ) {
            break;
          }
          // Gather-sink convergence guard: once an attached scalp lock reaches its target gather hub basin,
          // never let it slide away along an open cap rim or turn >90 deg away from `cuffCenter`!
          const toCuffX = seedTargetHub.cuffCenter[0] - px;
          const toCuffY = seedTargetHub.cuffCenter[1] - py;
          const toCuffZ = seedTargetHub.cuffCenter[2] - pz;
          const dPrevCuff = Math.hypot(toCuffX, toCuffY, toCuffZ);
          const dNextCuff = Math.hypot(
            qx - seedTargetHub.cuffCenter[0],
            qy - seedTargetHub.cuffCenter[1],
            qz - seedTargetHub.cuffCenter[2]
          );
          const stepToCuffDot =
            (qx - px) * toCuffX + (qy - py) * toCuffY + (qz - pz) * toCuffZ;
          if (
            dPrevCuff <=
              Math.max(faceUnit * 0.42, seedTargetHub.outerRadius * 2.85) &&
            (dNextCuff > dPrevCuff + faceUnit * 0.0005 || stepToCuffDot <= 0)
          ) {
            break;
          }
          if (cranialPolarityDirections) {
            const polYSeed =
              cranialPolarityDirections[scalpActivePos[mSeed] * 3 + 1];
            const polYNext =
              cranialPolarityDirections[scalpActivePos[mNext] * 3 + 1];
            if (
              pz < cranCz + cranRz * 0.05 &&
              Math.abs(polYSeed) > 0.22 &&
              Math.abs(polYNext) > 0.22 &&
              polYSeed * polYNext < -0.05
            ) {
              break;
            }
          }
        } else if (!stepTunneled) {
          // Allow front-to-back swept pompadours (`Tripo`) and supra-auricular S-arches (`gitl hair.glb`)
          // to arch upward whenever sweeping BACKWARD (`qz < pz - 0.0012`) above `earCy - faceUnit * 0.15`;
          // block upward climb on lower hanging hair (`py < chinY`) or forward-moving face locks!
          if (py < chinY && qy > py + 0.0042) {
            break;
          }
          if (isShortHaircut) {
            if (py < earCy - faceUnit * 0.06 && qy > py + 0.0042) {
              break;
            }
          } else if (
            py < foreheadHairlineY &&
            qy > py + 0.0042 &&
            (qz >= pz - 0.0012 || py < earCy - faceUnit * 0.15)
          ) {
            break;
          }

          // Gender-neutral Short-Hair & Swept-Temple Behind-the-Ear Termination Heuristic:
          // On short/nape-length haircuts (`earTuckLengthFactor < 0.38`) OR braided busts with neat swept-back temples (`templeIsShortSwept`),
          // lateral temple locks sweep backward behind the ear to the occipital gather without shooting out as stray long strands!
          if (
            !hasTiedGatherHubs &&
            (earTuckLengthFactor < 0.38 || templeIsShortSwept) &&
            isLateralTempleOrigin
          ) {
            if (isDetachedM[mCur] === 0 && isDetachedM[mNext] === 1) {
              break;
            }
            const maxTempleArc = templeIsShortSwept
              ? faceUnit * 0.56
              : faceUnit * 0.34;
            const passedBehindEar =
              qz < earCz - earRz * (0.95 + 0.45 * templeFill);
            const droppedBelowEarRear =
              qz < earCz - earRz * 0.35 &&
              qy < earCy - earRy * (templeIsShortSwept ? 1.05 : 0.78);
            if (
              (passedBehindEar && upLen + dnLen > maxTempleArc) ||
              droppedBelowEarRear
            ) {
              break;
            }
          }
        }

        // Stop cleanly at sharp sculpted tuft step-offs on short multi-tuft hair,
        // while allowing long behind-the-ear tucked locks and alternating detached braid lobes / cuff transitions to continue smoothly!
        if (!stepTunneled) {
          const sPrevTri = samples[scalpTriIdx[mCur]];
          const sNextTri = samples[scalpTriIdx[mNext]];
          const rawNormDot =
            sPrevTri.nx * sNextTri.nx +
            sPrevTri.ny * sNextTri.ny +
            sPrevTri.nz * sNextTri.nz;
          const proxyNormDot =
            sPrevTri.pnx * sNextTri.pnx +
            sPrevTri.pny * sNextTri.pny +
            sPrevTri.pnz * sNextTri.pnz;
          const isDetachedStep =
            isDetachedM[mCur] === 1 || isDetachedM[mNext] === 1;
          if (isDetachedStep) {
            if (
              proxyNormDot < -0.25 ||
              (rawNormDot < 0.32 &&
                Math.abs(Math.abs(sPrevTri.ny) - Math.abs(sNextTri.ny)) > 0.45)
            ) {
              break;
            }
          } else if (isTiedAttachedSeed || earTuckLengthFactor > 0.45) {
            if (
              rawNormDot < 0.05 &&
              proxyNormDot < 0.18 &&
              sNextTri.cavity > 0.52
            ) {
              break;
            }
          } else if (rawNormDot < 0.08 && sNextTri.cavity > 0.48) {
            break;
          }
        }

        if (dnCount >= 14) {
          const prev14Idx = (dnCount - 14) * 3;
          const netDisp = Math.hypot(
            qx - dnPtsBuf[prev14Idx],
            qy - dnPtsBuf[prev14Idx + 1],
            qz - dnPtsBuf[prev14Idx + 2]
          );
          if (netDisp < stepSize * 5.6) break;
        }

        const segD = Math.hypot(qx - px, qy - py, qz - pz);
        if (upLen + dnLen + segD > localMaxLockArc) break;
        dnLen += segD;

        dnPtsBuf[dnCount * 3] = qx;
        dnPtsBuf[dnCount * 3 + 1] = qy;
        dnPtsBuf[dnCount * 3 + 2] = qz;
        dnTriBuf[dnCount] = mNext;
        dnCount++;

        const nfx = lockFlow[mNext * 3];
        const nfy = lockFlow[mNext * 3 + 1];
        const nfz = lockFlow[mNext * 3 + 2];
        const dnDot = nfx * dx + nfy * dy + nfz * dz;
        const allowBraidWeaveTurnDn =
          isDetachedM[mNext] === 1 && nfy < -0.14 && dnDot > -0.26;
        if (!stepTunneled && dnDot < 0.18 && !allowBraidWeaveTurnDn) {
          break;
        }

        const blendNew = stepTunneled ? 0.85 : 0.72;
        const blendOld = 1 - blendNew;
        dx = dx * blendOld + nfx * blendNew;
        dy = dy * blendOld + nfy * blendNew;
        dz = dz * blendOld + nfz * blendNew;
        const dl = Math.hypot(dx, dy, dz) || 1;
        dx /= dl;
        dy /= dl;
        dz /= dl;
        px = qx;
        py = qy;
        pz = qz;
        mCur = mNext;
      }
    }

    const nPts = upCount + 1 + dnCount;
    if (nPts < 2) {
      if (isDetachedM[mSeed] === 1 && detachedCount > 12) {
        return {
          pts: new Float32Array(0),
          triIndices: new Int32Array(0),
          nPts: 0,
          arcLength: 0,
        };
      }
      // Micro-tuft fallback: short local lock segment aligned with `mSeed`'s tangent flow
      const halfSpan = Math.max(
        0.009,
        Math.sqrt(Math.max(1e-6, s0.area)) * 1.15
      );
      const fx = lockFlow[mSeed * 3];
      const fy = lockFlow[mSeed * 3 + 1];
      const fz = lockFlow[mSeed * 3 + 2];
      const pts = new Float32Array([
        s0.px - fx * halfSpan,
        s0.py - fy * halfSpan,
        s0.pz - fz * halfSpan,
        s0.px + fx * halfSpan,
        s0.py + fy * halfSpan,
        s0.pz + fz * halfSpan,
      ]);
      const triIndices = new Int32Array([mSeed, mSeed]);
      return { pts, triIndices, nPts: 2, arcLength: halfSpan * 2 };
    }

    const pts = new Float32Array(nPts * 3);
    const triIndices = new Int32Array(nPts);
    let writePtr = 0;

    for (let i = upCount - 1; i >= 0; i--) {
      pts[writePtr * 3] = upPtsBuf[i * 3];
      pts[writePtr * 3 + 1] = upPtsBuf[i * 3 + 1];
      pts[writePtr * 3 + 2] = upPtsBuf[i * 3 + 2];
      triIndices[writePtr] = upTriBuf[i];
      writePtr++;
    }

    pts[writePtr * 3] = s0.px;
    pts[writePtr * 3 + 1] = s0.py;
    pts[writePtr * 3 + 2] = s0.pz;
    triIndices[writePtr] = mSeed;
    writePtr++;

    for (let i = 0; i < dnCount; i++) {
      pts[writePtr * 3] = dnPtsBuf[i * 3];
      pts[writePtr * 3 + 1] = dnPtsBuf[i * 3 + 1];
      pts[writePtr * 3 + 2] = dnPtsBuf[i * 3 + 2];
      triIndices[writePtr] = dnTriBuf[i];
      writePtr++;
    }

    // Round out cranial-to-detached cuff tunnel transitions with 3 local C2 smoothing passes so the tie arch & first weave lobe never bend sharply
    if (hasTiedGatherHubs && nPts >= 5) {
      let transIdx = -1;
      for (let i = 1; i < nPts; i++) {
        if (isDetachedM[triIndices[i]] !== isDetachedM[triIndices[i - 1]]) {
          transIdx = i;
          break;
        }
      }
      if (transIdx > 0) {
        const iLo = Math.max(1, transIdx - 4);
        const iHi = Math.min(nPts - 2, transIdx + 4);
        const tmpPts = pts.slice();
        for (let pass = 0; pass < 3; pass++) {
          tmpPts.set(pts);
          for (let i = iLo; i <= iHi; i++) {
            pts[i * 3] =
              tmpPts[(i - 1) * 3] * 0.28 +
              tmpPts[i * 3] * 0.44 +
              tmpPts[(i + 1) * 3] * 0.28;
            pts[i * 3 + 1] =
              tmpPts[(i - 1) * 3 + 1] * 0.28 +
              tmpPts[i * 3 + 1] * 0.44 +
              tmpPts[(i + 1) * 3 + 1] * 0.28;
            pts[i * 3 + 2] =
              tmpPts[(i - 1) * 3 + 2] * 0.28 +
              tmpPts[i * 3 + 2] * 0.44 +
              tmpPts[(i + 1) * 3 + 2] * 0.28;
          }
        }
      }
    }

    let arcLength = 0;
    let flowAlignSum = 0;
    for (let i = 1; i < nPts; i++) {
      const sdx = pts[i * 3] - pts[(i - 1) * 3];
      const sdy = pts[i * 3 + 1] - pts[(i - 1) * 3 + 1];
      const sdz = pts[i * 3 + 2] - pts[(i - 1) * 3 + 2];
      arcLength += Math.hypot(sdx, sdy, sdz);
      const mSeg = triIndices[i - 1];
      flowAlignSum +=
        sdx * lockFlow[mSeg * 3] +
        sdy * lockFlow[mSeg * 3 + 1] +
        sdz * lockFlow[mSeg * 3 + 2];
      if (
        cranialPolarityDirections &&
        !isDetachedM[mSeg] &&
        samples[scalpTriIdx[mSeg]].py >=
          (hasTiedGatherHubs ? chinY - faceUnit * 0.55 : chinY)
      ) {
        const aSeg = scalpActivePos[mSeg];
        flowAlignSum +=
          (sdx * cranialPolarityDirections[aSeg * 3] +
            sdy * cranialPolarityDirections[aSeg * 3 + 1] +
            sdz * cranialPolarityDirections[aSeg * 3 + 2]) *
          1.25;
      }
    }

    // Enforce strict unidirectional root-to-tip lock orientation (eliminates 180-deg anti-parallel locks)
    if (flowAlignSum < 0) {
      const half = nPts >>> 1;
      for (let i = 0; i < half; i++) {
        const j = nPts - 1 - i;
        for (let c = 0; c < 3; c++) {
          const tmpP = pts[i * 3 + c];
          pts[i * 3 + c] = pts[j * 3 + c];
          pts[j * 3 + c] = tmpP;
        }
        const tmpT = triIndices[i];
        triIndices[i] = triIndices[j];
        triIndices[j] = tmpT;
      }
    }

    return { pts, triIndices, nPts, arcLength };
  };

  // Discover natural downstream sculpted lock tips (no topological neighbor further along +lockFlow)
  // Exclude ear-cutout rim triangles on long hairstyles because those triangles funnel BEHIND the ear rather than terminating at the ear!
  const tipSeeds: number[] = [];
  for (let m = 0; m < M; m++) {
    if (earTuckLengthFactor > 0.42 && hasEarCutoutBoundary[m] === 1) continue;
    const t = scalpTriIdx[m];
    const s = samples[t];
    if (isDetachedM[m] === 1 && Math.abs(s.ny) > 0.82 && detachedCount > 16) {
      continue;
    }
    const fx = lockFlow[m * 3];
    const fy = lockFlow[m * 3 + 1];
    const fz = lockFlow[m * 3 + 2];

    let maxForward = 0;
    for (let k = 0; k < 3; k++) {
      const w = triWeldedIndices[t * 3 + k];
      for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
        const nb = vertScalpTris[ptr];
        if (nb === m) continue;
        const snb = samples[scalpTriIdx[nb]];
        const fwd =
          (snb.px - s.px) * fx + (snb.py - s.py) * fy + (snb.pz - s.pz) * fz;
        if (fwd > maxForward) maxForward = fwd;
      }
    }

    if (maxForward < 0.0055) {
      tipSeeds.push(m);
    }
  }

  // Sort tip seeds so lowest / most prominent sculpted hero locks (e.g. cheek S-lock & chest locks) seed first
  tipSeeds.sort((a, b) => {
    const sa = samples[scalpTriIdx[a]];
    const sb = samples[scalpTriIdx[b]];
    const scoreA = -sa.py + (hasRibbonBoundary[a] ? 0.25 : 0);
    const scoreB = -sb.py + (hasRibbonBoundary[b] ? 0.25 : 0);
    return scoreB - scoreA;
  });

  // Track surface coverage distance `triMinDistSq[m]` across all M active scalp triangles
  const triMinDistSq = new Float64Array(M).fill(Infinity);
  const rawLocks: RawTracedLock[] = [];
  const maxMacroLocks = isShortHaircut ? 460 : M > 15000 ? 480 : 360;
  const coverRadius = isShortHaircut ? 0.028 : 0.036;

  const markCoverage = (traced: RawTracedLock) => {
    const { pts, nPts } = traced;
    for (let p = 0; p < nPts; p++) {
      const x = pts[p * 3];
      const y = pts[p * 3 + 1];
      const z = pts[p * 3 + 2];

      let tx: number, ty: number, tz: number;
      if (p === 0) {
        tx = pts[3] - x;
        ty = pts[4] - y;
        tz = pts[5] - z;
      } else {
        tx = x - pts[(p - 1) * 3];
        ty = y - pts[(p - 1) * 3 + 1];
        tz = z - pts[(p - 1) * 3 + 2];
      }
      const tl = Math.hypot(tx, ty, tz) || 1;
      tx /= tl;
      ty /= tl;
      tz /= tl;

      const minGx = Math.floor((x - coverRadius) / triCellSize);
      const maxGx = Math.floor((x + coverRadius) / triCellSize);
      const minGy = Math.floor((y - coverRadius) / triCellSize);
      const maxGy = Math.floor((y + coverRadius) / triCellSize);
      const minGz = Math.floor((z - coverRadius) / triCellSize);
      const maxGz = Math.floor((z + coverRadius) / triCellSize);

      for (let gz = minGz; gz <= maxGz; gz++) {
        for (let gy = minGy; gy <= maxGy; gy++) {
          for (let gx = minGx; gx <= maxGx; gx++) {
            let m = triCellHead[hashGrid3D(gx, gy, gz)];
            while (m !== -1) {
              const s = samples[scalpTriIdx[m]];
              const dx = s.px - x;
              const dy = s.py - y;
              const dz = s.pz - z;
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 < triMinDistSq[m]) {
                const fDot =
                  lockFlow[m * 3] * tx +
                  lockFlow[m * 3 + 1] * ty +
                  lockFlow[m * 3 + 2] * tz;
                if (fDot > 0.15) {
                  triMinDistSq[m] = d2;
                }
              }
              m = triCellNext[m];
            }
          }
        }
      }
    }
  };

  // Phase 1: Seed primary Macro-Locks from prominent sculpted lock tips
  const tipMinUncoveredSq = isShortHaircut ? 0.017 * 0.017 : 0.021 * 0.021;
  const minPrimaryLockLen =
    earTuckLengthFactor > 0.5 ? Math.max(0.18, faceUnit * 0.44) : 0.028;
  for (let i = 0; i < tipSeeds.length && rawLocks.length < 220; i++) {
    const mTip = tipSeeds[i];
    if (triMinDistSq[mTip] <= tipMinUncoveredSq) continue;
    const traced = traceBidirectionalLock(mTip);
    const reqPrimaryLen =
      isBilateralTwinTailHubs && isDetachedM[mTip] === 1
        ? Math.max(0.095, faceUnit * 0.34)
        : isDetachedM[mTip] === 1 || hasTiedGatherHubs
          ? 0.036
          : templeIsShortSwept
            ? Math.max(0.055, faceUnit * 0.18)
            : minPrimaryLockLen;
    if (traced.arcLength < reqPrimaryLen) continue;
    rawLocks.push(traced);
    markCoverage(traced);
  }

  // Phase 2: Farthest-point complete surface coverage fill (covers all layered short-hair tufts, braid weave lobes, brush tail & crown locks)
  const targetCoverDistSq =
    hasDetachedBraidOrTail ? 0.016 * 0.016 : isShortHaircut ? 0.017 * 0.017 : 0.021 * 0.021;
  const minPhase2LongLockLen = Math.max(0.22, faceUnit * 0.52);
  while (rawLocks.length < maxMacroLocks) {
    let worstM = -1;
    let worstScore = targetCoverDistSq;

    for (let m = 0; m < M; m++) {
      const d2 = triMinDistSq[m];
      if (d2 <= targetCoverDistSq) continue;
      const sm = samples[scalpTriIdx[m]];
      if (
        isDetachedM[m] === 1 &&
        Math.abs(sm.ny) > 0.82 &&
        detachedCount > 16
      ) {
        continue;
      }
      const cappedD2 = Math.min(0.16, d2);
      const crownPriority =
        1 +
        0.22 * sm.yNorm +
        0.18 * earCutoutWeight[m] +
        (isDetachedM[m] === 1 ? 0.24 : 0);
      const score = cappedD2 * crownPriority;
      if (score > worstScore) {
        worstScore = score;
        worstM = m;
      }
    }

    if (worstM === -1) break;

    const traced = traceBidirectionalLock(worstM);
    // Preserve genuine braid weave lobes, lower brush tufts, tied crown/behind-ear/nape gather locks, and swept-back temple locks
    const minReqPhase2 =
      isBilateralTwinTailHubs && isDetachedM[worstM] === 1
        ? Math.max(0.095, faceUnit * 0.34)
        : isDetachedM[worstM] === 1 || hasTiedGatherHubs
          ? 0.032
          : isShortHaircut
            ? 0.032
            : templeIsShortSwept
              ? Math.max(0.055, faceUnit * 0.18)
              : earTuckLengthFactor > 0.5
                ? minPhase2LongLockLen
                : 0.032;
    if (traced.arcLength < minReqPhase2) {
      triMinDistSq[worstM] = 0;
      continue;
    }
    rawLocks.push(traced);
    markCoverage(traced);
    // Guarantee strict termination even on degenerate triangles
    if (triMinDistSq[worstM] > targetCoverDistSq * 0.5) {
      triMinDistSq[worstM] = 0;
    }
  }

  if (rawLocks.length === 0) {
    return { locks: [], triangleLockIds };
  }

  // Biological Scalp-to-Plume Lock Welding:
  // On styled collected hairstyles (`hasTiedGatherHubs`), tail and braid volume is supplied 100% by hair growing from
  // cranial scalp roots and swept under tension over the convex skull — zero mid-air floating braid/tail roots and
  // zero pre-pinched holes!
  if (hasTiedGatherHubs && tiedGatherHubs && tiedGatherHubs.length > 0) {
    const computeRawLockArc = (pts: Float32Array, nPts: number): number => {
      let acc = 0;
      for (let i = 1; i < nPts; i++) {
        acc += Math.hypot(
          pts[i * 3] - pts[(i - 1) * 3],
          pts[i * 3 + 1] - pts[(i - 1) * 3 + 1],
          pts[i * 3 + 2] - pts[(i - 1) * 3 + 2]
        );
      }
      return acc;
    };

    const evalLockUnitTangent = (
      pts: Float32Array,
      nPts: number,
      idx: number
    ): [number, number, number] => {
      const i0 = Math.max(0, idx - 2);
      const i1 = Math.min(nPts - 1, idx + 2);
      let tx = pts[i1 * 3] - pts[i0 * 3];
      let ty = pts[i1 * 3 + 1] - pts[i0 * 3 + 1];
      let tz = pts[i1 * 3 + 2] - pts[i0 * 3 + 2];
      const tl = Math.hypot(tx, ty, tz) || 1;
      return [tx / tl, ty / tl, tz / tl];
    };

    const spliceWithHermiteBridge = (
      upLock: RawTracedLock,
      rawUpEndIdx: number,
      dnLock: RawTracedLock,
      rawDnStartIdx: number,
      hub?: (typeof tiedGatherHubs)[number]
    ): RawTracedLock => {
      let upEndIdx = rawUpEndIdx;
      let dnStartIdx = rawDnStartIdx;

      if (hub) {
        // Across a gathered tie throat (`Pass W2`), trim `upEndIdx` strictly upstream of `hub.cuffCenter`
        // so the cranial segment monotonically approaches the tie, and advance `dnStartIdx` ~1.15 * outerRadius
        // downstream along the upper plume so the downward arch turns smoothly without a hairpin V-kink!
        const axSrc = hub.exitFlowDir ?? hub.outSkullDir;
        const axL = Math.hypot(axSrc[0], axSrc[1], axSrc[2]) || 1;
        const axX = axSrc[0] / axL;
        const axY = axSrc[1] / axL;
        const axZ = axSrc[2] / axL;

        const outSrc = hub.outSkullDir;
        const outL = Math.hypot(outSrc[0], outSrc[1], outSrc[2]) || 1;
        const outX = outSrc[0] / outL;
        const outY = outSrc[1] / outL;
        const outZ = outSrc[2] / outL;

        const minUpIdx = Math.max(1, Math.min(2, rawUpEndIdx));
        const basinR = Math.max(faceUnit * 0.36, hub.outerRadius * 2.6);
        while (upEndIdx > minUpIdx) {
          const cx = upLock.pts[upEndIdx * 3];
          const cy = upLock.pts[upEndIdx * 3 + 1];
          const cz = upLock.pts[upEndIdx * 3 + 2];
          const px = upLock.pts[(upEndIdx - 1) * 3];
          const py = upLock.pts[(upEndIdx - 1) * 3 + 1];
          const pz = upLock.pts[(upEndIdx - 1) * 3 + 2];
          const dCur = Math.hypot(
            cx - hub.cuffCenter[0],
            cy - hub.cuffCenter[1],
            cz - hub.cuffCenter[2]
          );
          const dPrev = Math.hypot(
            px - hub.cuffCenter[0],
            py - hub.cuffCenter[1],
            pz - hub.cuffCenter[2]
          );
          const sSkullCur =
            (cx - hub.cuffCenter[0]) * outX +
            (cy - hub.cuffCenter[1]) * outY +
            (cz - hub.cuffCenter[2]) * outZ;
          if (
            dCur < hub.outerRadius * 0.68 ||
            sSkullCur > -hub.outerRadius * 0.08 ||
            (dPrev < basinR && dCur > dPrev - 1e-4)
          ) {
            upEndIdx--;
            continue;
          }
          break;
        }

        const maxDnAdvance = Math.min(dnLock.nPts - 3, rawDnStartIdx + 10);
        while (dnStartIdx < maxDnAdvance) {
          const dx = dnLock.pts[dnStartIdx * 3] - hub.cuffCenter[0];
          const dy = dnLock.pts[dnStartIdx * 3 + 1] - hub.cuffCenter[1];
          const dz = dnLock.pts[dnStartIdx * 3 + 2] - hub.cuffCenter[2];
          const dCur = Math.hypot(dx, dy, dz);
          const sCur = dx * axX + dy * axY + dz * axZ;
          if (dCur < hub.outerRadius * 1.15 || sCur < hub.outerRadius * 0.78) {
            dnStartIdx++;
            continue;
          }
          break;
        }

        // Build transverse clock-face basis `(uH, vH)` around `hub.cuffCenter`
        let vHx = -axY * axX;
        let vHy = 1 - axY * axY;
        let vHz = -axY * axZ;
        let vHl = Math.hypot(vHx, vHy, vHz);
        if (vHl < 1e-4) {
          vHx = 0;
          vHy = 0;
          vHz = 1;
          vHl = 1;
        }
        vHx /= vHl;
        vHy /= vHl;
        vHz /= vHl;
        const uHx = vHy * axZ - vHz * axY;
        const uHy = vHz * axX - vHx * axZ;
        const uHz = vHx * axY - vHy * axX;

        const p0x = upLock.pts[upEndIdx * 3];
        const p0y = upLock.pts[upEndIdx * 3 + 1];
        const p0z = upLock.pts[upEndIdx * 3 + 2];
        const p1x = dnLock.pts[dnStartIdx * 3];
        const p1y = dnLock.pts[dnStartIdx * 3 + 1];
        const p1z = dnLock.pts[dnStartIdx * 3 + 2];

        // Azimuth-preserving throat waypoint `W_tie` centered inside the natural gathered bundle throat
        const r0x = p0x - hub.cuffCenter[0];
        const r0y = p0y - hub.cuffCenter[1];
        const r0z = p0z - hub.cuffCenter[2];
        const r1x = p1x - hub.cuffCenter[0];
        const r1y = p1y - hub.cuffCenter[1];
        const r1z = p1z - hub.cuffCenter[2];
        let uOff =
          (r0x * uHx + r0y * uHy + r0z * uHz) * 0.45 +
          (r1x * uHx + r1y * uHy + r1z * uHz) * 0.55;
        let vOff =
          (r0x * vHx + r0y * vHy + r0z * vHz) * 0.45 +
          (r1x * vHx + r1y * vHy + r1z * vHz) * 0.55;
        const offMag = Math.hypot(uOff, vOff);
        const maxThroatR = Math.max(
          0.003,
          Math.min(hub.innerRadius * 0.78, hub.outerRadius * 0.46)
        );
        if (offMag > maxThroatR && offMag > 1e-6) {
          const sR = maxThroatR / offMag;
          uOff *= sR;
          vOff *= sR;
        }

        const wx = hub.cuffCenter[0] + uHx * uOff + vHx * vOff;
        const wy = hub.cuffCenter[1] + uHy * uOff + vHy * vOff;
        const wz = hub.cuffCenter[2] + uHz * uOff + vHz * vOff;

        const [rawT0x, rawT0y, rawT0z] = evalLockUnitTangent(
          upLock.pts,
          upLock.nPts,
          upEndIdx
        );
        const [rawT1x, rawT1y, rawT1z] = evalLockUnitTangent(
          dnLock.pts,
          dnLock.nPts,
          dnStartIdx
        );

        const c0x = wx - p0x;
        const c0y = wy - p0y;
        const c0z = wz - p0z;
        const chord0 = Math.hypot(c0x, c0y, c0z) || 1e-4;
        const d0x = c0x / chord0;
        const d0y = c0y / chord0;
        const d0z = c0z / chord0;

        const c1x = p1x - wx;
        const c1y = p1y - wy;
        const c1z = p1z - wz;
        const chord1 = Math.hypot(c1x, c1y, c1z) || 1e-4;
        const d1x = c1x / chord1;
        const d1y = c1y / chord1;
        const d1z = c1z / chord1;

        // Forward-aligned endpoint & throat tangents so `p0 -> W_tie -> p1` forms a single smooth arch
        let t0x = rawT0x * 0.52 + d0x * 0.48;
        let t0y = rawT0y * 0.52 + d0y * 0.48;
        let t0z = rawT0z * 0.52 + d0z * 0.48;
        const t0l = Math.hypot(t0x, t0y, t0z) || 1;
        t0x /= t0l;
        t0y /= t0l;
        t0z /= t0l;

        let twx = d0x * 0.44 + d1x * 0.44 + axX * 0.24;
        let twy = d0y * 0.44 + d1y * 0.44 + axY * 0.24;
        let twz = d0z * 0.44 + d1z * 0.44 + axZ * 0.24;
        const twl = Math.hypot(twx, twy, twz) || 1;
        twx /= twl;
        twy /= twl;
        twz /= twl;

        let t1x = rawT1x * 0.64 + d1x * 0.36;
        let t1y = rawT1y * 0.64 + d1y * 0.36;
        let t1z = rawT1z * 0.64 + d1z * 0.36;
        const t1l = Math.hypot(t1x, t1y, t1z) || 1;
        t1x /= t1l;
        t1y /= t1l;
        t1z /= t1l;

        const spanPts = 5;
        const bridgeMidPts = spanPts + 1 + spanPts;
        const upCount = upEndIdx + 1;
        const dnCount = dnLock.nPts - dnStartIdx;
        const totalPts = upCount + bridgeMidPts + dnCount;
        const mergedPts = new Float32Array(totalPts * 3);
        const mergedTris = new Int32Array(totalPts);

        mergedPts.set(upLock.pts.subarray(0, upCount * 3), 0);
        mergedTris.set(upLock.triIndices.subarray(0, upCount), 0);

        let wPtr = upCount;
        const upTri = upLock.triIndices[upEndIdx];
        const dnTri = dnLock.triIndices[dnStartIdx];
        const upA = scalpActivePos[upTri];
        const cranFloorR =
          Math.hypot(
            (inferredRootPositions[upA * 3] - cranCx) / cranRx,
            (inferredRootPositions[upA * 3 + 1] - cranCy) / cranRy,
            (inferredRootPositions[upA * 3 + 2] - cranCz) / cranRz
          ) + 0.012;

        const hLen0 = THREE.MathUtils.clamp(
          chord0 * 0.38,
          0.003,
          Math.max(0.05, faceUnit * 0.24)
        );
        for (let b = 1; b <= spanPts; b++) {
          const u = b / (spanPts + 1);
          const u2 = u * u;
          const u3 = u2 * u;
          const h00 = 2 * u3 - 3 * u2 + 1;
          const h10 = u3 - 2 * u2 + u;
          const h01 = -2 * u3 + 3 * u2;
          const h11 = u3 - u2;
          let bx =
            h00 * p0x +
            h10 * (t0x * hLen0) +
            h01 * wx +
            h11 * (twx * hLen0);
          let by =
            h00 * p0y +
            h10 * (t0y * hLen0) +
            h01 * wy +
            h11 * (twy * hLen0);
          let bz =
            h00 * p0z +
            h10 * (t0z * hLen0) +
            h01 * wz +
            h11 * (twz * hLen0);

          if (u < 0.8) {
            const fade = 1 - smoothstepMacro(0.2, 0.8, u);
            const rx = (bx - cranCx) / cranRx;
            const ry = (by - cranCy) / cranRy;
            const rz = (bz - cranCz) / cranRz;
            const q = Math.hypot(rx, ry, rz);
            const minQ = Math.min(1.015, cranFloorR * (1 - 0.1 * u));
            if (q > 1e-5 && q < minQ) {
              const sOut = 1 + (minQ / q - 1) * fade;
              bx = cranCx + rx * sOut * cranRx;
              by = cranCy + ry * sOut * cranRy;
              bz = cranCz + rz * sOut * cranRz;
            }
          }

          mergedPts[wPtr * 3] = bx;
          mergedPts[wPtr * 3 + 1] = by;
          mergedPts[wPtr * 3 + 2] = bz;
          mergedTris[wPtr] = upTri;
          wPtr++;
        }

        // Exact throat waypoint `W_tie`
        mergedPts[wPtr * 3] = wx;
        mergedPts[wPtr * 3 + 1] = wy;
        mergedPts[wPtr * 3 + 2] = wz;
        mergedTris[wPtr] = dnTri;
        wPtr++;

        const hLen1 = THREE.MathUtils.clamp(
          chord1 * 0.38,
          0.003,
          Math.max(0.05, faceUnit * 0.24)
        );
        for (let b = 1; b <= spanPts; b++) {
          const u = b / (spanPts + 1);
          const u2 = u * u;
          const u3 = u2 * u;
          const h00 = 2 * u3 - 3 * u2 + 1;
          const h10 = u3 - 2 * u2 + u;
          const h01 = -2 * u3 + 3 * u2;
          const h11 = u3 - u2;
          mergedPts[wPtr * 3] =
            h00 * wx +
            h10 * (twx * hLen1) +
            h01 * p1x +
            h11 * (t1x * hLen1);
          mergedPts[wPtr * 3 + 1] =
            h00 * wy +
            h10 * (twy * hLen1) +
            h01 * p1y +
            h11 * (t1y * hLen1);
          mergedPts[wPtr * 3 + 2] =
            h00 * wz +
            h10 * (twz * hLen1) +
            h01 * p1z +
            h11 * (t1z * hLen1);
          mergedTris[wPtr] = dnTri;
          wPtr++;
        }

        mergedPts.set(
          dnLock.pts.subarray(dnStartIdx * 3, dnLock.nPts * 3),
          wPtr * 3
        );
        mergedTris.set(
          dnLock.triIndices.subarray(dnStartIdx, dnLock.nPts),
          wPtr
        );

        // Gentle flexural relaxation across the arch so scalp -> tie -> plume curvature stays elevated & silky
        if (totalPts >= 8) {
          const sLo = Math.max(1, upCount - 3);
          const sHi = Math.min(totalPts - 2, upCount + bridgeMidPts + 3);
          const tmpWeld = mergedPts.slice();
          for (let pass = 0; pass < 2; pass++) {
            tmpWeld.set(mergedPts);
            for (let k = sLo; k <= sHi; k++) {
              mergedPts[k * 3] =
                tmpWeld[(k - 1) * 3] * 0.18 +
                tmpWeld[k * 3] * 0.64 +
                tmpWeld[(k + 1) * 3] * 0.18;
              mergedPts[k * 3 + 1] =
                tmpWeld[(k - 1) * 3 + 1] * 0.18 +
                tmpWeld[k * 3 + 1] * 0.64 +
                tmpWeld[(k + 1) * 3 + 1] * 0.18;
              mergedPts[k * 3 + 2] =
                tmpWeld[(k - 1) * 3 + 2] * 0.18 +
                tmpWeld[k * 3 + 2] * 0.64 +
                tmpWeld[(k + 1) * 3 + 2] * 0.18;
            }
          }
        }

        return {
          pts: mergedPts,
          triIndices: mergedTris,
          nPts: totalPts,
          arcLength: computeRawLockArc(mergedPts, totalPts),
        };
      }

      // Trim trailing stations or leading stations if intra-plume segments slightly overlap
      const minUpEnd = Math.max(1, Math.floor(rawUpEndIdx * 0.45));
      const maxDnStart = Math.min(dnLock.nPts - 2, rawDnStartIdx + 5);

      for (let trimIter = 0; trimIter < 10; trimIter++) {
        const p0xT = upLock.pts[upEndIdx * 3];
        const p0yT = upLock.pts[upEndIdx * 3 + 1];
        const p0zT = upLock.pts[upEndIdx * 3 + 2];
        const p1xT = dnLock.pts[dnStartIdx * 3];
        const p1yT = dnLock.pts[dnStartIdx * 3 + 1];
        const p1zT = dnLock.pts[dnStartIdx * 3 + 2];
        const gx = p1xT - p0xT;
        const gy = p1yT - p0yT;
        const gz = p1zT - p0zT;
        const gLen = Math.hypot(gx, gy, gz);
        if (gLen < 0.002) break;
        const [utx, uty, utz] = evalLockUnitTangent(
          upLock.pts,
          upLock.nPts,
          upEndIdx
        );
        const [dtx, dty, dtz] = evalLockUnitTangent(
          dnLock.pts,
          dnLock.nPts,
          dnStartIdx
        );
        const fwd0 = (gx * utx + gy * uty + gz * utz) / gLen;
        const fwd1 = (gx * dtx + gy * dty + gz * dtz) / gLen;
        if (fwd0 < 0.15 && upEndIdx > minUpEnd) {
          upEndIdx--;
          continue;
        }
        if (fwd1 < 0.08 && dnStartIdx < maxDnStart) {
          dnStartIdx++;
          continue;
        }
        break;
      }

      const upCount = upEndIdx + 1;
      const dnCount = dnLock.nPts - dnStartIdx;
      const p0x = upLock.pts[upEndIdx * 3];
      const p0y = upLock.pts[upEndIdx * 3 + 1];
      const p0z = upLock.pts[upEndIdx * 3 + 2];
      const p1x = dnLock.pts[dnStartIdx * 3];
      const p1y = dnLock.pts[dnStartIdx * 3 + 1];
      const p1z = dnLock.pts[dnStartIdx * 3 + 2];

      const [t0x, t0y, t0z] = evalLockUnitTangent(
        upLock.pts,
        upLock.nPts,
        upEndIdx
      );
      const [t1x, t1y, t1z] = evalLockUnitTangent(
        dnLock.pts,
        dnLock.nPts,
        dnStartIdx
      );

      const chord = Math.hypot(p1x - p0x, p1y - p0y, p1z - p0z);
      const bridgeMidPts = chord > 0.005 ? 6 : chord > 0.0015 ? 2 : 0;
      const handleLen = THREE.MathUtils.clamp(
        chord * 0.4,
        0.003,
        Math.max(0.042, faceUnit * 0.22)
      );
      const m0x = t0x * handleLen;
      const m0y = t0y * handleLen;
      const m0z = t0z * handleLen;
      const m1x = t1x * handleLen;
      const m1y = t1y * handleLen;
      const m1z = t1z * handleLen;

      const totalPts = upCount + bridgeMidPts + dnCount;
      const mergedPts = new Float32Array(totalPts * 3);
      const mergedTris = new Int32Array(totalPts);

      mergedPts.set(upLock.pts.subarray(0, upCount * 3), 0);
      mergedTris.set(upLock.triIndices.subarray(0, upCount), 0);

      let wPtr = upCount;
      const upTri = upLock.triIndices[upEndIdx];
      const dnTri = dnLock.triIndices[dnStartIdx];
      const upA = scalpActivePos[upTri];
      const cranFloorR =
        Math.hypot(
          (inferredRootPositions[upA * 3] - cranCx) / cranRx,
          (inferredRootPositions[upA * 3 + 1] - cranCy) / cranRy,
          (inferredRootPositions[upA * 3 + 2] - cranCz) / cranRz
        ) + 0.015;

      for (let b = 1; b <= bridgeMidPts; b++) {
        const u = b / (bridgeMidPts + 1);
        const u2 = u * u;
        const u3 = u2 * u;
        const h00 = 2 * u3 - 3 * u2 + 1;
        const h10 = u3 - 2 * u2 + u;
        const h01 = -2 * u3 + 3 * u2;
        const h11 = u3 - u2;
        let bx = h00 * p0x + h10 * m0x + h01 * p1x + h11 * m1x;
        let by = h00 * p0y + h10 * m0y + h01 * p1y + h11 * m1y;
        let bz = h00 * p0z + h10 * m0z + h01 * p1z + h11 * m1z;

        // Keep cranial departure half of the sweep curve outside the convex skull ellipsoid
        if (u <= 0.55) {
          const rx = (bx - cranCx) / cranRx;
          const ry = (by - cranCy) / cranRy;
          const rz = (bz - cranCz) / cranRz;
          const q = Math.hypot(rx, ry, rz);
          const minQ = Math.min(1.02, cranFloorR * (1 - 0.12 * u));
          if (q > 1e-5 && q < minQ) {
            const sOut = minQ / q;
            bx = cranCx + rx * sOut * cranRx;
            by = cranCy + ry * sOut * cranRy;
            bz = cranCz + rz * sOut * cranRz;
          }
        }

        mergedPts[wPtr * 3] = bx;
        mergedPts[wPtr * 3 + 1] = by;
        mergedPts[wPtr * 3 + 2] = bz;
        mergedTris[wPtr] = u < 0.5 ? upTri : dnTri;
        wPtr++;
      }

      mergedPts.set(
        dnLock.pts.subarray(dnStartIdx * 3, dnLock.nPts * 3),
        wPtr * 3
      );
      mergedTris.set(
        dnLock.triIndices.subarray(dnStartIdx, dnLock.nPts),
        wPtr
      );

      if (totalPts >= 6) {
        const sLo = Math.max(1, upCount - 4);
        const sHi = Math.min(totalPts - 2, upCount + bridgeMidPts + 4);
        const tmpWeld = mergedPts.slice();
        for (let pass = 0; pass < 3; pass++) {
          tmpWeld.set(mergedPts);
          for (let k = sLo; k <= sHi; k++) {
            mergedPts[k * 3] =
              tmpWeld[(k - 1) * 3] * 0.27 +
              tmpWeld[k * 3] * 0.46 +
              tmpWeld[(k + 1) * 3] * 0.27;
            mergedPts[k * 3 + 1] =
              tmpWeld[(k - 1) * 3 + 1] * 0.27 +
              tmpWeld[k * 3 + 1] * 0.46 +
              tmpWeld[(k + 1) * 3 + 1] * 0.27;
            mergedPts[k * 3 + 2] =
              tmpWeld[(k - 1) * 3 + 2] * 0.27 +
              tmpWeld[k * 3 + 2] * 0.46 +
              tmpWeld[(k + 1) * 3 + 2] * 0.27;
          }
        }
      }

      return {
        pts: mergedPts,
        triIndices: mergedTris,
        nPts: totalPts,
        arcLength: computeRawLockArc(mergedPts, totalPts),
      };
    };

    // Pass W1: Chain lower detached braid weave & brush-tuft locks upstream through upper detached plume locks
    // so every detached lock reaches the upper plume shoulder before welding to cranial scalp roots.
    const chainSearchR = Math.max(0.06, faceUnit * 0.36);
    for (let hop = 0; hop < 6; hop++) {
      let chainedAny = false;
      for (let i = 0; i < rawLocks.length; i++) {
        const lk = rawLocks[i];
        if (lk.nPts < 2 || isDetachedM[lk.triIndices[0]] !== 1) continue;
        const sx = lk.pts[0];
        const sy = lk.pts[1];
        const sz = lk.pts[2];
        const hub = selectTargetGatherHub(sx);
        if (!hub) continue;
        const dHub = Math.hypot(
          sx - hub.cuffCenter[0],
          sy - hub.cuffCenter[1],
          sz - hub.cuffCenter[2]
        );
        if (
          dHub <= Math.max(faceUnit * 0.16, hub.outerRadius * 1.65) &&
          sy >= hub.cuffCenter[1] - hub.outerRadius * 1.15
        ) {
          continue;
        }

        let bestUpper = -1;
        let bestJoinK = -1;
        let bestD2 = chainSearchR * chainSearchR;
        for (let j = 0; j < rawLocks.length; j++) {
          if (j === i) continue;
          const cand = rawLocks[j];
          if (cand.nPts < 4) continue;
          if (
            isBilateralTwinTailHubs &&
            (cand.pts[0] - twinTailPartX) * (sx - twinTailPartX) < -1e-4
          ) {
            continue;
          }
          const candStartY = cand.pts[1];
          const candStartHubD = Math.hypot(
            cand.pts[0] - hub.cuffCenter[0],
            cand.pts[1] - hub.cuffCenter[1],
            cand.pts[2] - hub.cuffCenter[2]
          );
          if (
            candStartY <= sy + 0.008 &&
            candStartHubD >= dHub - 0.006
          ) {
            continue;
          }
          for (let k = 2; k < cand.nPts; k++) {
            if (isDetachedM[cand.triIndices[k]] !== 1) continue;
            const dx = cand.pts[k * 3] - sx;
            const dy = cand.pts[k * 3 + 1] - sy;
            const dz = cand.pts[k * 3 + 2] - sz;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < bestD2) {
              bestD2 = d2;
              bestUpper = j;
              bestJoinK = k;
            }
          }
        }

        if (bestUpper >= 0 && bestJoinK >= 1) {
          rawLocks[i] = spliceWithHermiteBridge(
            rawLocks[bestUpper],
            bestJoinK,
            lk,
            0
          );
          chainedAny = true;
        }
      }
      if (!chainedAny) break;
    }

    // Pass W2: Azimuth-preserving Scalp-to-Plume C2 Hermite welding around each gathered plume hub
    const wrapAngleDelta = (a: number, b: number): number => {
      let d = a - b;
      while (d > Math.PI) d -= Math.PI * 2;
      while (d < -Math.PI) d += Math.PI * 2;
      return Math.abs(d);
    };

    const consumedMask = new Uint8Array(rawLocks.length);

    for (let hi = 0; hi < tiedGatherHubs.length; hi++) {
      const hub = tiedGatherHubs[hi];
      const hubSideSign = hub.throatCenter[0] >= twinTailPartX ? 1 : -1;
      const axSrc = hub.exitFlowDir ?? hub.outSkullDir;
      let axX = axSrc[0];
      let axY = axSrc[1];
      let axZ = axSrc[2];
      const axL = Math.hypot(axX, axY, axZ) || 1;
      axX /= axL;
      axY /= axL;
      axZ /= axL;

      // Build transverse clock-face basis `(uHub, vHub)` with `vHub` oriented toward +Y (crown-ward)
      let vHx = -axY * axX;
      let vHy = 1 - axY * axY;
      let vHz = -axY * axZ;
      let vHl = Math.hypot(vHx, vHy, vHz);
      if (vHl < 1e-4) {
        vHx = 0;
        vHy = 0;
        vHz = 1;
        vHl = 1;
      }
      vHx /= vHl;
      vHy /= vHl;
      vHz /= vHl;
      const uHx = vHy * axZ - vHz * axY;
      const uHy = vHz * axX - vHx * axZ;
      const uHz = vHx * axY - vHy * axX;

      const evalHubTheta = (px: number, py: number, pz: number): number => {
        const rx = px - hub.cuffCenter[0];
        const ry = py - hub.cuffCenter[1];
        const rz = pz - hub.cuffCenter[2];
        return Math.atan2(
          rx * vHx + ry * vHy + rz * vHz,
          rx * uHx + ry * uHy + rz * uHz
        );
      };

      const belongsToHubSide = (px: number): boolean =>
        !isBilateralTwinTailHubs ||
        (px - twinTailPartX) * hubSideSign >= 0;

      interface CranialCandidate {
        lockIdx: number;
        departK: number;
        theta: number;
        isCranialOnly: boolean;
      }
      interface PlumeCandidate {
        lockIdx: number;
        enterK: number;
        theta: number;
      }

      const cranialPool: CranialCandidate[] = [];
      const plumeOnly: PlumeCandidate[] = [];
      const fullPlumeTargets: PlumeCandidate[] = [];
      const maxGatherReach = Math.max(
        0.09,
        faceUnit * 0.72,
        hub.outerRadius * 4.5
      );
      const maxPlumeMouthR = Math.max(
        faceUnit * 0.32,
        hub.outerRadius * 2.45
      );
      const minPlumeMouthY =
        hub.cuffCenter[1] - Math.max(faceUnit * 0.22, hub.outerRadius * 1.85);

      const isAtUpperPlumeMouth = (
        px: number,
        py: number,
        pz: number
      ): boolean =>
        py >= minPlumeMouthY &&
        Math.hypot(
          px - hub.cuffCenter[0],
          py - hub.cuffCenter[1],
          pz - hub.cuffCenter[2]
        ) <= maxPlumeMouthR;

      const evalHubMinDist = (px: number, py: number, pz: number): number =>
        Math.min(
          Math.hypot(
            px - hub.cuffCenter[0],
            py - hub.cuffCenter[1],
            pz - hub.cuffCenter[2]
          ),
          Math.hypot(
            px - hub.throatCenter[0],
            py - hub.throatCenter[1],
            pz - hub.throatCenter[2]
          )
        );

      // Measure maximum downstream plume reach from `hub.cuffCenter` so short collar fragments never hijack `fullPlumeTargets`
      let maxPlumeTipReach = 0;
      for (let i = 0; i < rawLocks.length; i++) {
        if (consumedMask[i]) continue;
        const lk = rawLocks[i];
        if (lk.nPts < 2 || !belongsToHubSide(lk.pts[0])) continue;
        if (isDetachedM[lk.triIndices[lk.nPts - 1]] !== 1) continue;
        const tx = lk.pts[(lk.nPts - 1) * 3];
        const ty = lk.pts[(lk.nPts - 1) * 3 + 1];
        const tz = lk.pts[(lk.nPts - 1) * 3 + 2];
        const dTip = Math.hypot(
          tx - hub.cuffCenter[0],
          ty - hub.cuffCenter[1],
          tz - hub.cuffCenter[2]
        );
        if (dTip > maxPlumeTipReach) maxPlumeTipReach = dTip;
      }
      const minGenuinePlumeReach = Math.max(
        hub.outerRadius * 2.4,
        maxPlumeTipReach * 0.35
      );

      for (let i = 0; i < rawLocks.length; i++) {
        if (consumedMask[i]) continue;
        const lk = rawLocks[i];
        if (lk.nPts < 2 || !belongsToHubSide(lk.pts[0])) continue;

        const startsDet = isDetachedM[lk.triIndices[0]] === 1;
        const endsDet = isDetachedM[lk.triIndices[lk.nPts - 1]] === 1;

        if (startsDet) {
          const tipIdx3 = (lk.nPts - 1) * 3;
          const tipReach = Math.hypot(
            lk.pts[tipIdx3] - hub.cuffCenter[0],
            lk.pts[tipIdx3 + 1] - hub.cuffCenter[1],
            lk.pts[tipIdx3 + 2] - hub.cuffCenter[2]
          );
          if (
            isAtUpperPlumeMouth(lk.pts[0], lk.pts[1], lk.pts[2]) &&
            tipReach >= minGenuinePlumeReach
          ) {
            const th = evalHubTheta(lk.pts[0], lk.pts[1], lk.pts[2]);
            plumeOnly.push({ lockIdx: i, enterK: 0, theta: th });
          } else {
            // Discard unchained lower-plume fragments or short sideways upper-collar stubs so cranial locks only weld into genuine tails/braids
            consumedMask[i] = 1;
          }
        } else {
          let lastAttachedK = lk.nPts - 1;
          for (let k = 0; k < lk.nPts; k++) {
            if (isDetachedM[lk.triIndices[k]] === 0) {
              lastAttachedK = k;
            } else {
              break;
            }
          }
          // Find the cranial station of closest approach to the gather hub (trimming any rim-deflection tail)
          let departK = lastAttachedK;
          let minHubDist = evalHubMinDist(
            lk.pts[lastAttachedK * 3],
            lk.pts[lastAttachedK * 3 + 1],
            lk.pts[lastAttachedK * 3 + 2]
          );
          if (!endsDet && lastAttachedK >= 2) {
            for (let k = 1; k <= lastAttachedK; k++) {
              const dk = evalHubMinDist(
                lk.pts[k * 3],
                lk.pts[k * 3 + 1],
                lk.pts[k * 3 + 2]
              );
              if (dk < minHubDist - 0.0005) {
                minHubDist = dk;
                departK = k;
              }
            }
          }
          const rootHubDist = evalHubMinDist(lk.pts[0], lk.pts[1], lk.pts[2]);
          const genuinelyApproachesHub =
            endsDet || rootHubDist > minHubDist + 0.006;

          if (
            !genuinelyApproachesHub &&
            rootHubDist < Math.max(faceUnit * 0.28, hub.outerRadius * 2.15)
          ) {
            // Discard internal buried cap-shelf fragments starting right under the tie and moving away from the hub
            consumedMask[i] = 1;
            continue;
          }

          if (!endsDet && departK < lastAttachedK && minHubDist <= maxGatherReach) {
            // Trim trailing rim-deflection points that moved away after reaching the gather basin
            const trimmedCount = departK + 1;
            rawLocks[i] = {
              pts: lk.pts.slice(0, trimmedCount * 3),
              triIndices: lk.triIndices.slice(0, trimmedCount),
              nPts: trimmedCount,
              arcLength: computeRawLockArc(lk.pts, trimmedCount),
            };
          }

          if ((minHubDist <= maxGatherReach && genuinelyApproachesHub) || endsDet) {
            const curLk = rawLocks[i];
            const th = evalHubTheta(
              curLk.pts[departK * 3],
              curLk.pts[departK * 3 + 1],
              curLk.pts[departK * 3 + 2]
            );
            cranialPool.push({
              lockIdx: i,
              departK,
              theta: th,
              isCranialOnly: !endsDet,
            });
          }
          if (endsDet && lastAttachedK + 1 < lk.nPts) {
            const tipIdx3 = (lk.nPts - 1) * 3;
            const tipReach = Math.hypot(
              lk.pts[tipIdx3] - hub.cuffCenter[0],
              lk.pts[tipIdx3 + 1] - hub.cuffCenter[1],
              lk.pts[tipIdx3 + 2] - hub.cuffCenter[2]
            );
            const enterK = lastAttachedK + 1;
            const ex = lk.pts[enterK * 3];
            const ey = lk.pts[enterK * 3 + 1];
            const ez = lk.pts[enterK * 3 + 2];
            if (
              isAtUpperPlumeMouth(ex, ey, ez) &&
              tipReach >= minGenuinePlumeReach
            ) {
              const thE = evalHubTheta(ex, ey, ez);
              fullPlumeTargets.push({ lockIdx: i, enterK, theta: thE });
            }
          }
        }
      }

      // 1. Weld every detached-start plume lock upstream onto an azimuthally matched cranial scalp sweep lock
      if (plumeOnly.length > 0 && cranialPool.length > 0) {
        const usedCranial = new Uint8Array(cranialPool.length);
        for (let pi = 0; pi < plumeOnly.length; pi++) {
          const pl = plumeOnly[pi];
          let bestCi = -1;
          let bestScore = Infinity;
          for (let ci = 0; ci < cranialPool.length; ci++) {
            const cr = cranialPool[ci];
            const ang = wrapAngleDelta(cr.theta, pl.theta);
            const reusePenalty = usedCranial[ci]
              ? 1.35
              : cr.isCranialOnly
                ? 0.0
                : 0.45;
            const score = ang + reusePenalty;
            if (score < bestScore) {
              bestScore = score;
              bestCi = ci;
            }
          }
          if (bestCi >= 0) {
            const cr = cranialPool[bestCi];
            const welded = spliceWithHermiteBridge(
              rawLocks[cr.lockIdx],
              cr.departK,
              rawLocks[pl.lockIdx],
              pl.enterK,
              hub
            );
            rawLocks[pl.lockIdx] = welded;
            if (!usedCranial[bestCi] && cr.isCranialOnly) {
              consumedMask[cr.lockIdx] = 1;
            }
            usedCranial[bestCi] = 1;

            // Record this newly welded full-length lock as a downstream plume target for any remaining cranial locks
            let newEnterK = 0;
            for (let k = 0; k < welded.nPts; k++) {
              if (isDetachedM[welded.triIndices[k]] === 1) {
                newEnterK = k;
                break;
              }
            }
            fullPlumeTargets.push({
              lockIdx: pl.lockIdx,
              enterK: newEnterK,
              theta: pl.theta,
            });
          }
        }
      }

      // 2. Extend every remaining collected cranial-only sweep lock downstream into its azimuthally matched plume lock
      if (fullPlumeTargets.length > 0) {
        for (let ci = 0; ci < cranialPool.length; ci++) {
          const cr = cranialPool[ci];
          if (!cr.isCranialOnly || consumedMask[cr.lockIdx]) continue;

          let bestTi = -1;
          let bestAng = Infinity;
          for (let ti = 0; ti < fullPlumeTargets.length; ti++) {
            const tgt = fullPlumeTargets[ti];
            if (consumedMask[tgt.lockIdx]) continue;
            const ang = wrapAngleDelta(cr.theta, tgt.theta);
            if (ang < bestAng) {
              bestAng = ang;
              bestTi = ti;
            }
          }
          if (bestTi >= 0) {
            const tgt = fullPlumeTargets[bestTi];
            rawLocks[cr.lockIdx] = spliceWithHermiteBridge(
              rawLocks[cr.lockIdx],
              cr.departK,
              rawLocks[tgt.lockIdx],
              tgt.enterK,
              hub
            );
          }
        }
      }
    }

    // Compact out cranial prefixes that were merged 1-to-1 into plume locks
    let writeLock = 0;
    for (let i = 0; i < rawLocks.length; i++) {
      if (!consumedMask[i]) {
        rawLocks[writeLock++] = rawLocks[i];
      }
    }
    rawLocks.length = writeLock;
  }

  // Resample every traced Macro-Lock to high-resolution stations FIRST so lock IDs 0..K-1 capture fine ear, dome & braid curvature!
  const stationCount = hasDetachedBraidOrTail ? 48 : 40;
  const K = rawLocks.length;
  const locks: ExtractedMacroLock[] = new Array(K);

  for (let lid = 0; lid < K; lid++) {
    const raw = rawLocks[lid];
    const nRaw = raw.nPts;
    let pts = raw.pts;

    // 2 gentle interior smoothing passes (preserving exact root & tip endpoints)
    if (nRaw >= 4) {
      let scratch = new Float32Array(nRaw * 3);
      for (let pass = 0; pass < 2; pass++) {
        scratch.set(pts);
        for (let k = 1; k < nRaw - 1; k++) {
          scratch[k * 3] =
            pts[(k - 1) * 3] * 0.22 +
            pts[k * 3] * 0.56 +
            pts[(k + 1) * 3] * 0.22;
          scratch[k * 3 + 1] =
            pts[(k - 1) * 3 + 1] * 0.22 +
            pts[k * 3 + 1] * 0.56 +
            pts[(k + 1) * 3 + 1] * 0.22;
          scratch[k * 3 + 2] =
            pts[(k - 1) * 3 + 2] * 0.22 +
            pts[k * 3 + 2] * 0.56 +
            pts[(k + 1) * 3 + 2] * 0.22;
        }
        pts = scratch;
        scratch = new Float32Array(nRaw * 3);
      }
    }

    const cumLen = new Float32Array(nRaw);
    let totalLen = 0;
    for (let k = 1; k < nRaw; k++) {
      totalLen += Math.hypot(
        pts[k * 3] - pts[(k - 1) * 3],
        pts[k * 3 + 1] - pts[(k - 1) * 3 + 1],
        pts[k * 3 + 2] - pts[(k - 1) * 3 + 2]
      );
      cumLen[k] = totalLen;
    }
    totalLen = Math.max(0.012, totalLen);

    const spinePositions = new Float32Array(stationCount * 3);
    const spineTangents = new Float32Array(stationCount * 3);
    const widthAxes = new Float32Array(stationCount * 3);
    const normalAxes = new Float32Array(stationCount * 3);
    const spineColors = new Float32Array(stationCount * 3);
    const spineProxyNormals = new Float32Array(stationCount * 3);
    const spineCavities = new Float32Array(stationCount);
    const stationRootPositions = new Float32Array(stationCount * 3);
    const stationScalpWeights = new Float32Array(stationCount);

    let segPtr = 0;
    for (let s = 0; s < stationCount; s++) {
      const targetD = (s / (stationCount - 1)) * cumLen[nRaw - 1];
      while (segPtr < nRaw - 2 && cumLen[segPtr + 1] < targetD) {
        segPtr++;
      }
      const d0 = cumLen[segPtr];
      const d1 = cumLen[segPtr + 1];
      const alpha = d1 > d0 + 1e-7 ? (targetD - d0) / (d1 - d0) : 0;
      const inv = 1 - alpha;

      spinePositions[s * 3] =
        pts[segPtr * 3] * inv + pts[(segPtr + 1) * 3] * alpha;
      spinePositions[s * 3 + 1] =
        pts[segPtr * 3 + 1] * inv + pts[(segPtr + 1) * 3 + 1] * alpha;
      spinePositions[s * 3 + 2] =
        pts[segPtr * 3 + 2] * inv + pts[(segPtr + 1) * 3 + 2] * alpha;

      const m0 = raw.triIndices[segPtr];
      const m1 = raw.triIndices[Math.min(nRaw - 1, segPtr + 1)];
      const a0 = scalpActivePos[m0];
      const a1 = scalpActivePos[m1];
      const tri0 = samples[scalpTriIdx[m0]];
      const tri1 = samples[scalpTriIdx[m1]];

      spineColors[s * 3] =
        sampleCleanColors[a0 * 3] * inv + sampleCleanColors[a1 * 3] * alpha;
      spineColors[s * 3 + 1] =
        sampleCleanColors[a0 * 3 + 1] * inv +
        sampleCleanColors[a1 * 3 + 1] * alpha;
      spineColors[s * 3 + 2] =
        sampleCleanColors[a0 * 3 + 2] * inv +
        sampleCleanColors[a1 * 3 + 2] * alpha;

      const pnx = tri0.pnx * inv + tri1.pnx * alpha;
      const pny = tri0.pny * inv + tri1.pny * alpha;
      const pnz = tri0.pnz * inv + tri1.pnz * alpha;
      const pnl = Math.hypot(pnx, pny, pnz) || 1;
      spineProxyNormals[s * 3] = pnx / pnl;
      spineProxyNormals[s * 3 + 1] = pny / pnl;
      spineProxyNormals[s * 3 + 2] = pnz / pnl;

      spineCavities[s] = tri0.cavity * inv + tri1.cavity * alpha;

      stationRootPositions[s * 3] =
        inferredRootPositions[a0 * 3] * inv +
        inferredRootPositions[a1 * 3] * alpha;
      stationRootPositions[s * 3 + 1] =
        inferredRootPositions[a0 * 3 + 1] * inv +
        inferredRootPositions[a1 * 3 + 1] * alpha;
      stationRootPositions[s * 3 + 2] =
        inferredRootPositions[a0 * 3 + 2] * inv +
        inferredRootPositions[a1 * 3 + 2] * alpha;
    }

    if (hasTiedGatherHubs) {
      const sharpMask = new Uint8Array(stationCount);
      let hasSharp = false;
      for (let s = 1; s < stationCount - 1; s++) {
        const ax = spinePositions[s * 3] - spinePositions[(s - 1) * 3];
        const ay = spinePositions[s * 3 + 1] - spinePositions[(s - 1) * 3 + 1];
        const az = spinePositions[s * 3 + 2] - spinePositions[(s - 1) * 3 + 2];
        const bx = spinePositions[(s + 1) * 3] - spinePositions[s * 3];
        const by = spinePositions[(s + 1) * 3 + 1] - spinePositions[s * 3 + 1];
        const bz = spinePositions[(s + 1) * 3 + 2] - spinePositions[s * 3 + 2];
        const la = Math.hypot(ax, ay, az);
        const lb = Math.hypot(bx, by, bz);
        if (la > 1e-6 && lb > 1e-6) {
          const cos = (ax * bx + ay * by + az * bz) / (la * lb);
          if (cos < 0.88) {
            hasSharp = true;
            for (
              let k = Math.max(1, s - 3);
              k <= Math.min(stationCount - 2, s + 3);
              k++
            ) {
              sharpMask[k] = 1;
            }
          }
        }
      }
      if (hasSharp) {
        const tmpSpine = new Float32Array(spinePositions.length);
        for (let pass = 0; pass < 4; pass++) {
          tmpSpine.set(spinePositions);
          for (let s = 1; s < stationCount - 1; s++) {
            if (!sharpMask[s]) continue;
            spinePositions[s * 3] =
              tmpSpine[(s - 1) * 3] * 0.25 +
              tmpSpine[s * 3] * 0.5 +
              tmpSpine[(s + 1) * 3] * 0.25;
            spinePositions[s * 3 + 1] =
              tmpSpine[(s - 1) * 3 + 1] * 0.25 +
              tmpSpine[s * 3 + 1] * 0.5 +
              tmpSpine[(s + 1) * 3 + 1] * 0.25;
            spinePositions[s * 3 + 2] =
              tmpSpine[(s - 1) * 3 + 2] * 0.25 +
              tmpSpine[s * 3 + 2] * 0.5 +
              tmpSpine[(s + 1) * 3 + 2] * 0.25;
          }
        }
      }
    }

    for (let s = 0; s < stationCount; s++) {
      let tx: number, ty: number, tz: number;
      if (s === 0) {
        tx = spinePositions[3] - spinePositions[0];
        ty = spinePositions[4] - spinePositions[1];
        tz = spinePositions[5] - spinePositions[2];
      } else if (s === stationCount - 1) {
        tx = spinePositions[s * 3] - spinePositions[(s - 1) * 3];
        ty = spinePositions[s * 3 + 1] - spinePositions[(s - 1) * 3 + 1];
        tz = spinePositions[s * 3 + 2] - spinePositions[(s - 1) * 3 + 2];
      } else {
        tx = spinePositions[(s + 1) * 3] - spinePositions[(s - 1) * 3];
        ty = spinePositions[(s + 1) * 3 + 1] - spinePositions[(s - 1) * 3 + 1];
        tz = spinePositions[(s + 1) * 3 + 2] - spinePositions[(s - 1) * 3 + 2];
      }
      const tl = Math.hypot(tx, ty, tz) || 1;
      tx /= tl;
      ty /= tl;
      tz /= tl;

      spineTangents[s * 3] = tx;
      spineTangents[s * 3 + 1] = ty;
      spineTangents[s * 3 + 2] = tz;

      let nx = spineProxyNormals[s * 3];
      let ny = spineProxyNormals[s * 3 + 1];
      let nz = spineProxyNormals[s * 3 + 2];
      const nDotT = nx * tx + ny * ty + nz * tz;
      nx -= nDotT * tx;
      ny -= nDotT * ty;
      nz -= nDotT * tz;
      let nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-4) {
        nx = 0;
        ny = 0;
        nz = 1;
        nl = 1;
      }
      nx /= nl;
      ny /= nl;
      nz /= nl;

      if (s === 0) {
        const outDx = spinePositions[0] - cranCx;
        const outDy = spinePositions[1] - cranCy;
        const outDz = spinePositions[2] - cranCz;
        if (nx * outDx + ny * outDy + nz * outDz < 0) {
          nx = -nx;
          ny = -ny;
          nz = -nz;
        }
      } else if (
        nx * normalAxes[(s - 1) * 3] +
          ny * normalAxes[(s - 1) * 3 + 1] +
          nz * normalAxes[(s - 1) * 3 + 2] <
        0
      ) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
      }

      normalAxes[s * 3] = nx;
      normalAxes[s * 3 + 1] = ny;
      normalAxes[s * 3 + 2] = nz;

      const wx = ty * nz - tz * ny;
      const wy = tz * nx - tx * nz;
      const wz = tx * ny - ty * nx;
      const wl = Math.hypot(wx, wy, wz) || 1;
      widthAxes[s * 3] = wx / wl;
      widthAxes[s * 3 + 1] = wy / wl;
      widthAxes[s * 3 + 2] = wz / wl;
    }

    const inferredRootOrigin: [number, number, number] = [
      stationRootPositions[0],
      stationRootPositions[1],
      stationRootPositions[2],
    ];

    locks[lid] = {
      id: lid,
      arcLength: totalLen,
      surfaceArea: 0,
      stationCount,
      inferredRootOrigin,
      spinePositions,
      spineTangents,
      widthAxes,
      normalAxes,
      halfWidths: new Float32Array(stationCount).fill(0.015),
      halfThicknesses: new Float32Array(stationCount).fill(0.006),
      spineColors,
      spineProxyNormals,
      spineCavities,
      stationRootPositions,
      stationScalpWeights,
    };
  }

  // Index all K * 40 stations in a 3D spatial hash to partition 100% of active scalp triangles cleanly
  const stCellSize = 0.048;
  const totalStations = K * stationCount;
  const stCellHead = new Int32Array(GRID_BUCKETS).fill(-1);
  const stCellNext = new Int32Array(totalStations).fill(-1);
  const stationHintDetached = new Uint8Array(totalStations);

  for (let lid = 0; lid < K; lid++) {
    const pos = locks[lid].spinePositions;
    const raw = rawLocks[lid];
    const nRaw = raw.nPts;
    for (let s = 0; s < stationCount; s++) {
      const gIdx = lid * stationCount + s;
      const rawIdx = Math.min(
        nRaw - 1,
        Math.round((s / (stationCount - 1)) * (nRaw - 1))
      );
      if (isDetachedM[raw.triIndices[rawIdx]] === 1) {
        stationHintDetached[gIdx] = 1;
      }
      const h = hashGrid3D(
        Math.floor(pos[s * 3] / stCellSize),
        Math.floor(pos[s * 3 + 1] / stCellSize),
        Math.floor(pos[s * 3 + 2] / stCellSize)
      );
      stCellNext[gIdx] = stCellHead[h];
      stCellHead[h] = gIdx;
    }
  }

  const widthBuckets: number[][][] = Array.from({ length: K }, () =>
    Array.from({ length: stationCount }, () => [])
  );
  const thickBuckets: number[][][] = Array.from({ length: K }, () =>
    Array.from({ length: stationCount }, () => [])
  );
  const stationAreaAcc = new Float64Array(totalStations);
  const stationDetachedArea = new Float64Array(totalStations);
  const stationRootSum = new Float64Array(totalStations * 3);

  for (let m = 0; m < M; m++) {
    const t = scalpTriIdx[m];
    const tri = samples[t];
    const triDetached = isDetachedM[m];
    const fx = lockFlow[m * 3];
    const fy = lockFlow[m * 3 + 1];
    const fz = lockFlow[m * 3 + 2];

    const gx = Math.floor(tri.px / stCellSize);
    const gy = Math.floor(tri.py / stCellSize);
    const gz = Math.floor(tri.pz / stCellSize);

    let bestLock = -1;
    let bestStation = 0;
    let bestCost = Infinity;

    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          let gIdx = stCellHead[hashGrid3D(gx + dx, gy + dy, gz + dz)];
          while (gIdx !== -1) {
            const lid = (gIdx / stationCount) | 0;
            const st = gIdx - lid * stationCount;
            const lk = locks[lid];

            const sx = lk.spinePositions[st * 3];
            const sy = lk.spinePositions[st * 3 + 1];
            const sz = lk.spinePositions[st * 3 + 2];
            const rx = tri.px - sx;
            const ry = tri.py - sy;
            const rz = tri.pz - sz;
            const d2 = rx * rx + ry * ry + rz * rz;
            if (d2 > 0.095 * 0.095) {
              gIdx = stCellNext[gIdx];
              continue;
            }

            const fDot =
              fx * lk.spineTangents[st * 3] +
              fy * lk.spineTangents[st * 3 + 1] +
              fz * lk.spineTangents[st * 3 + 2];
            const flowPenalty =
              fDot >= 0.45 ? 1.0 : fDot >= 0.0 ? 1.55 : 3.6;
            const detachPenalty =
              triDetached !== stationHintDetached[gIdx]
                ? hasTiedGatherHubs
                  ? 36.0
                  : 6.5
                : 1.0;
            const partPenalty =
              isBilateralTwinTailHubs &&
              (tri.px - twinTailPartX) * (sx - twinTailPartX) < -1e-4
                ? 28.0
                : 1.0;
            const airPenalty =
              detachedCount > 0 &&
              isEmptyExteriorAirBetween &&
              d2 > 0.015 * 0.015 &&
              isEmptyExteriorAirBetween(tri.px, tri.py, tri.pz, sx, sy, sz)
                ? 42.0
                : 1.0;

            const cost =
              d2 * flowPenalty * detachPenalty * partPenalty * airPenalty;
            if (cost < bestCost) {
              bestCost = cost;
              bestLock = lid;
              bestStation = st;
            }
            gIdx = stCellNext[gIdx];
          }
        }
      }
    }

    // Guaranteed fallback scan so 0 triangles are ever left unassigned (still penalizing open-air bridges & cross-part jumps!)
    if (bestLock === -1) {
      for (let lid = 0; lid < K; lid++) {
        const lk = locks[lid];
        for (let st = 0; st < stationCount; st++) {
          const gIdx = lid * stationCount + st;
          const sx = lk.spinePositions[st * 3];
          const sy = lk.spinePositions[st * 3 + 1];
          const sz = lk.spinePositions[st * 3 + 2];
          const rx = tri.px - sx;
          const ry = tri.py - sy;
          const rz = tri.pz - sz;
          const d2 = rx * rx + ry * ry + rz * rz;
          const fDot =
            fx * lk.spineTangents[st * 3] +
            fy * lk.spineTangents[st * 3 + 1] +
            fz * lk.spineTangents[st * 3 + 2];
          const detachPenalty =
            triDetached !== stationHintDetached[gIdx]
              ? hasTiedGatherHubs
                ? 36.0
                : 6.5
              : 1.0;
          const partPenalty =
            isBilateralTwinTailHubs &&
            (tri.px - twinTailPartX) * (sx - twinTailPartX) < -1e-4
              ? 28.0
              : 1.0;
          const airPenalty =
            detachedCount > 0 &&
            isEmptyExteriorAirBetween &&
            d2 > 0.016 * 0.016 &&
            isEmptyExteriorAirBetween(tri.px, tri.py, tri.pz, sx, sy, sz)
              ? 42.0
              : 1.0;
          const cost =
            d2 *
            (fDot >= 0.2 ? 1.0 : 2.4) *
            detachPenalty *
            partPenalty *
            airPenalty;
          if (cost < bestCost) {
            bestCost = cost;
            bestLock = lid;
            bestStation = st;
          }
        }
      }
    }

    triangleLockIds[t] = bestLock;
    const lk = locks[bestLock];
    lk.surfaceArea += tri.area;

    const gChosen = bestLock * stationCount + bestStation;
    stationAreaAcc[gChosen] += tri.area;
    if (triDetached === 1) {
      stationDetachedArea[gChosen] += tri.area;
    }

    const aPos = scalpActivePos[m];
    stationRootSum[gChosen * 3] += inferredRootPositions[aPos * 3] * tri.area;
    stationRootSum[gChosen * 3 + 1] +=
      inferredRootPositions[aPos * 3 + 1] * tri.area;
    stationRootSum[gChosen * 3 + 2] +=
      inferredRootPositions[aPos * 3 + 2] * tri.area;

    const rx = tri.px - lk.spinePositions[bestStation * 3];
    const ry = tri.py - lk.spinePositions[bestStation * 3 + 1];
    const rz = tri.pz - lk.spinePositions[bestStation * 3 + 2];

    const wProj = Math.abs(
      rx * lk.widthAxes[bestStation * 3] +
        ry * lk.widthAxes[bestStation * 3 + 1] +
        rz * lk.widthAxes[bestStation * 3 + 2]
    );
    const nProj = Math.abs(
      rx * lk.normalAxes[bestStation * 3] +
        ry * lk.normalAxes[bestStation * 3 + 1] +
        rz * lk.normalAxes[bestStation * 3 + 2]
    );
    widthBuckets[bestLock][bestStation].push(wProj);
    thickBuckets[bestLock][bestStation].push(nProj);
  }

  // Finalize per-station cross-section envelopes (halfWidths, halfThicknesses), smooth curved dermal root spines & follicle weights
  const rawHW = new Float32Array(stationCount);
  const rawHT = new Float32Array(stationCount);
  const rootSmoothScratch = new Float32Array(stationCount * 3);

  for (let lid = 0; lid < K; lid++) {
    const lk = locks[lid];
    const fallbackHW = THREE.MathUtils.clamp(
      Math.sqrt(Math.max(1e-6, lk.surfaceArea) / Math.max(0.03, lk.arcLength)) *
        0.62,
      0.009,
      0.036
    );
    const maxScalpStation = Math.round(
      (stationCount - 1) * (isShortHaircut ? 0.78 : 0.62)
    );

    for (let s = 0; s < stationCount; s++) {
      const gIdx = lid * stationCount + s;
      const stArea = stationAreaAcc[gIdx];
      if (stArea > 1e-8) {
        lk.stationRootPositions[s * 3] = stationRootSum[gIdx * 3] / stArea;
        lk.stationRootPositions[s * 3 + 1] =
          stationRootSum[gIdx * 3 + 1] / stArea;
        lk.stationRootPositions[s * 3 + 2] =
          stationRootSum[gIdx * 3 + 2] / stArea;
      }

      // Determine whether station `s` sits on the attached cranial scalp growth dome vs detached braid / brush / free-hanging lock
      const sx = lk.spinePositions[s * 3];
      const sy = lk.spinePositions[s * 3 + 1];
      const sz = lk.spinePositions[s * 3 + 2];
      const stIsDetached =
        stationHintDetached[gIdx] === 1 ||
        (stArea > 1e-8 && stationDetachedArea[gIdx] > stArea * 0.45);

      const qCran = Math.hypot(
        (sx - cranCx) / cranRx,
        (sy - cranCy) / cranRy,
        (sz - cranCz) / cranRz
      );
      const inFrontOfFace =
        sz > noseZ - faceUnit * 0.38 &&
        sy < foreheadHairlineY - faceUnit * 0.08;

      const minStationScalpY = hasTiedGatherHubs
        ? chinY - faceUnit * 0.52
        : chinY + faceUnit * 0.12;
      const effMaxScalpSt = hasTiedGatherHubs
        ? Math.max(maxScalpStation, Math.round((stationCount - 1) * 0.85))
        : maxScalpStation;

      if (stIsDetached) {
        lk.stationScalpWeights[s] = 0;
      } else if (s === 0) {
        lk.stationScalpWeights[s] = Math.max(
          1e-5,
          stArea || lk.surfaceArea * 0.15
        );
      } else if (
        !inFrontOfFace &&
        sy >= minStationScalpY &&
        qCran <= (hasTiedGatherHubs ? 1.48 : 1.38) &&
        s <= effMaxScalpSt
      ) {
        lk.stationScalpWeights[s] = Math.max(
          stArea,
          isShortHaircut || hasTiedGatherHubs ? lk.surfaceArea * 0.02 : 0
        );
      } else {
        lk.stationScalpWeights[s] = 0;
      }

      const wb = widthBuckets[lid][s];
      const tb = thickBuckets[lid][s];
      if (wb.length >= 2) {
        wb.sort((a, b) => a - b);
        rawHW[s] = THREE.MathUtils.clamp(
          wb[Math.min(wb.length - 1, Math.floor(wb.length * 0.9))] * 1.14,
          0.0085,
          0.044
        );
      } else {
        rawHW[s] = fallbackHW * (1 - (s / (stationCount - 1)) * 0.38);
      }

      if (tb.length >= 2) {
        tb.sort((a, b) => a - b);
        rawHT[s] = THREE.MathUtils.clamp(
          tb[Math.min(tb.length - 1, Math.floor(tb.length * 0.88))] * 1.08,
          0.0035,
          0.024
        );
      } else {
        rawHT[s] = THREE.MathUtils.clamp(rawHW[s] * 0.4, 0.0035, 0.014);
      }
    }

    // Restore continuous biological lock width & thickness across any masked-accessory gap or pre-sculpted accessory ring dent
    // so the Before-Fitting groom carries un-pinched natural volume from scalp into tail/braid (Stage 4d measures and fits accessories afterward).
    const occludedMask = new Uint8Array(stationCount);
    for (let s = 1; s < stationCount - 1; s++) {
      const sx = lk.spinePositions[s * 3];
      const sy = lk.spinePositions[s * 3 + 1];
      const sz = lk.spinePositions[s * 3 + 2];
      let isOccluded = widthBuckets[lid][s].length < 2;
      if (!isOccluded && cuffAnchors && cuffAnchors.length > 0) {
        for (let ci = 0; ci < cuffAnchors.length; ci++) {
          const cuff = cuffAnchors[ci];
          const cuffH = Math.max(0.008, cuff.maxY - cuff.minY);
          const rcx = sx - cuff.center[0];
          const rcy = sy - cuff.center[1];
          const rcz = sz - cuff.center[2];
          const axProj =
            rcx * cuff.axis[0] + rcy * cuff.axis[1] + rcz * cuff.axis[2];
          if (Math.abs(axProj) > cuffH * 0.92 + 0.014) continue;
          const radX = rcx - axProj * cuff.axis[0];
          const radY = rcy - axProj * cuff.axis[1];
          const radZ = rcz - axProj * cuff.axis[2];
          if (Math.hypot(radX, radY, radZ) <= cuff.outerRadius * 1.65 + 0.012) {
            isOccluded = true;
            lk.stationScalpWeights[s] = 0;
            break;
          }
        }
      }
      if (isOccluded) {
        occludedMask[s] = 1;
      }
    }

    let s = 1;
    while (s < stationCount - 1) {
      if (occludedMask[s]) {
        const sStartOcc = s;
        while (s + 1 < stationCount - 1 && occludedMask[s + 1]) {
          s++;
        }
        const sEndOcc = s;
        const sUp = Math.max(0, sStartOcc - 1);
        const sDn = Math.min(stationCount - 1, sEndOcc + 1);
        const span = Math.max(1, sDn - sUp);
        for (let k = sStartOcc; k <= sEndOcc; k++) {
          const alpha = (k - sUp) / span;
          const interpHW = rawHW[sUp] * (1 - alpha) + rawHW[sDn] * alpha;
          const interpHT = rawHT[sUp] * (1 - alpha) + rawHT[sDn] * alpha;
          rawHW[k] = Math.max(rawHW[k], interpHW);
          rawHT[k] = Math.max(rawHT[k], interpHT);
        }
      }
      s++;
    }

    // 3 gentle smoothing passes on `stationRootPositions` so each 40-station lock's dermal root spine is a silky-smooth curve
    for (let pass = 0; pass < 3; pass++) {
      rootSmoothScratch.set(lk.stationRootPositions);
      for (let s = 1; s < stationCount - 1; s++) {
        rootSmoothScratch[s * 3] =
          lk.stationRootPositions[(s - 1) * 3] * 0.25 +
          lk.stationRootPositions[s * 3] * 0.5 +
          lk.stationRootPositions[(s + 1) * 3] * 0.25;
        rootSmoothScratch[s * 3 + 1] =
          lk.stationRootPositions[(s - 1) * 3 + 1] * 0.25 +
          lk.stationRootPositions[s * 3 + 1] * 0.5 +
          lk.stationRootPositions[(s + 1) * 3 + 1] * 0.25;
        rootSmoothScratch[s * 3 + 2] =
          lk.stationRootPositions[(s - 1) * 3 + 2] * 0.25 +
          lk.stationRootPositions[s * 3 + 2] * 0.5 +
          lk.stationRootPositions[(s + 1) * 3 + 2] * 0.25;
      }
      lk.stationRootPositions.set(rootSmoothScratch);
    }

    lk.inferredRootOrigin = [
      lk.stationRootPositions[0],
      lk.stationRootPositions[1],
      lk.stationRootPositions[2],
    ];

    for (let s = 0; s < stationCount; s++) {
      const sPrev = Math.max(0, s - 1);
      const sNext = Math.min(stationCount - 1, s + 1);
      const tipDecay = hasDetachedBraidOrTail ? 0.34 : 0.62;
      const tipTaper = 1 - Math.pow(s / (stationCount - 1), 3.4) * tipDecay;
      lk.halfWidths[s] =
        (rawHW[sPrev] + rawHW[s] * 2 + rawHW[sNext]) * 0.25 * tipTaper;
      lk.halfThicknesses[s] =
        (rawHT[sPrev] + rawHT[s] * 2 + rawHT[sNext]) * 0.25 * tipTaper;
    }
  }

  return {
    locks,
    triangleLockIds,
  };
}

/**
 * Builds @uni15g-style colored Macro-Lock mesh + bright Root-to-Tip centerline spines
 * for visual inspection of Stage 3b's lock decomposition.
 */
export function buildMacroLockDiagnosticGeometries(
  surface: AnalyzedSurface,
  decomposition: MacroLockDecomposition
): {
  coloredLocksMeshGeometry: THREE.BufferGeometry;
  lockSpinesLineGeometry: THREE.BufferGeometry;
} {
  const { triangleLockIds, locks } = decomposition;
  let countTris = 0;
  for (let t = 0; t < surface.totalTriangles; t++) {
    if (triangleLockIds[t] >= 0) countTris++;
  }

  const posOut = new Float32Array(countTris * 9);
  const normOut = new Float32Array(countTris * 9);
  const colOut = new Float32Array(countTris * 9);

  let ptr = 0;
  for (let t = 0; t < surface.totalTriangles; t++) {
    const lid = triangleLockIds[t];
    if (lid < 0) continue;
    const pal = LOCK_PREVIEW_PALETTE[lid % LOCK_PREVIEW_PALETTE.length];
    const cavShade = 1 - surface.samples[t].cavity * 0.35;

    for (let k = 0; k < 3; k++) {
      const rIdx = surface.triRawIndices[t * 3 + k];
      posOut[ptr] = surface.rawPositions[rIdx * 3];
      posOut[ptr + 1] = surface.rawPositions[rIdx * 3 + 1];
      posOut[ptr + 2] = surface.rawPositions[rIdx * 3 + 2];

      normOut[ptr] = surface.rawNormals[rIdx * 3];
      normOut[ptr + 1] = surface.rawNormals[rIdx * 3 + 1];
      normOut[ptr + 2] = surface.rawNormals[rIdx * 3 + 2];

      colOut[ptr] = pal[0] * cavShade;
      colOut[ptr + 1] = pal[1] * cavShade;
      colOut[ptr + 2] = pal[2] * cavShade;
      ptr += 3;
    }
  }

  const coloredLocksMeshGeometry = new THREE.BufferGeometry();
  coloredLocksMeshGeometry.setAttribute(
    'position',
    new THREE.BufferAttribute(posOut, 3)
  );
  coloredLocksMeshGeometry.setAttribute(
    'normal',
    new THREE.BufferAttribute(normOut, 3)
  );
  coloredLocksMeshGeometry.setAttribute(
    'color',
    new THREE.BufferAttribute(colOut, 3)
  );

  // Build centerline spine segments (bright gold at scalp root -> crisp white-cyan at lock tip)
  const linePos: number[] = [];
  const lineCol: number[] = [];
  for (let i = 0; i < locks.length; i++) {
    const lk = locks[i];
    const M = lk.stationCount;
    for (let s = 0; s < M - 1; s++) {
      const t0 = s / (M - 1);
      const t1 = (s + 1) / (M - 1);
      const n0x = lk.normalAxes[s * 3] * 0.003;
      const n0y = lk.normalAxes[s * 3 + 1] * 0.003;
      const n0z = lk.normalAxes[s * 3 + 2] * 0.003;
      const n1x = lk.normalAxes[(s + 1) * 3] * 0.003;
      const n1y = lk.normalAxes[(s + 1) * 3 + 1] * 0.003;
      const n1z = lk.normalAxes[(s + 1) * 3 + 2] * 0.003;

      linePos.push(
        lk.spinePositions[s * 3] + n0x,
        lk.spinePositions[s * 3 + 1] + n0y,
        lk.spinePositions[s * 3 + 2] + n0z,
        lk.spinePositions[(s + 1) * 3] + n1x,
        lk.spinePositions[(s + 1) * 3 + 1] + n1y,
        lk.spinePositions[(s + 1) * 3 + 2] + n1z
      );
      lineCol.push(
        0.98 * (1 - t0) + 0.35 * t0,
        0.78 * (1 - t0) + 0.96 * t0,
        0.25 * (1 - t0) + 0.92 * t0,
        0.98 * (1 - t1) + 0.35 * t1,
        0.78 * (1 - t1) + 0.96 * t1,
        0.25 * (1 - t1) + 0.92 * t1
      );
    }
  }

  const lockSpinesLineGeometry = new THREE.BufferGeometry();
  lockSpinesLineGeometry.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(linePos, 3)
  );
  lockSpinesLineGeometry.setAttribute(
    'color',
    new THREE.Float32BufferAttribute(lineCol, 3)
  );

  return {
    coloredLocksMeshGeometry,
    lockSpinesLineGeometry,
  };
}
