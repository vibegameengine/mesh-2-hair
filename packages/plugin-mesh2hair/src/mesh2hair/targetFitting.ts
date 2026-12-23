import * as THREE from 'three';
import { sanitizeGroomExportTransform } from './serializers';
import type {
  AnalyzedSurface,
  GroomExportTransform,
  HeadAnatomicalLandmarks,
  ReferenceOverlayAdjustment,
  ReferenceRootAnchorSet,
  ReferenceToSourceAlignment,
  SegmentedHairVolume,
  SerializedReferenceRootAnchorSet,
  TargetImportFrame,
  TopologyCompatibilityResult,
  TracedStrandCloud,
} from './types';

function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

function computeQuantileSorted(sorted: Float64Array, q: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const pos = clamp(q, 0, 1) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

export interface TargetHeadTriangle {
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
  cx: number;
  cy: number;
  cz: number;
  px: number;
  py: number;
  pz: number;
  nx: number;
  ny: number;
  nz: number;
  /** Angle-weighted vertex pseudonormals for exact inside/outside signed distance at vertices */
  vnAx: number;
  vnAy: number;
  vnAz: number;
  vnBx: number;
  vnBy: number;
  vnBz: number;
  vnCx: number;
  vnCy: number;
  vnCz: number;
  /** Dihedral edge pseudonormals for exact inside/outside signed distance along triangle edges */
  enABx: number;
  enABy: number;
  enABz: number;
  enBCx: number;
  enBCy: number;
  enBCz: number;
  enCAx: number;
  enCAy: number;
  enCAz: number;
  ua: number;
  va: number;
  ub: number;
  vb: number;
  uc: number;
  vc: number;
  area: number;
  isScalp: boolean;
}

export interface TargetSurfaceHit {
  qx: number;
  qy: number;
  qz: number;
  nx: number;
  ny: number;
  nz: number;
  /** Angle-weighted pseudonormal at the exact closest feature (face, edge, or vertex) */
  pnx: number;
  pny: number;
  pnz: number;
  u: number;
  v: number;
  /** Exact barycentric weights `(wB, wC)` on `triangles[triIndex]` (`wA = 1 - baryU - baryV`) */
  baryU?: number;
  baryV?: number;
  dist: number;
  /** Exact signed distance in native units (`< 0` inside skin, `> 0` outside skin) */
  signedDist: number;
  triIndex: number;
}

export interface TargetFitResidualReport {
  /** Number of exported visible roots evaluated against the independent full-head BVH */
  evaluatedRootCount: number;
  /** Roots within `[-2 mm, +2 mm]` signed distance of the full target head mesh */
  within2MmCount: number;
  /** Roots `> 2 mm` inside target head skin (`signedDistanceMm < -2.0`) */
  insideOver2MmCount: number;
  /** Roots `> 2 mm` outside target head skin (`signedDistanceMm > +2.0`) */
  outsideOver2MmCount: number;
  /** Exported short coverage roots (`arcLength < 2.0 cm`) evaluated */
  shortRootCount: number;
  /** Exported short coverage roots missing `±2 mm` (`|signedDistanceMm| > 2.0`) */
  shortMissOver2MmCount: number;
  /** Median unsigned root-to-head distance in millimeters (`mm`) */
  medianAbsMm: number;
  /** 95th percentile unsigned root-to-head distance in millimeters (`mm`) */
  p95AbsMm: number;
  /** Maximum unsigned root-to-head distance in millimeters (`mm`) */
  maxAbsMm: number;
}

/**
 * Extracted world-space representation of an un-centered, un-normalized lightweight MetaHuman Target `.GLB`.
 * Preserves 100% of the target asset's native coordinates and UV attributes (`FLOAT2`).
 */
export interface TargetHeadSurface {
  name: string;
  triangleCount: number;
  scalpTriangleCount: number;
  hasMeshUVs: boolean;
  /** Conversion factor from target native units to centimeters (`100` for glTF meters, `1` for centimeter GLBs) */
  unitToCm: number;
  /** Conversion factor from target native units to meters (`1` for glTF meters, `0.01` for centimeter GLBs) */
  unitToMeters: number;
  unitLabel: 'm' | 'cm';
  /** Detected anterior facial direction along native Z (`+1` for standard glTF `+Z` forward, `-1` if `-Z` forward) */
  forwardSignZ: 1 | -1;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  /** Neurocranial dome center in native target coordinates (excluding nose & ear pinna outliers) */
  cranCenter: [number, number, number];
  /** Neurocranial dome semi-axes `[rx, ry, rz]` in native target units */
  cranRadii: [number, number, number];
  /** Detected symmetric ear pinna center `[absDx, y, dzFwd]` relative to `cranCenter` in native units */
  earOffset: [number, number, number];
  /** Smoothed azimuthal polar-angle boundary (`[0..PI]` radians across `AZIMUTH_BINS`) of valid target scalp */
  scalpAzimuthMaxPhi: Float64Array;
  /** Upper scalp crown Y in native target coordinates */
  crownY: number;
  /** Head/neck pivot in native target coordinates for optional shared UE5 Export Transform adjustments */
  neckPivot: [number, number, number];
  triangles: TargetHeadTriangle[];
  scalpTriangleIndices: Uint32Array;
  /** Exact BVH closest-point query on valid target scalp triangles (`isScalp === true`), unbounded if `maxDist <= 0` or `Infinity` */
  queryNearestScalpPoint: (
    x: number,
    y: number,
    z: number,
    maxDist: number,
    out: TargetSurfaceHit,
    preferredDirX?: number,
    preferredDirY?: number,
    preferredDirZ?: number,
    minNormalDot?: number
  ) => boolean;
  /** Exact raycast from `(ox, oy, oz)` along unit `(dx, dy, dz)` against valid target scalp triangles (`isScalp === true`) */
  raycastScalp: (
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    out: TargetSurfaceHit
  ) => boolean;
  /** Exact independent Full-Head BVH query across 100% of target `.GLB` triangles (unbounded if `maxDist <= 0` or `Infinity`) */
  queryNearestHeadPoint: (
    x: number,
    y: number,
    z: number,
    maxDist: number,
    out: TargetSurfaceHit
  ) => boolean;
  /** Canonical un-skipped `LOD0` primary head mesh for topology-verified barycentric root transfer & destination UV interpolation */
  canonicalLod0: CanonicalLod0HeadMesh;
}

export interface TargetHeadSummary {
  name: string;
  triangleCount: number;
  scalpTriangleCount: number;
  hasMeshUVs: boolean;
  unitLabel: 'm' | 'cm';
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  fittedRootCount: number;
  totalScalpRootCount: number;
}

export interface FittedTargetGroom {
  /** Native-space 3D curve positions (`cloud.strandCount * cloud.pointsPerStrand * 3`) matching untouched Target `.GLB` */
  nativePositions: Float32Array;
  /** Fitted per-strand `FLOAT2` `[u, v]` root UVs (`cloud.strandCount * 2`), interpolated from Target `.GLB` scalp triangles */
  rootUVs: Float32Array;
  /** 1 if strand root projected onto valid scalp triangle with interpolated target UV, 0 otherwise */
  fittedMask: Uint8Array;
  /** Conversion factor from source normalized length units to real-world UE5 centimeters (`cm`) */
  lengthScaleToCm: number;
  /** Conversion factor from UE5 centimeters (`cm`) to Target `.GLB` native units */
  cmToNative: number;
  /** Conversion factor from Target `.GLB` native units to UE5 centimeters (`cm`) */
  nativeToCm: number;
  fittedScalpRootCount: number;
  totalScalpRootCount: number;
  /** Independent full-head BVH root-to-skin residual report across active scalp roots */
  residuals: TargetFitResidualReport;
}

const AZIMUTH_BINS = 72; // 5-degree azimuthal resolution around cranial pole

function azimuthToContinuousBin(az: number): number {
  let norm = (az + Math.PI) / (Math.PI * 2);
  norm -= Math.floor(norm);
  return norm * AZIMUTH_BINS;
}

function sampleCircularProfile(profile: Float64Array, az: number): number {
  const n = profile.length;
  let fBin = azimuthToContinuousBin(az) - 0.5;
  if (fBin < 0) fBin += n;
  const i0 = Math.floor(fBin) % n;
  const i1 = (i0 + 1) % n;
  const t = fBin - Math.floor(fBin);
  return profile[i0] * (1 - t) + profile[i1] * t;
}

function smoothAndFillCircularProfile(
  rawBins: number[][],
  quantile: number,
  fallbackPhi: number,
  passes = 3
): Float64Array {
  const n = rawBins.length;
  const values = new Float64Array(n);
  const populated = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const arr = rawBins[i];
    if (arr.length > 0) {
      arr.sort((a, b) => a - b);
      const sorted = Float64Array.from(arr);
      values[i] = computeQuantileSorted(sorted, quantile);
      populated[i] = 1;
    }
  }

  // Interpolate any empty azimuth bins from nearest populated neighbors
  let anyPopulated = false;
  for (let i = 0; i < n; i++) {
    if (populated[i]) {
      anyPopulated = true;
      break;
    }
  }

  if (!anyPopulated) {
    values.fill(fallbackPhi);
    return values;
  }

  for (let i = 0; i < n; i++) {
    if (populated[i]) continue;
    let dPrev = 1;
    while (dPrev < n && !populated[(i - dPrev + n) % n]) dPrev++;
    let dNext = 1;
    while (dNext < n && !populated[(i + dNext) % n]) dNext++;
    const vPrev = values[(i - dPrev + n) % n];
    const vNext = values[(i + dNext) % n];
    const w = dPrev / Math.max(1, dPrev + dNext);
    values[i] = vPrev * (1 - w) + vNext * w;
  }

  let cur = values;
  let tmp = new Float64Array(n);
  for (let pass = 0; pass < passes; pass++) {
    for (let i = 0; i < n; i++) {
      const prev = cur[(i - 1 + n) % n];
      const self = cur[i];
      const next = cur[(i + 1) % n];
      tmp[i] = 0.25 * prev + 0.5 * self + 0.25 * next;
    }
    const swap = cur;
    cur = tmp;
    tmp = swap;
  }
  return cur;
}

/**
 * Closest point on 3D triangle `ABC` to query point `P`, returning barycentric weights `(wA, wB, wC)`
 * and feature region code (`0` interior, `1..3` vertex A/B/C, `4..6` edge AB/BC/CA) for exact
 * angle-weighted pseudonormal evaluation (Bærentzen & Aanæs, IEEE TVCG 2005; Ericson §5.1.5).
 */
function closestPointOnTriangleBarycentric(
  px: number,
  py: number,
  pz: number,
  t: TargetHeadTriangle,
  outBary: Float64Array
): number {
  const abx = t.bx - t.ax;
  const aby = t.by - t.ay;
  const abz = t.bz - t.az;
  const acx = t.cx - t.ax;
  const acy = t.cy - t.ay;
  const acz = t.cz - t.az;
  const apx = px - t.ax;
  const apy = py - t.ay;
  const apz = pz - t.az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    outBary[0] = 1;
    outBary[1] = 0;
    outBary[2] = 0;
    return 1; // Vertex A
  }

  const bpx = px - t.bx;
  const bpy = py - t.by;
  const bpz = pz - t.bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    outBary[0] = 0;
    outBary[1] = 1;
    outBary[2] = 0;
    return 2; // Vertex B
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3 || 1e-12);
    outBary[0] = 1 - v;
    outBary[1] = v;
    outBary[2] = 0;
    return 4; // Edge AB
  }

  const cpx = px - t.cx;
  const cpy = py - t.cy;
  const cpz = pz - t.cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    outBary[0] = 0;
    outBary[1] = 0;
    outBary[2] = 1;
    return 3; // Vertex C
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6 || 1e-12);
    outBary[0] = 1 - w;
    outBary[1] = 0;
    outBary[2] = w;
    return 6; // Edge CA
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6) || 1e-12);
    outBary[0] = 0;
    outBary[1] = 1 - w;
    outBary[2] = w;
    return 5; // Edge BC
  }

  const denom = 1 / (va + vb + vc || 1e-12);
  const v = vb * denom;
  const w = vc * denom;
  outBary[0] = 1 - v - w;
  outBary[1] = v;
  outBary[2] = w;
  return 0; // Interior face
}

function evaluateFeaturePseudonormal(
  t: TargetHeadTriangle,
  feature: number,
  outN: Float64Array
): void {
  if (feature === 1) {
    outN[0] = t.vnAx;
    outN[1] = t.vnAy;
    outN[2] = t.vnAz;
  } else if (feature === 2) {
    outN[0] = t.vnBx;
    outN[1] = t.vnBy;
    outN[2] = t.vnBz;
  } else if (feature === 3) {
    outN[0] = t.vnCx;
    outN[1] = t.vnCy;
    outN[2] = t.vnCz;
  } else if (feature === 4) {
    outN[0] = t.enABx;
    outN[1] = t.enABy;
    outN[2] = t.enABz;
  } else if (feature === 5) {
    outN[0] = t.enBCx;
    outN[1] = t.enBCy;
    outN[2] = t.enBCz;
  } else if (feature === 6) {
    outN[0] = t.enCAx;
    outN[1] = t.enCAy;
    outN[2] = t.enCAz;
  } else {
    outN[0] = t.nx;
    outN[1] = t.ny;
    outN[2] = t.nz;
  }
}

/**
 * Computes welded angle-weighted vertex normals and dihedral edge normals across the target head mesh
 * so signed root-to-skin residuals (`inside` vs `outside`) are mathematically exact at mesh creases, edges, and vertices.
 */
function populateAngleWeightedPseudonormals(
  triangles: TargetHeadTriangle[],
  weldEps: number,
  cranCx: number,
  cranCy: number,
  cranCz: number
): void {
  const invEps = 1 / Math.max(1e-7, weldEps);
  const vertKeyToId = new Map<string, number>();
  const triVertIds = new Int32Array(triangles.length * 3);
  let vertCount = 0;

  const getVertId = (x: number, y: number, z: number): number => {
    const kx = Math.round(x * invEps);
    const ky = Math.round(y * invEps);
    const kz = Math.round(z * invEps);
    const key = `${kx},${ky},${kz}`;
    let id = vertKeyToId.get(key);
    if (id === undefined) {
      id = vertCount++;
      vertKeyToId.set(key, id);
    }
    return id;
  };

  // Ensure outward triangle normal orientation (check global cranial outward dot on upper dome)
  let outwardVote = 0;
  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    if (t.py > cranCy) {
      outwardVote +=
        ((t.px - cranCx) * t.nx +
          (t.py - cranCy) * t.ny +
          (t.pz - cranCz) * t.nz) *
        t.area;
    }
  }
  if (outwardVote < 0) {
    for (let i = 0; i < triangles.length; i++) {
      const t = triangles[i];
      t.nx = -t.nx;
      t.ny = -t.ny;
      t.nz = -t.nz;
    }
  }

  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    triVertIds[i * 3] = getVertId(t.ax, t.ay, t.az);
    triVertIds[i * 3 + 1] = getVertId(t.bx, t.by, t.bz);
    triVertIds[i * 3 + 2] = getVertId(t.cx, t.cy, t.cz);
  }

  const vNormals = new Float64Array(vertCount * 3);
  const edgeNormals = new Map<string, [number, number, number]>();

  const addEdgeNormal = (u: number, v: number, nx: number, ny: number, nz: number) => {
    const lo = u < v ? u : v;
    const hi = u < v ? v : u;
    const key = `${lo}:${hi}`;
    const cur = edgeNormals.get(key);
    if (cur) {
      cur[0] += nx;
      cur[1] += ny;
      cur[2] += nz;
    } else {
      edgeNormals.set(key, [nx, ny, nz]);
    }
  };

  const cornerAngle = (
    ux: number,
    uy: number,
    uz: number,
    vx: number,
    vy: number,
    vz: number
  ): number => {
    const lu = Math.hypot(ux, uy, uz) || 1e-12;
    const lv = Math.hypot(vx, vy, vz) || 1e-12;
    return Math.acos(clamp((ux * vx + uy * vy + uz * vz) / (lu * lv), -1, 1));
  };

  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    if (t.area <= 1e-14) continue;
    const idA = triVertIds[i * 3];
    const idB = triVertIds[i * 3 + 1];
    const idC = triVertIds[i * 3 + 2];

    const angA = cornerAngle(
      t.bx - t.ax,
      t.by - t.ay,
      t.bz - t.az,
      t.cx - t.ax,
      t.cy - t.ay,
      t.cz - t.az
    );
    const angB = cornerAngle(
      t.ax - t.bx,
      t.ay - t.by,
      t.az - t.bz,
      t.cx - t.bx,
      t.cy - t.by,
      t.cz - t.bz
    );
    const angC = Math.max(0, Math.PI - angA - angB);

    vNormals[idA * 3] += t.nx * angA;
    vNormals[idA * 3 + 1] += t.ny * angA;
    vNormals[idA * 3 + 2] += t.nz * angA;

    vNormals[idB * 3] += t.nx * angB;
    vNormals[idB * 3 + 1] += t.ny * angB;
    vNormals[idB * 3 + 2] += t.nz * angB;

    vNormals[idC * 3] += t.nx * angC;
    vNormals[idC * 3 + 1] += t.ny * angC;
    vNormals[idC * 3 + 2] += t.nz * angC;

    addEdgeNormal(idA, idB, t.nx, t.ny, t.nz);
    addEdgeNormal(idB, idC, t.nx, t.ny, t.nz);
    addEdgeNormal(idC, idA, t.nx, t.ny, t.nz);
  }

  for (let v = 0; v < vertCount; v++) {
    const l = Math.hypot(
      vNormals[v * 3],
      vNormals[v * 3 + 1],
      vNormals[v * 3 + 2]
    );
    if (l > 1e-12) {
      vNormals[v * 3] /= l;
      vNormals[v * 3 + 1] /= l;
      vNormals[v * 3 + 2] /= l;
    }
  }

  for (const vec of edgeNormals.values()) {
    const l = Math.hypot(vec[0], vec[1], vec[2]);
    if (l > 1e-12) {
      vec[0] /= l;
      vec[1] /= l;
      vec[2] /= l;
    }
  }

  const readEdge = (
    u: number,
    v: number,
    fx: number,
    fy: number,
    fz: number
  ): [number, number, number] => {
    const lo = u < v ? u : v;
    const hi = u < v ? v : u;
    const e = edgeNormals.get(`${lo}:${hi}`);
    if (!e || (e[0] === 0 && e[1] === 0 && e[2] === 0)) return [fx, fy, fz];
    return e;
  };

  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    const idA = triVertIds[i * 3];
    const idB = triVertIds[i * 3 + 1];
    const idC = triVertIds[i * 3 + 2];

    t.vnAx = vNormals[idA * 3] || t.nx;
    t.vnAy = vNormals[idA * 3 + 1] || t.ny;
    t.vnAz = vNormals[idA * 3 + 2] || t.nz;

    t.vnBx = vNormals[idB * 3] || t.nx;
    t.vnBy = vNormals[idB * 3 + 1] || t.ny;
    t.vnBz = vNormals[idB * 3 + 2] || t.nz;

    t.vnCx = vNormals[idC * 3] || t.nx;
    t.vnCy = vNormals[idC * 3 + 1] || t.ny;
    t.vnCz = vNormals[idC * 3 + 2] || t.nz;

    [t.enABx, t.enABy, t.enABz] = readEdge(idA, idB, t.nx, t.ny, t.nz);
    [t.enBCx, t.enBCy, t.enBCz] = readEdge(idB, idC, t.nx, t.ny, t.nz);
    [t.enCAx, t.enCAy, t.enCAz] = readEdge(idC, idA, t.nx, t.ny, t.nz);
  }
}

/**
 * Fast, allocation-free Flat AABB Bounding Volume Hierarchy (`TargetTriangleBVH`)
 * supporting exact unbounded closest-point + signed-distance queries and outward raycasts.
 */
class TargetTriangleBVH {
  private readonly triangles: TargetHeadTriangle[];
  private readonly orderedIndices: Uint32Array;
  private readonly bounds: Float32Array;
  private readonly leftOrStart: Int32Array;
  private readonly rightOrCount: Int32Array;
  private readonly isLeaf: Uint8Array;
  private nodeCount = 0;
  private readonly scratchStack = new Int32Array(128);
  private readonly scratchBary = new Float64Array(3);
  private readonly scratchPseudo = new Float64Array(3);

  constructor(triangles: TargetHeadTriangle[], sourceIndices: Uint32Array) {
    this.triangles = triangles;
    this.orderedIndices = new Uint32Array(sourceIndices);
    const maxNodes = Math.max(1, sourceIndices.length * 2);
    this.bounds = new Float32Array(maxNodes * 6);
    this.leftOrStart = new Int32Array(maxNodes);
    this.rightOrCount = new Int32Array(maxNodes);
    this.isLeaf = new Uint8Array(maxNodes);

    if (sourceIndices.length > 0) {
      this.buildRecursive(0, sourceIndices.length);
    }
  }

  private buildRecursive(start: number, end: number): number {
    const nodeIdx = this.nodeCount++;
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;

    let cMinX = Infinity;
    let cMinY = Infinity;
    let cMinZ = Infinity;
    let cMaxX = -Infinity;
    let cMaxY = -Infinity;
    let cMaxZ = -Infinity;

    for (let i = start; i < end; i++) {
      const t = this.triangles[this.orderedIndices[i]];
      const tMinX = Math.min(t.ax, t.bx, t.cx);
      const tMinY = Math.min(t.ay, t.by, t.cy);
      const tMinZ = Math.min(t.az, t.bz, t.cz);
      const tMaxX = Math.max(t.ax, t.bx, t.cx);
      const tMaxY = Math.max(t.ay, t.by, t.cy);
      const tMaxZ = Math.max(t.az, t.bz, t.cz);

      if (tMinX < minX) minX = tMinX;
      if (tMinY < minY) minY = tMinY;
      if (tMinZ < minZ) minZ = tMinZ;
      if (tMaxX > maxX) maxX = tMaxX;
      if (tMaxY > maxY) maxY = tMaxY;
      if (tMaxZ > maxZ) maxZ = tMaxZ;

      if (t.px < cMinX) cMinX = t.px;
      if (t.py < cMinY) cMinY = t.py;
      if (t.pz < cMinZ) cMinZ = t.pz;
      if (t.px > cMaxX) cMaxX = t.px;
      if (t.py > cMaxY) cMaxY = t.py;
      if (t.pz > cMaxZ) cMaxZ = t.pz;
    }

    const b6 = nodeIdx * 6;
    this.bounds[b6] = minX;
    this.bounds[b6 + 1] = minY;
    this.bounds[b6 + 2] = minZ;
    this.bounds[b6 + 3] = maxX;
    this.bounds[b6 + 4] = maxY;
    this.bounds[b6 + 5] = maxZ;

    const count = end - start;
    if (count <= 6) {
      this.isLeaf[nodeIdx] = 1;
      this.leftOrStart[nodeIdx] = start;
      this.rightOrCount[nodeIdx] = count;
      return nodeIdx;
    }

    const sx = cMaxX - cMinX;
    const sy = cMaxY - cMinY;
    const sz = cMaxZ - cMinZ;
    const axis = sx >= sy && sx >= sz ? 0 : sy >= sz ? 1 : 2;
    const splitVal =
      axis === 0
        ? 0.5 * (cMinX + cMaxX)
        : axis === 1
          ? 0.5 * (cMinY + cMaxY)
          : 0.5 * (cMinZ + cMaxZ);

    let mid = start;
    for (let i = start; i < end; i++) {
      const ti = this.orderedIndices[i];
      const t = this.triangles[ti];
      const c = axis === 0 ? t.px : axis === 1 ? t.py : t.pz;
      if (c < splitVal) {
        this.orderedIndices[i] = this.orderedIndices[mid];
        this.orderedIndices[mid] = ti;
        mid++;
      }
    }

    if (mid === start || mid === end) {
      mid = (start + end) >>> 1;
    }

    this.isLeaf[nodeIdx] = 0;
    const leftChild = this.buildRecursive(start, mid);
    const rightChild = this.buildRecursive(mid, end);
    this.leftOrStart[nodeIdx] = leftChild;
    this.rightOrCount[nodeIdx] = rightChild;
    return nodeIdx;
  }

  private boxDistSq(
    nodeIdx: number,
    x: number,
    y: number,
    z: number
  ): number {
    const b6 = nodeIdx * 6;
    const dx =
      x < this.bounds[b6]
        ? this.bounds[b6] - x
        : x > this.bounds[b6 + 3]
          ? x - this.bounds[b6 + 3]
          : 0;
    const dy =
      y < this.bounds[b6 + 1]
        ? this.bounds[b6 + 1] - y
        : y > this.bounds[b6 + 4]
          ? y - this.bounds[b6 + 4]
          : 0;
    const dz =
      z < this.bounds[b6 + 2]
        ? this.bounds[b6 + 2] - z
        : z > this.bounds[b6 + 5]
          ? z - this.bounds[b6 + 5]
          : 0;
    return dx * dx + dy * dy + dz * dz;
  }

  public queryClosest(
    x: number,
    y: number,
    z: number,
    maxDist: number,
    out: TargetSurfaceHit,
    prefDirX = 0,
    prefDirY = 0,
    prefDirZ = 0,
    minNormalDot = -2
  ): boolean {
    if (this.nodeCount === 0) return false;
    const useNormalFilter =
      minNormalDot > -1.0 &&
      prefDirX * prefDirX + prefDirY * prefDirY + prefDirZ * prefDirZ > 1e-8;

    let bestD2 =
      maxDist > 0 && Number.isFinite(maxDist) ? maxDist * maxDist : Infinity;
    let bestTri = -1;
    let bestFeature = 0;
    let bestQx = 0;
    let bestQy = 0;
    let bestQz = 0;
    let bestU = 0.5;
    let bestV = 0.5;
    let bestBaryU = 0;
    let bestBaryV = 0;

    const stack = this.scratchStack;
    const bary = this.scratchBary;
    let sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
      const node = stack[--sp];
      if (this.boxDistSq(node, x, y, z) > bestD2) continue;

      if (this.isLeaf[node]) {
        const start = this.leftOrStart[node];
        const end = start + this.rightOrCount[node];
        for (let i = start; i < end; i++) {
          const ti = this.orderedIndices[i];
          const t = this.triangles[ti];
          if (
            useNormalFilter &&
            t.nx * prefDirX + t.ny * prefDirY + t.nz * prefDirZ < minNormalDot
          ) {
            continue;
          }

          const feat = closestPointOnTriangleBarycentric(x, y, z, t, bary);
          const qx = bary[0] * t.ax + bary[1] * t.bx + bary[2] * t.cx;
          const qy = bary[0] * t.ay + bary[1] * t.by + bary[2] * t.cy;
          const qz = bary[0] * t.az + bary[1] * t.bz + bary[2] * t.cz;

          const ddx = x - qx;
          const ddy = y - qy;
          const ddz = z - qz;
          const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestTri = ti;
            bestFeature = feat;
            bestQx = qx;
            bestQy = qy;
            bestQz = qz;
            bestBaryU = bary[1];
            bestBaryV = bary[2];
            bestU = bary[0] * t.ua + bary[1] * t.ub + bary[2] * t.uc;
            bestV = bary[0] * t.va + bary[1] * t.vb + bary[2] * t.vc;
          }
        }
      } else {
        const left = this.leftOrStart[node];
        const right = this.rightOrCount[node];
        const dl = this.boxDistSq(left, x, y, z);
        const dr = this.boxDistSq(right, x, y, z);
        if (dl < dr) {
          if (dr <= bestD2) stack[sp++] = right;
          if (dl <= bestD2) stack[sp++] = left;
        } else {
          if (dl <= bestD2) stack[sp++] = left;
          if (dr <= bestD2) stack[sp++] = right;
        }
      }
    }

    if (bestTri < 0) return false;
    const hitTri = this.triangles[bestTri];
    evaluateFeaturePseudonormal(hitTri, bestFeature, this.scratchPseudo);
    const pnx = this.scratchPseudo[0];
    const pny = this.scratchPseudo[1];
    const pnz = this.scratchPseudo[2];
    const dist = Math.sqrt(bestD2);
    const dotPseudo =
      (x - bestQx) * pnx + (y - bestQy) * pny + (z - bestQz) * pnz;

    out.qx = bestQx;
    out.qy = bestQy;
    out.qz = bestQz;
    out.nx = hitTri.nx;
    out.ny = hitTri.ny;
    out.nz = hitTri.nz;
    out.pnx = pnx;
    out.pny = pny;
    out.pnz = pnz;
    out.u = bestU;
    out.v = bestV;
    out.baryU = bestBaryU;
    out.baryV = bestBaryV;
    out.dist = dist;
    out.signedDist = dotPseudo < 0 ? -dist : dist;
    out.triIndex = bestTri;
    return true;
  }

  private rayIntersectsBox(
    nodeIdx: number,
    ox: number,
    oy: number,
    oz: number,
    invDx: number,
    invDy: number,
    invDz: number,
    maxT: number
  ): number {
    const b6 = nodeIdx * 6;
    const tx1 = (this.bounds[b6] - ox) * invDx;
    const tx2 = (this.bounds[b6 + 3] - ox) * invDx;
    let tmin = Math.min(tx1, tx2);
    let tmax = Math.max(tx1, tx2);

    const ty1 = (this.bounds[b6 + 1] - oy) * invDy;
    const ty2 = (this.bounds[b6 + 4] - oy) * invDy;
    tmin = Math.max(tmin, Math.min(ty1, ty2));
    tmax = Math.min(tmax, Math.max(ty1, ty2));

    const tz1 = (this.bounds[b6 + 2] - oz) * invDz;
    const tz2 = (this.bounds[b6 + 5] - oz) * invDz;
    tmin = Math.max(tmin, Math.min(tz1, tz2));
    tmax = Math.min(tmax, Math.max(tz1, tz2));

    if (tmax < Math.max(0, tmin) || tmin > maxT) return Infinity;
    return Math.max(0, tmin);
  }

  /**
   * Outward raycast from `(ox, oy, oz)` along unit `(dx, dy, dz)` returning the outermost valid front-facing intersection.
   */
  public raycastOutward(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    out: TargetSurfaceHit
  ): boolean {
    if (this.nodeCount === 0) return false;
    const invDx = Math.abs(dx) > 1e-12 ? 1 / dx : dx >= 0 ? 1e12 : -1e12;
    const invDy = Math.abs(dy) > 1e-12 ? 1 / dy : dy >= 0 ? 1e12 : -1e12;
    const invDz = Math.abs(dz) > 1e-12 ? 1 / dz : dz >= 0 ? 1e12 : -1e12;

    let bestT = -1;
    let bestTri = -1;
    let bestU = 0.5;
    let bestV = 0.5;

    const stack = this.scratchStack;
    let sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
      const node = stack[--sp];
      if (
        this.rayIntersectsBox(node, ox, oy, oz, invDx, invDy, invDz, 1e9) ===
        Infinity
      ) {
        continue;
      }

      if (this.isLeaf[node]) {
        const start = this.leftOrStart[node];
        const end = start + this.rightOrCount[node];
        for (let i = start; i < end; i++) {
          const ti = this.orderedIndices[i];
          const tr = this.triangles[ti];
          // Must hit front-facing outward skin surface
          if (tr.nx * dx + tr.ny * dy + tr.nz * dz <= 0.04) continue;

          // Möller–Trumbore ray-triangle intersection
          const e1x = tr.bx - tr.ax;
          const e1y = tr.by - tr.ay;
          const e1z = tr.bz - tr.az;
          const e2x = tr.cx - tr.ax;
          const e2y = tr.cy - tr.ay;
          const e2z = tr.cz - tr.az;

          const hx = dy * e2z - dz * e2y;
          const hy = dz * e2x - dx * e2z;
          const hz = dx * e2y - dy * e2x;
          const det = e1x * hx + e1y * hy + e1z * hz;
          if (Math.abs(det) < 1e-12) continue;

          const invDet = 1 / det;
          const sx = ox - tr.ax;
          const sy = oy - tr.ay;
          const sz = oz - tr.az;
          const bu = invDet * (sx * hx + sy * hy + sz * hz);
          if (bu < -1e-5 || bu > 1 + 1e-5) continue;

          const qx = sy * e1z - sz * e1y;
          const qy = sz * e1x - sx * e1z;
          const qz = sx * e1y - sy * e1x;
          const bv = invDet * (dx * qx + dy * qy + dz * qz);
          if (bv < -1e-5 || bu + bv > 1 + 1e-5) continue;

          const tRay = invDet * (e2x * qx + e2y * qy + e2z * qz);
          if (tRay > 0 && tRay > bestT) {
            bestT = tRay;
            bestTri = ti;
            const wB = clamp(bu, 0, 1);
            const wC = clamp(bv, 0, Math.max(0, 1 - wB));
            const wA = Math.max(0, 1 - wB - wC);
            bestU = wA * tr.ua + wB * tr.ub + wC * tr.uc;
            bestV = wA * tr.va + wB * tr.vb + wC * tr.vc;
          }
        }
      } else {
        stack[sp++] = this.leftOrStart[node];
        stack[sp++] = this.rightOrCount[node];
      }
    }

    if (bestTri < 0) return false;
    const hitTri = this.triangles[bestTri];
    out.qx = ox + dx * bestT;
    out.qy = oy + dy * bestT;
    out.qz = oz + dz * bestT;
    out.nx = hitTri.nx;
    out.ny = hitTri.ny;
    out.nz = hitTri.nz;
    out.pnx = hitTri.nx;
    out.pny = hitTri.ny;
    out.pnz = hitTri.nz;
    out.u = bestU;
    out.v = bestV;
    out.dist = 0;
    out.signedDist = 0;
    out.triIndex = bestTri;
    return true;
  }
}

/**
 * Extracts triangles, world-space coordinates, `FLOAT2` UVs, true neurocranial dome bounds (isolated from nose & ear pinnae),
 * an anatomically faithful **Target Scalp Mask** (strictly excluding central/mid forehead, face, ear pinnae, and neck while
 * preserving full lateral temple coverage), and exact `scalpBVH` + `fullHeadBVH` structures WITHOUT re-centering the mesh.
 */
export function extractTargetHeadSurface(
  rawRoot: THREE.Object3D,
  name = 'target-head.glb'
): TargetHeadSurface {
  rawRoot.updateMatrixWorld(true);

  const triangles: TargetHeadTriangle[] = [];
  let hasMeshUVs = false;

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const faceN = new THREE.Vector3();

  rawRoot.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh) || !obj.geometry) return;
    const geo = obj.geometry as THREE.BufferGeometry;
    const pos = geo.getAttribute('position') as
      | THREE.BufferAttribute
      | THREE.InterleavedBufferAttribute
      | undefined;
    if (!pos || pos.count < 3) return;

    const uvAttr = geo.getAttribute('uv') as
      | THREE.BufferAttribute
      | THREE.InterleavedBufferAttribute
      | undefined;
    if (uvAttr && uvAttr.itemSize >= 2) {
      hasMeshUVs = true;
    }

    const index = geo.getIndex();
    const triCount = index
      ? Math.floor(index.count / 3)
      : Math.floor(pos.count / 3);
    const matWorld = obj.matrixWorld;

    for (let t = 0; t < triCount; t++) {
      const i0 = index ? index.getX(t * 3) : t * 3;
      const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;

      vA.fromBufferAttribute(pos, i0).applyMatrix4(matWorld);
      vB.fromBufferAttribute(pos, i1).applyMatrix4(matWorld);
      vC.fromBufferAttribute(pos, i2).applyMatrix4(matWorld);

      e1.subVectors(vB, vA);
      e2.subVectors(vC, vA);
      faceN.crossVectors(e1, e2);
      const twiceArea = faceN.length();
      if (twiceArea <= 1e-12) continue;
      faceN.multiplyScalar(1 / twiceArea);

      if (vA.x < minX) minX = vA.x;
      if (vB.x < minX) minX = vB.x;
      if (vC.x < minX) minX = vC.x;
      if (vA.x > maxX) maxX = vA.x;
      if (vB.x > maxX) maxX = vB.x;
      if (vC.x > maxX) maxX = vC.x;

      if (vA.y < minY) minY = vA.y;
      if (vB.y < minY) minY = vB.y;
      if (vC.y < minY) minY = vC.y;
      if (vA.y > maxY) maxY = vA.y;
      if (vB.y > maxY) maxY = vB.y;
      if (vC.y > maxY) maxY = vC.y;

      if (vA.z < minZ) minZ = vA.z;
      if (vB.z < minZ) minZ = vB.z;
      if (vC.z < minZ) minZ = vC.z;
      if (vA.z > maxZ) maxZ = vA.z;
      if (vB.z > maxZ) maxZ = vB.z;
      if (vC.z > maxZ) maxZ = vC.z;

      const ua = uvAttr ? uvAttr.getX(i0) : 0.5;
      const va = uvAttr ? uvAttr.getY(i0) : 0.5;
      const ub = uvAttr ? uvAttr.getX(i1) : 0.5;
      const vb = uvAttr ? uvAttr.getY(i1) : 0.5;
      const uc = uvAttr ? uvAttr.getX(i2) : 0.5;
      const vc = uvAttr ? uvAttr.getY(i2) : 0.5;

      triangles.push({
        ax: vA.x,
        ay: vA.y,
        az: vA.z,
        bx: vB.x,
        by: vB.y,
        bz: vB.z,
        cx: vC.x,
        cy: vC.y,
        cz: vC.z,
        px: (vA.x + vB.x + vC.x) / 3,
        py: (vA.y + vB.y + vC.y) / 3,
        pz: (vA.z + vB.z + vC.z) / 3,
        nx: faceN.x,
        ny: faceN.y,
        nz: faceN.z,
        vnAx: faceN.x,
        vnAy: faceN.y,
        vnAz: faceN.z,
        vnBx: faceN.x,
        vnBy: faceN.y,
        vnBz: faceN.z,
        vnCx: faceN.x,
        vnCy: faceN.y,
        vnCz: faceN.z,
        enABx: faceN.x,
        enABy: faceN.y,
        enABz: faceN.z,
        enBCx: faceN.x,
        enBCy: faceN.y,
        enBCz: faceN.z,
        enCAx: faceN.x,
        enCAy: faceN.y,
        enCAz: faceN.z,
        ua: Number.isFinite(ua) ? ua : 0.5,
        va: Number.isFinite(va) ? va : 0.5,
        ub: Number.isFinite(ub) ? ub : 0.5,
        vb: Number.isFinite(vb) ? vb : 0.5,
        uc: Number.isFinite(uc) ? uc : 0.5,
        vc: Number.isFinite(vc) ? vc : 0.5,
        area: twiceArea * 0.5,
        isScalp: false,
      });
    }
  });

  if (triangles.length === 0) {
    throw new Error(
      'Target GLB contains no valid mesh triangles for MetaHuman scalp fitting.'
    );
  }

  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const spanZ = maxZ - minZ;

  // 1. Coarse upper head isolation & unit detection (m vs cm)
  const isFullBodyAspect = spanY > Math.max(spanX, spanZ) * 2.05;
  const roughCrownFloorY = isFullBodyAspect
    ? maxY - spanY * 0.13
    : maxY - Math.min(spanY * 0.58, Math.max(spanX, spanZ) * 0.85);

  let domeMinX = Infinity;
  let domeMaxX = -Infinity;
  let domeMinZ = Infinity;
  let domeMaxZ = -Infinity;
  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    if (t.py < roughCrownFloorY) continue;
    if (t.px < domeMinX) domeMinX = t.px;
    if (t.px > domeMaxX) domeMaxX = t.px;
    if (t.pz < domeMinZ) domeMinZ = t.pz;
    if (t.pz > domeMaxZ) domeMaxZ = t.pz;
  }
  if (!Number.isFinite(domeMinX)) {
    domeMinX = minX;
    domeMaxX = maxX;
    domeMinZ = minZ;
    domeMaxZ = maxZ;
  }

  const headHorizSpan = Math.max(domeMaxX - domeMinX, domeMaxZ - domeMinZ, 1e-4);
  const isCentimeters = headHorizSpan > 2.5;
  const unitToCm = isCentimeters ? 1.0 : 100.0;
  const unitToMeters = isCentimeters ? 0.01 : 1.0;
  const unitLabel: 'm' | 'cm' = isCentimeters ? 'cm' : 'm';

  // 2. Isolate true neurocranium in the upper parietal/frontal vault [maxY - 9.0 cm, maxY - 1.5 cm]
  //    (strictly above the protruding nose bridge and protruding ear pinnae!)
  const vaultFloorY = maxY - Math.min(spanY * 0.42, 9.0 / unitToCm);
  const vaultCeilY = maxY - Math.min(spanY * 0.06, 1.2 / unitToCm);
  const vaultXs: number[] = [];
  const vaultZs: number[] = [];
  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    if (t.py < vaultFloorY || t.py > vaultCeilY) continue;
    vaultXs.push(t.ax, t.bx, t.cx);
    vaultZs.push(t.az, t.bz, t.cz);
  }

  let cranCx: number;
  let cranCz: number;
  let cranRx: number;
  let cranRz: number;

  if (vaultXs.length >= 24) {
    vaultXs.sort((a, b) => a - b);
    vaultZs.sort((a, b) => a - b);
    const sx = Float64Array.from(vaultXs);
    const sz = Float64Array.from(vaultZs);
    const vMinX = computeQuantileSorted(sx, 0.005);
    const vMaxX = computeQuantileSorted(sx, 0.995);
    const vMinZ = computeQuantileSorted(sz, 0.005);
    const vMaxZ = computeQuantileSorted(sz, 0.995);
    // At 9 cm below vertex on a ~9.6 cm vertical semi-axis, sin(theta) ~ 0.99 -> true biparietal & fronto-occipital span
    cranCx = 0.5 * (vMinX + vMaxX);
    cranCz = 0.5 * (vMinZ + vMaxZ);
    cranRx = Math.max(4.5 / unitToCm, 0.5 * (vMaxX - vMinX) * 1.02);
    cranRz = Math.max(5.0 / unitToCm, 0.5 * (vMaxZ - vMinZ) * 1.02);
  } else {
    cranCx = 0.5 * (domeMinX + domeMaxX);
    cranCz = 0.5 * (domeMinZ + domeMaxZ);
    cranRx = Math.max(4.5 / unitToCm, 0.5 * (domeMaxX - domeMinX));
    cranRz = Math.max(5.0 / unitToCm, 0.5 * (domeMaxZ - domeMinZ));
  }

  const cranRy = Math.max(4.8 / unitToCm, 0.535 * (cranRx + cranRz));
  const cranCy = maxY - cranRy;

  // Populate exact angle-weighted pseudonormals across the entire mesh for unambiguous inside/outside signed distance
  populateAngleWeightedPseudonormals(
    triangles,
    0.002 / unitToCm,
    cranCx,
    cranCy,
    cranCz
  );

  // 3. Detect anterior facial nose direction (+Z vs -Z) in mid-face band [cranCy - 1.05*Ry, cranCy - 0.05*Ry]
  const midFaceTopY = cranCy - cranRy * 0.05;
  const midFaceBotY = cranCy - cranRy * 1.05;
  let maxMidPosZ = 0;
  let maxMidNegZ = 0;
  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    if (t.py > midFaceTopY || t.py < midFaceBotY) continue;
    if (Math.abs(t.px - cranCx) > cranRx * 0.36) continue;
    const dz = t.pz - cranCz;
    if (dz > maxMidPosZ) maxMidPosZ = dz;
    if (-dz > maxMidNegZ) maxMidNegZ = -dz;
  }
  const forwardSignZ: 1 | -1 = maxMidNegZ > maxMidPosZ * 1.12 ? -1 : 1;

  // 4. Detect actual ear pinna lateral protrusion center so ear exclusion is tight and never cuts into the temple!
  let earAreaSum = 0;
  let earAbsXSum = 0;
  let earYSum = 0;
  let earZFwdSum = 0;
  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    const qy = (t.py - cranCy) / cranRy;
    if (qy < -0.58 || qy > 0.14) continue;
    const absDx = Math.abs(t.px - cranCx);
    const qxAbs = absDx / cranRx;
    const qzFwd = ((t.pz - cranCz) / cranRz) * forwardSignZ;
    if (qxAbs > 0.98 && qzFwd > -0.38 && qzFwd < 0.22) {
      earAreaSum += t.area;
      earAbsXSum += absDx * t.area;
      earYSum += (t.py - cranCy) * t.area;
      earZFwdSum += (t.pz - cranCz) * forwardSignZ * t.area;
    }
  }

  const earAbsQx =
    earAreaSum > 0
      ? clamp(earAbsXSum / earAreaSum / cranRx, 0.94, 1.16)
      : 1.01;
  const earQy =
    earAreaSum > 0
      ? clamp(earYSum / earAreaSum / cranRy, -0.42, -0.04)
      : -0.22;
  const earQzFwd =
    earAreaSum > 0
      ? clamp(earZFwdSum / earAreaSum / cranRz, -0.26, 0.06)
      : -0.08;

  // 5. Classify Target Scalp Mask (strictly excluding forehead/face/ear pinnae/neck, while keeping full temples!)
  const scalpList: number[] = [];
  const azBins: number[][] = Array.from({ length: AZIMUTH_BINS }, () => []);
  let crownY = -Infinity;

  for (let i = 0; i < triangles.length; i++) {
    const t = triangles[i];
    const qx = (t.px - cranCx) / cranRx;
    const absQx = Math.abs(qx);
    const qy = (t.py - cranCy) / cranRy;
    const qzRaw = (t.pz - cranCz) / cranRz;
    const qzFwd = qzRaw * forwardSignZ;
    const qRad = Math.hypot(qx, qy, qzFwd);

    if (!hasMeshUVs) {
      const writeSphericalCorner = (
        vx: number,
        vy: number,
        vz: number
      ): [number, number] => {
        const dx = vx - cranCx;
        const dy = vy - cranCy;
        const dz = (vz - cranCz) * forwardSignZ;
        const r = Math.hypot(dx, dy, dz) || 1;
        const u = 0.5 + Math.atan2(dx * forwardSignZ, dz) / (Math.PI * 2);
        const v = 0.5 + Math.asin(clamp(dy / r, -1, 1)) / Math.PI;
        return [u, v];
      };
      [t.ua, t.va] = writeSphericalCorner(t.ax, t.ay, t.az);
      [t.ub, t.vb] = writeSphericalCorner(t.bx, t.by, t.bz);
      [t.uc, t.vc] = writeSphericalCorner(t.cx, t.cy, t.cz);
    }

    if (qy < -0.62 || qRad > 1.38) continue;

    // Outward cranial normal check rejects eye/mouth cavities and folded inner ear-canal faces
    const radialDot =
      (t.nx * qx + t.ny * qy + t.nz * qzRaw) / Math.max(1e-4, qRad);
    if (radialDot < 0.34) continue;

    const nFwd = t.nz * forwardSignZ;
    const nLat = Math.abs(t.nx);

    const qax = Math.abs(t.ax - cranCx) / cranRx;
    const qbx = Math.abs(t.bx - cranCx) / cranRx;
    const qcx = Math.abs(t.cx - cranCx) / cranRx;
    const minVertAbsQx = Math.min(qax, qbx, qcx);

    const qay = (t.ay - cranCy) / cranRy;
    const qby = (t.by - cranCy) / cranRy;
    const qcy = (t.cy - cranCy) / cranRy;
    const minVertQy = Math.min(qay, qby, qcy);

    const qazFwd = ((t.az - cranCz) / cranRz) * forwardSignZ;
    const qbzFwd = ((t.bz - cranCz) / cranRz) * forwardSignZ;
    const qczFwd = ((t.cz - cranCz) / cranRz) * forwardSignZ;
    const maxVertQzFwd = Math.max(qazFwd, qbzFwd, qczFwd);

    // A) Tight Symmetric Ear Pinna Exclusion across centroid, corners, and edge midpoints
    //    (centered strictly on actual ear pinna, never cutting into anterior temple!)
    const evalEarEllip = (aqx: number, eqy: number, eqz: number): number =>
      Math.hypot(
        (aqx - earAbsQx) / 0.172,
        (eqy - earQy) / 0.275,
        (eqz - earQzFwd) / 0.168
      );
    const minEarEllipDist = Math.min(
      evalEarEllip(absQx, qy, qzFwd),
      evalEarEllip(qax, qay, qazFwd),
      evalEarEllip(qbx, qby, qbzFwd),
      evalEarEllip(qcx, qcy, qczFwd),
      evalEarEllip(
        0.5 * (qax + qbx),
        0.5 * (qay + qby),
        0.5 * (qazFwd + qbzFwd)
      ),
      evalEarEllip(
        0.5 * (qbx + qcx),
        0.5 * (qby + qcy),
        0.5 * (qbzFwd + qczFwd)
      ),
      evalEarEllip(
        0.5 * (qcx + qax),
        0.5 * (qcy + qay),
        0.5 * (qczFwd + qazFwd)
      )
    );
    if (minEarEllipDist < 1.04) continue;
    // Also reject folded helix/concha faces inside the ear bounding window
    if (
      absQx > 0.93 &&
      qy < earQy + 0.26 &&
      qzFwd > earQzFwd - 0.19 &&
      qzFwd < earQzFwd + 0.15 &&
      radialDot < 0.68
    ) {
      continue;
    }

    // B) Anterior Forehead & Face Exclusion vs. Lateral Temple / Sideburn Coverage
    // Strict vertex-level central/mid-forehead guard so zero barycentric points on any scalp triangle
    // can ever fall inside the bare forehead zone (`|qx| < 0.66 && qz > 0.50 && qy < 0.58`)
    if (minVertAbsQx < 0.665 && maxVertQzFwd > 0.495 && minVertQy < 0.585) {
      continue;
    }

    if (qzFwd > earQzFwd + 0.11) {
      // Forward-facing forehead / brow / nose / cheek exclusion vs. lateral temple & pre-auricular sideburn tab:
      const isLateralTemple =
        absQx >= 0.69 &&
        minVertAbsQx >= 0.665 &&
        nLat >= 0.42 &&
        nFwd <= 0.68 &&
        qzFwd <= 0.59;

      if (isLateralTemple) {
        // Smooth temporal hairline & pre-auricular sideburn arch in front of the ear
        const fwdFade = smoothstep(earQzFwd + 0.24, 0.58, qzFwd);
        const minTempleQy = -0.06 + 0.62 * fwdFade;
        if (qy < minTempleQy) continue;
      } else {
        // Central & mid-forehead: strictly above anatomical trichion (`qy >= 0.62..0.68` anteriorly)
        const antT = smoothstep(0.1, 0.72, qzFwd);
        const cornerLift = 0.04 * smoothstep(0.26, 0.6, absQx);
        const minForeheadHairlineQy = 0.14 + (0.5 + cornerLift) * antT;
        if (qy < minForeheadHairlineQy) continue;
        if (qzFwd > 0.42 && nFwd > 0.55 && qy < 0.62) continue;
      }
    } else {
      // C) Supra-Auricular Arch & Occipital Nape Exclusion
      const overEarT = 1 - smoothstep(0.0, 0.42, earQzFwd + 0.11 - qzFwd);
      const minPosteriorQy =
        -0.46 + (Math.max(0.06, earQy + 0.28) - -0.46) * overEarT;
      if (qy < minPosteriorQy) continue;
    }

    t.isScalp = true;
    scalpList.push(i);
    const triTopY = Math.max(t.ay, t.by, t.cy);
    if (triTopY > crownY) crownY = triTopY;

    // Record triangle vertices, edge midpoints, and centroid into azimuthal scalp growth-boundary profile
    const recordSample = (vx: number, vy: number, vz: number) => {
      const ux = ((vx - cranCx) / cranRx) * forwardSignZ;
      const uy = (vy - cranCy) / cranRy;
      const uz = ((vz - cranCz) / cranRz) * forwardSignZ;
      const r = Math.hypot(ux, uy, uz);
      if (r < 1e-6) return;
      const az = Math.atan2(ux, uz);
      const phi = Math.acos(clamp(uy / r, -1, 1));
      const bIdx = Math.floor(azimuthToContinuousBin(az)) % AZIMUTH_BINS;
      azBins[bIdx].push(phi);
    };
    recordSample(t.ax, t.ay, t.az);
    recordSample(t.bx, t.by, t.bz);
    recordSample(t.cx, t.cy, t.cz);
    recordSample(0.5 * (t.ax + t.bx), 0.5 * (t.ay + t.by), 0.5 * (t.az + t.bz));
    recordSample(0.5 * (t.bx + t.cx), 0.5 * (t.by + t.cy), 0.5 * (t.bz + t.cz));
    recordSample(0.5 * (t.cx + t.ax), 0.5 * (t.cy + t.ay), 0.5 * (t.cz + t.az));
    recordSample(t.px, t.py, t.pz);
  }

  // Fallback if an unconventional mesh had zero triangles passing strict dome bounds
  if (scalpList.length === 0) {
    for (let i = 0; i < triangles.length; i++) {
      const t = triangles[i];
      if (t.py >= cranCy + cranRy * 0.25 && t.ny > 0.2) {
        t.isScalp = true;
        scalpList.push(i);
        const triTopY = Math.max(t.ay, t.by, t.cy);
        if (triTopY > crownY) crownY = triTopY;
      }
    }
  }
  if (!Number.isFinite(crownY)) {
    crownY = maxY;
  }

  const scalpAzimuthMaxPhi = smoothAndFillCircularProfile(
    azBins,
    0.985,
    1.35,
    3
  );

  const scalpTriangleIndices = new Uint32Array(scalpList);
  const allTriangleIndices = new Uint32Array(triangles.length);
  for (let i = 0; i < triangles.length; i++) {
    allTriangleIndices[i] = i;
  }

  const scalpBVH = new TargetTriangleBVH(triangles, scalpTriangleIndices);
  const fullHeadBVH = new TargetTriangleBVH(triangles, allTriangleIndices);

  const neckPivot: [number, number, number] = [
    cranCx,
    cranCy - cranRy * 1.48,
    cranCz,
  ];

  const canonicalLod0 = extractCanonicalLod0HeadMesh(rawRoot, name);

  return {
    name,
    triangleCount: triangles.length,
    scalpTriangleCount: scalpTriangleIndices.length,
    hasMeshUVs,
    unitToCm,
    unitToMeters,
    unitLabel,
    forwardSignZ,
    boundsMin: [minX, minY, minZ],
    boundsMax: [maxX, maxY, maxZ],
    cranCenter: [cranCx, cranCy, cranCz],
    cranRadii: [cranRx, cranRy, cranRz],
    earOffset: [
      earAbsQx * cranRx,
      earQy * cranRy,
      earQzFwd * cranRz * forwardSignZ,
    ],
    scalpAzimuthMaxPhi,
    crownY,
    neckPivot,
    triangles,
    scalpTriangleIndices,
    queryNearestScalpPoint: (
      x,
      y,
      z,
      maxDist,
      out,
      prefDirX = 0,
      prefDirY = 0,
      prefDirZ = 0,
      minNormalDot = -2
    ) =>
      scalpBVH.queryClosest(
        x,
        y,
        z,
        maxDist,
        out,
        prefDirX,
        prefDirY,
        prefDirZ,
        minNormalDot
      ),
    raycastScalp: (ox, oy, oz, dx, dy, dz, out) =>
      scalpBVH.raycastOutward(ox, oy, oz, dx, dy, dz, out),
    queryNearestHeadPoint: (x, y, z, maxDist, out) =>
      fullHeadBVH.queryClosest(x, y, z, maxDist, out),
    canonicalLod0,
  };
}

/**
 * Evaluates independent Full-Head BVH signed & unsigned root-to-skin distance residuals (in `mm`)
 * across a flat `[x, y, z, ...]` curve position buffer in Target `.GLB` native units.
 */
export function evaluateFullHeadRootResiduals(
  targetHead: TargetHeadSurface,
  nativePositions: Float32Array,
  pointsPerStrand: number,
  curveIndices?: ArrayLike<number> | null
): TargetFitResidualReport {
  const nativeToMm = targetHead.unitToCm * 10;
  const nativeToCm = targetHead.unitToCm;
  const totalCurves = curveIndices
    ? curveIndices.length
    : Math.floor(nativePositions.length / (pointsPerStrand * 3));

  if (totalCurves === 0) {
    return {
      evaluatedRootCount: 0,
      within2MmCount: 0,
      insideOver2MmCount: 0,
      outsideOver2MmCount: 0,
      shortRootCount: 0,
      shortMissOver2MmCount: 0,
      medianAbsMm: 0,
      p95AbsMm: 0,
      maxAbsMm: 0,
    };
  }

  const absDistsMm = new Float64Array(totalCurves);
  const hit: TargetSurfaceHit = {
    qx: 0,
    qy: 0,
    qz: 0,
    nx: 0,
    ny: 1,
    nz: 0,
    pnx: 0,
    pny: 1,
    pnz: 0,
    u: 0.5,
    v: 0.5,
    dist: 0,
    signedDist: 0,
    triIndex: -1,
  };

  let insideOver2MmCount = 0;
  let outsideOver2MmCount = 0;
  let within2MmCount = 0;
  let shortRootCount = 0;
  let shortMissOver2MmCount = 0;
  let maxAbsMm = 0;

  for (let i = 0; i < totalCurves; i++) {
    const c = curveIndices ? curveIndices[i] : i;
    const base = c * pointsPerStrand * 3;
    const rx = nativePositions[base];
    const ry = nativePositions[base + 1];
    const rz = nativePositions[base + 2];

    let arcLenCm = 0;
    for (let p = 1; p < pointsPerStrand; p++) {
      const i0 = base + (p - 1) * 3;
      const i1 = base + p * 3;
      arcLenCm += Math.hypot(
        nativePositions[i1] - nativePositions[i0],
        nativePositions[i1 + 1] - nativePositions[i0 + 1],
        nativePositions[i1 + 2] - nativePositions[i0 + 2]
      );
    }
    arcLenCm *= nativeToCm;
    const isShort = arcLenCm < 2.0;
    if (isShort) shortRootCount++;

    targetHead.queryNearestHeadPoint(rx, ry, rz, Infinity, hit);
    const signedMm = hit.signedDist * nativeToMm;
    const absMm = Math.abs(signedMm);
    absDistsMm[i] = absMm;
    if (absMm > maxAbsMm) maxAbsMm = absMm;

    if (signedMm < -2.0) {
      insideOver2MmCount++;
      if (isShort) shortMissOver2MmCount++;
    } else if (signedMm > 2.0) {
      outsideOver2MmCount++;
      if (isShort) shortMissOver2MmCount++;
    } else {
      within2MmCount++;
    }
  }

  absDistsMm.sort();
  const round3 = (v: number) => Math.round(v * 1000) / 1000;

  return {
    evaluatedRootCount: totalCurves,
    within2MmCount,
    insideOver2MmCount,
    outsideOver2MmCount,
    shortRootCount,
    shortMissOver2MmCount,
    medianAbsMm: round3(computeQuantileSorted(absDistsMm, 0.5)),
    p95AbsMm: round3(computeQuantileSorted(absDistsMm, 0.95)),
    maxAbsMm: round3(maxAbsMm),
  };
}

/**
 * Computes a clamped minimal rotation matrix `R` (3x3 row-major) taking unit vector `from` toward `to`
 * by at most `maxAngleRad` (weighted by `weight in [0..1]`).
 */
function buildClampedTransportRotation(
  fromX: number,
  fromY: number,
  fromZ: number,
  toX: number,
  toY: number,
  toZ: number,
  weight: number,
  maxAngleRad: number,
  outMat9: Float64Array
): void {
  const ax = fromY * toZ - fromZ * toY;
  const ay = fromZ * toX - fromX * toZ;
  const az = fromX * toY - fromY * toX;
  const sinA = Math.hypot(ax, ay, az);
  const cosA = clamp(fromX * toX + fromY * toY + fromZ * toZ, -1, 1);

  if (sinA < 1e-6 || weight <= 0 || maxAngleRad <= 0) {
    outMat9[0] = 1;
    outMat9[1] = 0;
    outMat9[2] = 0;
    outMat9[3] = 0;
    outMat9[4] = 1;
    outMat9[5] = 0;
    outMat9[6] = 0;
    outMat9[7] = 0;
    outMat9[8] = 1;
    return;
  }

  const rawAngle = Math.atan2(sinA, cosA);
  const angle = Math.min(maxAngleRad, rawAngle * weight);
  const kx = ax / sinA;
  const ky = ay / sinA;
  const kz = az / sinA;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const omc = 1 - c;

  outMat9[0] = c + kx * kx * omc;
  outMat9[1] = kx * ky * omc - kz * s;
  outMat9[2] = kx * kz * omc + ky * s;

  outMat9[3] = ky * kx * omc + kz * s;
  outMat9[4] = c + ky * ky * omc;
  outMat9[5] = ky * kz * omc - kx * s;

  outMat9[6] = kz * kx * omc - ky * s;
  outMat9[7] = kz * ky * omc + kx * s;
  outMat9[8] = c + kz * kz * omc;
}

/**
 * Seats a `TracedStrandCloud` onto an un-centered lightweight MetaHuman Target `.GLB`:
 * 1. Aligns the source scalp growth region (azimuthal hairline & temple polar boundary profile) onto the
 *    Target `.GLB`'s anatomical scalp growth mask so anterior roots align cleanly with the target forehead
 *    hairline (zero hair over the forehead) and lateral roots fill the target temples (zero bare temples).
 * 2. Projects 100% of active scalp roots onto valid target scalp triangles (`isScalp === true`) with exact
 *    barycentric `FLOAT2` `groom_root_uv` — eliminating partial `smoothstep` snaps and unprojected free-space leaks.
 * 3. Transports remaining lock control points `p = 1..P-1` with uniform length scaling, gentle clamped surface-normal
 *    alignment, full-head BVH skin clearance, and inextensible segment arc-length preservation.
 */
export function fitStrandCloudToTargetHead(
  cloud: TracedStrandCloud,
  volume: SegmentedHairVolume | null | undefined,
  targetHead: TargetHeadSurface,
  options: {
    exportTransform?: Partial<GroomExportTransform> | null;
    maxSnapDistanceCm?: number;
    targetImportFrame?: TargetImportFrame;
  } = {}
): FittedTargetGroom {
  const cleanXf = sanitizeGroomExportTransform(options.exportTransform);
  const targetImportFrame: TargetImportFrame =
    options.targetImportFrame ?? 'ue5InterchangeXZY';
  const N = cloud.strandCount;
  const P = cloud.pointsPerStrand;

  // 1. Characterize the active source scalp growth region directly from active `gid === 0` roots + anatomical landmarks
  const faceUnit = volume ? Math.max(0.16, volume.semantics.faceUnit) : 0.42;
  const defaultCmPerNorm = (0.074 / faceUnit) * 100;

  const activeScalpIndices: number[] = [];
  const rootXs: number[] = [];
  const rootYs: number[] = [];
  const rootZs: number[] = [];

  for (let s = 0; s < N; s++) {
    if (cloud.strandActive && cloud.strandActive[s] === 0) continue;
    if ((cloud.strandGroupIds[s] ?? 0) !== 0) continue;
    activeScalpIndices.push(s);
    const b = s * P * 3;
    rootXs.push(cloud.positions[b]);
    rootYs.push(cloud.positions[b + 1]);
    rootZs.push(cloud.positions[b + 2]);
  }

  let srcCx = volume ? volume.semantics.craniumCenter[0] : 0;
  let srcCy = volume ? volume.semantics.craniumCenter[1] : 1.05;
  let srcCz = volume ? volume.semantics.craniumCenter[2] : 0;
  let srcDomeRx = volume
    ? Math.max(0.06, volume.semantics.craniumRadii[0])
    : 0.22;
  let srcDomeRy = volume
    ? Math.max(0.06, volume.semantics.craniumRadii[1])
    : 0.25;
  let srcDomeRz = volume
    ? Math.max(0.06, volume.semantics.craniumRadii[2])
    : 0.24;

  if (activeScalpIndices.length >= 16) {
    const sx = Float64Array.from(rootXs).sort();
    const sy = Float64Array.from(rootYs).sort();
    const sz = Float64Array.from(rootZs).sort();

    const x01 = computeQuantileSorted(sx, 0.01);
    const x99 = computeQuantileSorted(sx, 0.99);
    const y98 = computeQuantileSorted(sy, 0.985);
    const z02 = computeQuantileSorted(sz, 0.015);
    const z98 = computeQuantileSorted(sz, 0.985);

    srcCx = 0.5 * (x01 + x99);
    srcDomeRx = Math.max(0.06, 0.5 * (x99 - x01));
    const rawRootMidZ = 0.5 * (z02 + z98);
    srcDomeRz = Math.max(0.06, 0.5 * (z98 - z02));

    if (volume) {
      // Anchor vertical cranial equator and AP center using ear landmarks so thick pompadour crown lift
      // or thick occipital hair never shifts the growth dome downward or forward onto the forehead
      const sem = volume.semantics;
      const earEqY = sem.earCenter[1] + 0.22 * sem.craniumRadii[1];
      srcCy = 0.5 * (sem.craniumCenter[1] + earEqY);
      const earAnchoredCz = sem.earCenter[2] + 0.12 * srcDomeRz;
      srcCz = 0.55 * rawRootMidZ + 0.45 * earAnchoredCz;
    } else {
      srcCz = rawRootMidZ;
      const y10 = computeQuantileSorted(sy, 0.1);
      srcCy = y10 + 0.35 * (y98 - y10);
    }
    srcDomeRy = Math.max(0.06, y98 - srcCy);
  }

  // Build azimuthal polar-angle boundary profile `srcAzimuthMaxPhi` of the source active scalp roots
  const srcAzBins: number[][] = Array.from({ length: AZIMUTH_BINS }, () => []);
  for (let i = 0; i < activeScalpIndices.length; i++) {
    const s = activeScalpIndices[i];
    const b = s * P * 3;
    const ux = (cloud.positions[b] - srcCx) / srcDomeRx;
    const uy = (cloud.positions[b + 1] - srcCy) / srcDomeRy;
    const uz = (cloud.positions[b + 2] - srcCz) / srcDomeRz;
    const r = Math.hypot(ux, uy, uz);
    if (r < 1e-6) continue;
    const az = Math.atan2(ux, uz);
    const phi = Math.acos(clamp(uy / r, -1, 1));
    const bIdx = Math.floor(azimuthToContinuousBin(az)) % AZIMUTH_BINS;
    srcAzBins[bIdx].push(phi);
  }

  const srcAzimuthMaxPhi = smoothAndFillCircularProfile(
    srcAzBins,
    0.985,
    1.35,
    3
  );

  // Median azimuthal polar ratio for smooth, swirl-free crown interior (`uPhi -> 0`)
  const binRatios = new Float64Array(AZIMUTH_BINS);
  for (let i = 0; i < AZIMUTH_BINS; i++) {
    binRatios[i] = clamp(
      targetHead.scalpAzimuthMaxPhi[i] / Math.max(0.25, srcAzimuthMaxPhi[i]),
      0.55,
      1.45
    );
  }
  const sortedRatios = Float64Array.from(binRatios).sort();
  const crownIsotropicPhiRatio = computeQuantileSorted(sortedRatios, 0.5);

  // Build directional dermal-radius baseline `srcDermalRadiusGrid` (36 az x 12 phi) from low quantile (0.20)
  // of active scalp root radii so 3D Lock-Core fibers elevated above the source dermis retain their outer lock volume
  // over `p = 1..P-1` even after `p = 0` snaps 100% flush onto the target scalp skin!
  const DERM_AZ_BINS = 36;
  const DERM_PHI_BINS = 12;
  const DERM_PHI_MAX = 1.95;
  const dermCellLists: number[][] = Array.from(
    { length: DERM_AZ_BINS * DERM_PHI_BINS },
    () => []
  );
  const allRootRadii: number[] = [];
  for (let i = 0; i < activeScalpIndices.length; i++) {
    const s = activeScalpIndices[i];
    const b = s * P * 3;
    const dx = cloud.positions[b] - srcCx;
    const dy = cloud.positions[b + 1] - srcCy;
    const dz = cloud.positions[b + 2] - srcCz;
    const rWorld = Math.hypot(dx, dy, dz);
    if (rWorld < 1e-5) continue;
    allRootRadii.push(rWorld);
    const ux = dx / srcDomeRx;
    const uy = dy / srcDomeRy;
    const uz = dz / srcDomeRz;
    const ur = Math.hypot(ux, uy, uz) || 1;
    const az = Math.atan2(ux, uz);
    const phi = Math.acos(clamp(uy / ur, -1, 1));
    let azNorm = (az + Math.PI) / (Math.PI * 2);
    azNorm -= Math.floor(azNorm);
    const aIdx = Math.min(DERM_AZ_BINS - 1, Math.floor(azNorm * DERM_AZ_BINS));
    const pIdx = Math.min(
      DERM_PHI_BINS - 1,
      Math.floor((clamp(phi, 0, DERM_PHI_MAX) / DERM_PHI_MAX) * DERM_PHI_BINS)
    );
    dermCellLists[pIdx * DERM_AZ_BINS + aIdx].push(rWorld);
  }
  allRootRadii.sort((a, b) => a - b);
  const fallbackDermalR =
    allRootRadii.length > 0
      ? computeQuantileSorted(Float64Array.from(allRootRadii), 0.22)
      : Math.sqrt(srcDomeRx * srcDomeRz) * 0.9;

  const srcDermalGrid = new Float64Array(DERM_AZ_BINS * DERM_PHI_BINS);
  const dermPop = new Uint8Array(DERM_AZ_BINS * DERM_PHI_BINS);
  for (let c = 0; c < dermCellLists.length; c++) {
    const arr = dermCellLists[c];
    if (arr.length > 0) {
      arr.sort((a, b) => a - b);
      srcDermalGrid[c] = computeQuantileSorted(Float64Array.from(arr), 0.22);
      dermPop[c] = 1;
    } else {
      srcDermalGrid[c] = fallbackDermalR;
    }
  }
  for (let pIdx = 0; pIdx < DERM_PHI_BINS; pIdx++) {
    const rowOff = pIdx * DERM_AZ_BINS;
    for (let aIdx = 0; aIdx < DERM_AZ_BINS; aIdx++) {
      if (dermPop[rowOff + aIdx]) continue;
      let sum = 0;
      let cnt = 0;
      for (let dp = -1; dp <= 1; dp++) {
        const np = pIdx + dp;
        if (np < 0 || np >= DERM_PHI_BINS) continue;
        for (let da = -2; da <= 2; da++) {
          const na = (aIdx + da + DERM_AZ_BINS) % DERM_AZ_BINS;
          if (dermPop[np * DERM_AZ_BINS + na]) {
            sum += srcDermalGrid[np * DERM_AZ_BINS + na];
            cnt++;
          }
        }
      }
      if (cnt > 0) srcDermalGrid[rowOff + aIdx] = sum / cnt;
    }
  }

  const sampleSourceDermalRadius = (az: number, phi: number): number => {
    let azNorm = (az + Math.PI) / (Math.PI * 2);
    azNorm -= Math.floor(azNorm);
    let fA = azNorm * DERM_AZ_BINS - 0.5;
    if (fA < 0) fA += DERM_AZ_BINS;
    const a0 = Math.floor(fA) % DERM_AZ_BINS;
    const a1 = (a0 + 1) % DERM_AZ_BINS;
    const tA = fA - Math.floor(fA);

    const fP = clamp(
      (phi / DERM_PHI_MAX) * DERM_PHI_BINS - 0.5,
      0,
      DERM_PHI_BINS - 1.0001
    );
    const p0 = Math.floor(fP);
    const p1 = Math.min(DERM_PHI_BINS - 1, p0 + 1);
    const tP = fP - p0;

    const r00 = srcDermalGrid[p0 * DERM_AZ_BINS + a0];
    const r10 = srcDermalGrid[p0 * DERM_AZ_BINS + a1];
    const r01 = srcDermalGrid[p1 * DERM_AZ_BINS + a0];
    const r11 = srcDermalGrid[p1 * DERM_AZ_BINS + a1];
    const r0 = r00 * (1 - tA) + r10 * tA;
    const r1 = r01 * (1 - tA) + r11 * tA;
    return r0 * (1 - tP) + r1 * tP;
  };

  // Uniform physical lock length & volume scale (geometric mean of horizontal inner skull radii, matching `tgtHorizR`)
  const srcSkullHorizR = volume
    ? (() => {
        const sem = volume.semantics;
        const innerRx = Math.max(
          0.05,
          Math.min(
            sem.earCenter[0] > 0.04 ? sem.earCenter[0] * 0.98 : sem.craniumRadii[0],
            sem.craniumRadii[0]
          )
        );
        const innerRz = Math.max(
          innerRx,
          Math.min(sem.craniumRadii[2] * 0.9, innerRx * 1.32)
        );
        return Math.sqrt(innerRx * innerRz);
      })()
    : Math.sqrt(srcDomeRx * srcDomeRz) * 0.88;
  const [tgtCx, tgtCy, tgtCz] = targetHead.cranCenter;
  const [tgtRx, tgtRy, tgtRz] = targetHead.cranRadii;
  const tgtHorizR = Math.sqrt(tgtRx * tgtRz);

  const baselineScaleToNative = defaultCmPerNorm / targetHead.unitToCm;
  const skullRatioScale = tgtHorizR / Math.max(0.04, srcSkullHorizR);
  const baseScaleToNative = clamp(
    0.88 * skullRatioScale + 0.12 * baselineScaleToNative,
    baselineScaleToNative * 0.55,
    baselineScaleToNative * 2.15
  );
  const scaleToNative = baseScaleToNative * cleanXf.scale;
  const lengthScaleToCm = scaleToNative * targetHead.unitToCm;

  const fwdSign = targetHead.forwardSignZ;
  const cmToNative = 1 / targetHead.unitToCm;
  const xfOffsetNativeX =
    targetImportFrame === 'ue5XForwardZNegXY'
      ? -cleanXf.offsetYCm * cmToNative
      : cleanXf.offsetXCm * cmToNative;
  const xfOffsetNativeY = cleanXf.offsetZCm * cmToNative;
  const xfOffsetNativeZ =
    targetImportFrame === 'ue5XForwardZNegXY'
      ? cleanXf.offsetXCm * cmToNative
      : cleanXf.offsetYCm * cmToNative;
  const [pivX, pivY, pivZ] = targetHead.neckPivot;

  const applyExportTransformNative = (
    bx: number,
    by: number,
    bz: number,
    out: Float64Array
  ): void => {
    out[0] = pivX + (bx - pivX) * cleanXf.scale + xfOffsetNativeX;
    out[1] = pivY + (by - pivY) * cleanXf.scale + xfOffsetNativeY;
    out[2] = pivZ + (bz - pivZ) * cleanXf.scale + xfOffsetNativeZ;
  };

  const computeTargetSphericalUV = (
    nx: number,
    ny: number,
    nz: number
  ): [number, number] => {
    const dx = (nx - tgtCx) * fwdSign;
    const dy = ny - tgtCy;
    const dz = (nz - tgtCz) * fwdSign;
    const r = Math.hypot(dx, dy, dz) || 1;
    const u = 0.5 + Math.atan2(dx, dz) / (Math.PI * 2);
    const v = 0.5 + Math.asin(clamp(dy / r, -1, 1)) / Math.PI;
    return [u, v];
  };

  const nativePositions = new Float32Array(N * P * 3);
  const rootUVs = new Float32Array(N * 2);
  const fittedMask = new Uint8Array(N);

  const xfPt = new Float64Array(3);
  const rotMat = new Float64Array(9);
  const hit: TargetSurfaceHit = {
    qx: 0,
    qy: 0,
    qz: 0,
    nx: 0,
    ny: 1,
    nz: 0,
    pnx: 0,
    pny: 1,
    pnz: 0,
    u: 0.5,
    v: 0.5,
    dist: 0,
    signedDist: 0,
    triIndex: -1,
  };

  const rayOriginX = tgtCx;
  const rayOriginY = tgtCy - tgtRy * 0.06;
  const rayOriginZ = tgtCz;
  const skinClearanceNative = 0.045 * cmToNative; // 0.45 mm shaft exterior clearance
  const shaftQueryRadius = Math.max(2.2 * cmToNative, skinClearanceNative * 6);

  let fittedScalpRootCount = 0;
  let totalScalpRootCount = 0;

  for (let s = 0; s < N; s++) {
    const isActive = !cloud.strandActive || cloud.strandActive[s] !== 0;
    const gid = cloud.strandGroupIds[s] ?? 0;
    const sBase = s * P * 3;
    const srx = cloud.positions[sBase];
    const sry = cloud.positions[sBase + 1];
    const srz = cloud.positions[sBase + 2];

    // Measure source strand physical arc length in cm to distinguish short coverage (< 2 cm) vs long locks
    let srcArcLen = 0;
    for (let p = 1; p < P; p++) {
      const i0 = sBase + (p - 1) * 3;
      const i1 = sBase + p * 3;
      srcArcLen += Math.hypot(
        cloud.positions[i1] - cloud.positions[i0],
        cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
        cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
      );
    }
    const isShortStrand = srcArcLen * lengthScaleToCm < 2.0;

    let seatX: number;
    let seatY: number;
    let seatZ: number;
    let surfNx = 0;
    let surfNy = 1;
    let surfNz = 0;
    let srcOutX = 0;
    let srcOutY = 1;
    let srcOutZ = 0;
    let rootU = 0.5;
    let rootV = 0.5;
    let didFit = false;

    if (isActive && gid === 0) {
      totalScalpRootCount++;

      // 1) Express source root in source growth-dome spherical coordinates
      const ux = (srx - srcCx) / srcDomeRx;
      const uy = (sry - srcCy) / srcDomeRy;
      const uz = (srz - srcCz) / srcDomeRz;
      const ur = Math.hypot(ux, uy, uz) || 1;
      srcOutX = (ux / ur) * fwdSign;
      srcOutY = uy / ur;
      srcOutZ = (uz / ur) * fwdSign;

      const az = Math.atan2(ux, uz);
      const phiSrc = Math.acos(clamp(uy / ur, -1, 1));
      const phiSrcMax = Math.max(
        0.25,
        sampleCircularProfile(srcAzimuthMaxPhi, az)
      );
      const phiTgtMax = Math.max(
        0.25,
        sampleCircularProfile(targetHead.scalpAzimuthMaxPhi, az)
      );

      // Smooth growth-region warp: isotropic at crown (`uPhi = 0`), matching target hairline/temple boundary at `uPhi -> 1`.
      // Cap expansion at the central anterior forehead (`cos(az) > 0.64`) to <= 1.02 so an authored high hairline
      // is never pulled downward onto the forehead, while allowing lateral temples (`|az| >= 50°`, `cos(az) <= 0.64`) to expand up to 1.72x.
      const uPhi = phiSrc / phiSrcMax;
      const frontness = smoothstep(0.64, 0.88, Math.cos(az));
      const maxAllowRatio = 1.72 - 0.7 * frontness;
      const azRatio = clamp(phiTgtMax / phiSrcMax, 0.52, maxAllowRatio);
      const crownRatio = Math.min(crownIsotropicPhiRatio, maxAllowRatio);
      const blend = smoothstep(0.08, 0.72, uPhi);
      const effRatio = crownRatio * (1 - blend) + azRatio * blend;
      let phiTgt = phiSrc * effRatio;

      // Smoothly bound inside `0.992 * phiTgtMax` so overhanging roots never spill past the hairline or pile onto a hard edge
      const softStart = phiTgtMax * 0.9;
      const hardCap = phiTgtMax * 0.992;
      if (phiTgt > softStart) {
        const span = Math.max(1e-4, hardCap - softStart);
        phiTgt = softStart + span * Math.tanh((phiTgt - softStart) / span);
      }

      const sinPhi = Math.sin(phiTgt);
      const cosPhi = Math.cos(phiTgt);
      const dirX = sinPhi * Math.sin(az) * fwdSign;
      const dirY = cosPhi;
      const dirZ = sinPhi * Math.cos(az) * fwdSign;

      // Candidate point on target neurocranial ellipsoid
      const candX = tgtCx + dirX * tgtRx;
      const candY = tgtCy + dirY * tgtRy;
      const candZ = tgtCz + dirZ * tgtRz;

      let rdx = candX - rayOriginX;
      let rdy = candY - rayOriginY;
      let rdz = candZ - rayOriginZ;
      const rLen = Math.hypot(rdx, rdy, rdz) || 1;
      rdx /= rLen;
      rdy /= rLen;
      rdz /= rLen;

      // 2) 100% Exact Projection onto Valid Target Scalp (`scalpBVH`) — ZERO partial snaps & ZERO unprojected rejects
      let projected = targetHead.raycastScalp(
        rayOriginX,
        rayOriginY,
        rayOriginZ,
        rdx,
        rdy,
        rdz,
        hit
      );
      if (!projected) {
        projected = targetHead.queryNearestScalpPoint(
          candX,
          candY,
          candZ,
          Infinity,
          hit,
          rdx,
          rdy,
          rdz,
          0.0
        );
      }
      if (!projected) {
        projected = targetHead.queryNearestScalpPoint(
          candX,
          candY,
          candZ,
          Infinity,
          hit
        );
      }

      if (projected) {
        seatX = hit.qx;
        seatY = hit.qy;
        seatZ = hit.qz;
        surfNx = hit.nx;
        surfNy = hit.ny;
        surfNz = hit.nz;
        rootU = hit.u;
        rootV = hit.v;
        didFit = true;
        fittedScalpRootCount++;
        fittedMask[s] = 1;
      } else {
        seatX = candX;
        seatY = candY;
        seatZ = candZ;
        surfNx = rdx;
        surfNy = rdy;
        surfNz = rdz;
      }
    } else {
      // Facial or inactive strands: rigid cranial mapping + exact full-head snap for active facial roots
      seatX = tgtCx + (srx - srcCx) * fwdSign * baseScaleToNative;
      seatY = tgtCy + (sry - srcCy) * baseScaleToNative;
      seatZ = tgtCz + (srz - srcCz) * fwdSign * baseScaleToNative;

      if (
        isActive &&
        targetHead.queryNearestHeadPoint(
          seatX,
          seatY,
          seatZ,
          3.0 * cmToNative,
          hit
        )
      ) {
        seatX = hit.qx;
        seatY = hit.qy;
        seatZ = hit.qz;
        surfNx = hit.nx;
        surfNy = hit.ny;
        surfNz = hit.nz;
        rootU = hit.u;
        rootV = hit.v;
        didFit = true;
        fittedMask[s] = 1;
      }
    }

    // Apply optional user UE5 Export Transform around target neckPivot (identity by default -> stays right on skin!)
    applyExportTransformNative(seatX, seatY, seatZ, xfPt);
    const finalRootX = xfPt[0];
    const finalRootY = xfPt[1];
    const finalRootZ = xfPt[2];

    if (!didFit) {
      [rootU, rootV] = computeTargetSphericalUV(
        finalRootX,
        finalRootY,
        finalRootZ
      );
    }

    rootUVs[s * 2] = rootU;
    rootUVs[s * 2 + 1] = rootV;

    nativePositions[sBase] = finalRootX;
    nativePositions[sBase + 1] = finalRootY;
    nativePositions[sBase + 2] = finalRootZ;

    // Gentle clamped normal-frame rotation so temple/hairline fibers follow target surface curvature without losing lock drape
    if (isActive && gid === 0 && didFit) {
      buildClampedTransportRotation(
        srcOutX,
        srcOutY,
        srcOutZ,
        surfNx,
        surfNy,
        surfNz,
        isShortStrand ? 0.92 : 0.55,
        isShortStrand ? 0.52 : 0.34,
        rotMat
      );
    } else {
      rotMat[0] = 1;
      rotMat[1] = 0;
      rotMat[2] = 0;
      rotMat[3] = 0;
      rotMat[4] = 1;
      rotMat[5] = 0;
      rotMat[6] = 0;
      rotMat[7] = 0;
      rotMat[8] = 1;
    }

    // Restore authored 3D lock elevation above the dermal skull over `p = 1..P-1` for elevated Lock-Core fibers
    // while keeping `p = 0` (`nativePositions[sBase..sBase+2]`) 100% flush on target scalp skin and segment lengths inextensible!
    let lockElevNative = 0;
    if (isActive && gid === 0 && didFit && !isShortStrand) {
      const rdx0 = srx - srcCx;
      const rdy0 = sry - srcCy;
      const rdz0 = srz - srcCz;
      const rRootWorld = Math.hypot(rdx0, rdy0, rdz0);
      const ux0 = rdx0 / srcDomeRx;
      const uy0 = rdy0 / srcDomeRy;
      const uz0 = rdz0 / srcDomeRz;
      const ur0 = Math.hypot(ux0, uy0, uz0) || 1;
      const az0 = Math.atan2(ux0, uz0);
      const phi0 = Math.acos(clamp(uy0 / ur0, -1, 1));
      const rDermWorld = sampleSourceDermalRadius(az0, phi0);
      const excessWorld = rRootWorld - rDermWorld;
      if (excessWorld > 0.0012) {
        lockElevNative = Math.min(
          2.5 * cmToNative,
          (excessWorld - 0.0006) * scaleToNative
        );
      }
    }

    let carryPushX = 0;
    let carryPushY = 0;
    let carryPushZ = 0;

    for (let p = 1; p < P; p++) {
      const idx = sBase + p * 3;
      const prevIdx = idx - 3;
      const targetSegLen =
        Math.hypot(
          cloud.positions[idx] - cloud.positions[prevIdx],
          cloud.positions[idx + 1] - cloud.positions[prevIdx + 1],
          cloud.positions[idx + 2] - cloud.positions[prevIdx + 2]
        ) * scaleToNative;

      // Source offset from root mapped to native orientation + uniform physical scale
      const relX = (cloud.positions[idx] - srx) * fwdSign * scaleToNative;
      const relY = (cloud.positions[idx + 1] - sry) * scaleToNative;
      const relZ = (cloud.positions[idx + 2] - srz) * fwdSign * scaleToNative;

      const rotX = rotMat[0] * relX + rotMat[1] * relY + rotMat[2] * relZ;
      const rotY = rotMat[3] * relX + rotMat[4] * relY + rotMat[5] * relZ;
      const rotZ = rotMat[6] * relX + rotMat[7] * relY + rotMat[8] * relZ;

      const tNorm = P > 1 ? p / (P - 1) : 1;
      const elevAlpha =
        lockElevNative > 0
          ? smoothstep(0.0, 0.24, tNorm) * (1 - 0.14 * tNorm)
          : 0;
      const elevOff = lockElevNative * elevAlpha;

      let px = finalRootX + rotX + surfNx * elevOff + carryPushX;
      let py = finalRootY + rotY + surfNy * elevOff + carryPushY;
      let pz = finalRootZ + rotZ + surfNz * elevOff + carryPushZ;

      const minClear =
        p === 1 ? skinClearanceNative * 0.45 : skinClearanceNative;

      if (
        isActive &&
        py > tgtCy - tgtRy * 1.45 &&
        targetHead.queryNearestHeadPoint(px, py, pz, shaftQueryRadius, hit)
      ) {
        if (hit.signedDist < minClear && hit.signedDist > -3.5 * cmToNative) {
          const push = minClear - hit.signedDist;
          const pushX = hit.pnx * push;
          const pushY = hit.pny * push;
          const pushZ = hit.pnz * push;
          px += pushX;
          py += pushY;
          pz += pushZ;
          carryPushX = (carryPushX + pushX) * 0.82;
          carryPushY = (carryPushY + pushY) * 0.82;
          carryPushZ = (carryPushZ + pushZ) * 0.82;
        } else {
          carryPushX *= 0.86;
          carryPushY *= 0.86;
          carryPushZ *= 0.86;
        }
      }

      // Preserve exact inextensible segment arc-length around `prev`
      const prevX = nativePositions[prevIdx];
      const prevY = nativePositions[prevIdx + 1];
      const prevZ = nativePositions[prevIdx + 2];
      let dx = px - prevX;
      let dy = py - prevY;
      let dz = pz - prevZ;
      let curLen = Math.hypot(dx, dy, dz);
      if (curLen > 1e-8 && targetSegLen > 1e-8) {
        const ratio = targetSegLen / curLen;
        px = prevX + dx * ratio;
        py = prevY + dy * ratio;
        pz = prevZ + dz * ratio;

        // Tangential slide guard if length renormalization dipped slightly back inside skin
        if (
          isActive &&
          py > tgtCy - tgtRy * 1.45 &&
          targetHead.queryNearestHeadPoint(
            px,
            py,
            pz,
            skinClearanceNative * 3,
            hit
          ) &&
          hit.signedDist < 0
        ) {
          px -= hit.pnx * (hit.signedDist - minClear * 0.5);
          py -= hit.pny * (hit.signedDist - minClear * 0.5);
          pz -= hit.pnz * (hit.signedDist - minClear * 0.5);
          dx = px - prevX;
          dy = py - prevY;
          dz = pz - prevZ;
          curLen = Math.hypot(dx, dy, dz);
          if (curLen > 1e-8) {
            const r2 = targetSegLen / curLen;
            px = prevX + dx * r2;
            py = prevY + dy * r2;
            pz = prevZ + dz * r2;
          }
        }
      }

      nativePositions[idx] = px;
      nativePositions[idx + 1] = py;
      nativePositions[idx + 2] = pz;
    }
  }

  const residuals = evaluateFullHeadRootResiduals(
    targetHead,
    nativePositions,
    P,
    activeScalpIndices
  );

  return {
    nativePositions,
    rootUVs,
    fittedMask,
    lengthScaleToCm,
    cmToNative,
    nativeToCm: targetHead.unitToCm,
    fittedScalpRootCount,
    totalScalpRootCount,
    residuals,
  };
}

// ============================================================================
// Reference MetaHuman `LOD0` Alignment, Barycentric Root Anchors & Transfer
// ============================================================================

export class TargetTopologyMismatchError extends Error {
  public readonly compatibility: TopologyCompatibilityResult;

  constructor(compatibility: TopologyCompatibilityResult) {
    super(compatibility.message);
    this.name = 'TargetTopologyMismatchError';
    this.compatibility = compatibility;
  }
}

/**
 * Canonical un-skipped `LOD0` primary head mesh extracted from a Reference (`metahuman-head.glb`)
 * or Destination MetaHuman `.GLB`.
 *
 * Preserves 100% of triangles `0..triangleCount - 1` in exact index-buffer order so
 * `(triangleIndex, wA, wB, wC)` transfers 1:1 across compatible MetaHuman heads while
 * interpolating destination `FLOAT2` UVs directly from the destination mesh's UV buffer.
 */
export interface CanonicalLod0HeadMesh {
  name: string;
  meshName: string;
  triangleCount: number;
  vertexCount: number;
  hasMeshUVs: boolean;
  unitToCm: number;
  unitToMeters: number;
  unitLabel: 'm' | 'cm';
  forwardSignZ: 1 | -1;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  cranCenter: [number, number, number];
  cranRadii: [number, number, number];
  landmarks: HeadAnatomicalLandmarks;
  /** Raw `LOD0` index buffer (`triangleCount * 3`) */
  indices: Uint32Array;
  /** Dual-32-bit FNV-1a hex signature over `triangleCount` + `indices` */
  indexBufferHash: string;
  /** Dual-32-bit FNV-1a hex signature over welded triangle-edge adjacency */
  edgeAdjacencyHash: string;
  /** Canonical un-skipped triangle table (`triangles.length === triangleCount`) */
  triangles: TargetHeadTriangle[];
  /** Closest-point query over valid scalp/nape/temple anchorable skin triangles (excludes inner eye/mouth cavities & protruding ear cartilage) */
  queryAnchorableScalpPoint: (
    x: number,
    y: number,
    z: number,
    out: TargetSurfaceHit,
    prefDirX?: number,
    prefDirY?: number,
    prefDirZ?: number,
    minNormalDot?: number
  ) => boolean;
  /** Closest-point query over all outward exterior head skin triangles (for facial hair & full-head queries) */
  queryNearestSkinPoint: (
    x: number,
    y: number,
    z: number,
    out: TargetSurfaceHit,
    prefDirX?: number,
    prefDirY?: number,
    prefDirZ?: number,
    minNormalDot?: number
  ) => boolean;
}

export function createDefaultReferenceOverlayAdjustment(): ReferenceOverlayAdjustment {
  return {
    scale: 1,
    offsetXMm: 0,
    offsetYMm: 0,
    offsetZMm: 0,
    pitchDeg: 0,
    yawDeg: 0,
    rollDeg: 0,
  };
}

export function sanitizeReferenceOverlayAdjustment(
  adj?: Partial<ReferenceOverlayAdjustment> | null
): ReferenceOverlayAdjustment {
  if (!adj) {
    return createDefaultReferenceOverlayAdjustment();
  }
  const num = (v: unknown, def: number, min: number, max: number): number => {
    const n = Number(v);
    return Number.isFinite(n) ? clamp(n, min, max) : def;
  };
  return {
    scale: num(adj.scale, 1, 0.4, 2.5),
    offsetXMm: num(adj.offsetXMm, 0, -250, 250),
    offsetYMm: num(adj.offsetYMm, 0, -250, 250),
    offsetZMm: num(adj.offsetZMm, 0, -250, 250),
    pitchDeg: num(adj.pitchDeg, 0, -45, 45),
    yawDeg: num(adj.yawDeg, 0, -45, 45),
    rollDeg: num(adj.rollDeg, 0, -45, 45),
  };
}

function hashIntSequenceFnv64Hex(values: ArrayLike<number>, seedTag = 0): string {
  let h1 = (0x811c9dc5 ^ seedTag) >>> 0;
  let h2 = (0x84222325 ^ (seedTag * 2654435761)) >>> 0;
  const len = values.length;
  h1 = Math.imul(h1 ^ (len & 0xffff), 0x01000193) >>> 0;
  h2 = Math.imul(h2 ^ ((len >>> 16) & 0xffff), 0x01000193) >>> 0;

  for (let i = 0; i < len; i++) {
    const v = values[i] | 0;
    const b0 = v & 0xff;
    const b1 = (v >>> 8) & 0xff;
    const b2 = (v >>> 16) & 0xff;
    const b3 = (v >>> 24) & 0xff;

    h1 = Math.imul(h1 ^ b0, 0x01000193) >>> 0;
    h1 = Math.imul(h1 ^ b1, 0x01000193) >>> 0;
    h1 = Math.imul(h1 ^ b2, 0x01000193) >>> 0;
    h1 = Math.imul(h1 ^ b3, 0x01000193) >>> 0;

    h2 = Math.imul(h2 ^ b3, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ b2, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ b1, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (b0 ^ (i & 0xff)), 0x01000193) >>> 0;
  }

  return (
    h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0')
  );
}

function computeWeldedEdgeAdjacencyHash(
  triangles: TargetHeadTriangle[],
  weldEps: number
): string {
  const triCount = triangles.length;
  const invEps = 1 / Math.max(1e-7, weldEps);
  const vertMap = new Map<string, number>();
  const triWeld = new Int32Array(triCount * 3);
  let nextVert = 0;

  const weldId = (x: number, y: number, z: number): number => {
    const key = `${Math.round(x * invEps)},${Math.round(y * invEps)},${Math.round(z * invEps)}`;
    let id = vertMap.get(key);
    if (id === undefined) {
      id = nextVert++;
      vertMap.set(key, id);
    }
    return id;
  };

  for (let t = 0; t < triCount; t++) {
    const tr = triangles[t];
    if (tr.area <= 1e-14) {
      triWeld[t * 3] = -1;
      triWeld[t * 3 + 1] = -1;
      triWeld[t * 3 + 2] = -1;
      continue;
    }
    triWeld[t * 3] = weldId(tr.ax, tr.ay, tr.az);
    triWeld[t * 3 + 1] = weldId(tr.bx, tr.by, tr.bz);
    triWeld[t * 3 + 2] = weldId(tr.cx, tr.cy, tr.cz);
  }

  // Map undirected welded edge `lo:hi` -> packed half-edges `(triIndex * 4 + cornerEdge)`
  const edgeToHalfEdges = new Map<string, number[]>();
  for (let t = 0; t < triCount; t++) {
    const v0 = triWeld[t * 3];
    if (v0 < 0) continue;
    const v1 = triWeld[t * 3 + 1];
    const v2 = triWeld[t * 3 + 2];
    const verts = [v0, v1, v2];
    for (let e = 0; e < 3; e++) {
      const a = verts[e];
      const b = verts[(e + 1) % 3];
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = `${lo}:${hi}`;
      const list = edgeToHalfEdges.get(key);
      const packed = t * 4 + e;
      if (list) list.push(packed);
      else edgeToHalfEdges.set(key, [packed]);
    }
  }

  const adjSignature = new Int32Array(triCount * 3);
  adjSignature.fill(-1);
  for (const list of edgeToHalfEdges.values()) {
    if (list.length === 2) {
      const h0 = list[0];
      const h1 = list[1];
      adjSignature[(h0 >>> 2) * 3 + (h0 & 3)] = h1;
      adjSignature[(h1 >>> 2) * 3 + (h1 & 3)] = h0;
    } else if (list.length > 2) {
      for (let i = 0; i < list.length; i++) {
        const h = list[i];
        adjSignature[(h >>> 2) * 3 + (h & 3)] = -2 - list.length;
      }
    }
  }

  return hashIntSequenceFnv64Hex(adjSignature, 0x4d483031);
}

interface PinnaSample {
  x: number;
  y: number;
  z: number;
  sideDist: number;
  area: number;
}

function computeStabilizedPinnaCentroid(
  candidates: PinnaSample[],
  maxSideDist: number,
  fallbackCenter: [number, number, number]
): [number, number, number] {
  if (candidates.length === 0 || maxSideDist <= 1e-6) {
    return fallbackCenter;
  }
  const minDist = maxSideDist * 0.895;
  const pinna = candidates.filter((c) => c.sideDist >= minDist);
  const active = pinna.length >= 3 ? pinna : candidates;

  let areaSum = 0;
  let ax = 0;
  let ay = 0;
  let az = 0;
  const xs: number[] = [];
  const ys: number[] = [];
  const zs: number[] = [];

  for (let i = 0; i < active.length; i++) {
    const c = active[i];
    const w = Math.max(1e-9, c.area);
    areaSum += w;
    ax += c.x * w;
    ay += c.y * w;
    az += c.z * w;
    xs.push(c.x);
    ys.push(c.y);
    zs.push(c.z);
  }

  if (areaSum <= 0) return fallbackCenter;
  ax /= areaSum;
  ay /= areaSum;
  az /= areaSum;

  xs.sort((a, b) => a - b);
  ys.sort((a, b) => a - b);
  zs.sort((a, b) => a - b);
  const sx = Float64Array.from(xs);
  const sy = Float64Array.from(ys);
  const sz = Float64Array.from(zs);

  // Blend 50% area-weighted centroid with 50% trimmed [5%..95%] bounding-box midpoint
  // so dense folded posterior helix tessellation never biases Z backward relative to simpler ear meshes
  const bx = 0.5 * (computeQuantileSorted(sx, 0.05) + computeQuantileSorted(sx, 0.95));
  const by = 0.5 * (computeQuantileSorted(sy, 0.05) + computeQuantileSorted(sy, 0.95));
  const bz = 0.5 * (computeQuantileSorted(sz, 0.05) + computeQuantileSorted(sz, 0.95));

  return [0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)];
}

/**
 * Extracts the canonical primary `LOD0` head skin mesh from a `.GLB` (`Object3D`)
 * WITHOUT skipping any triangle indices, computing both index-buffer and welded-adjacency
 * topology signatures, bilateral ear-centre + crown landmarks, and fast BVHs.
 */
export function extractCanonicalLod0HeadMesh(
  rawRoot: THREE.Object3D,
  name = 'metahuman-head.glb'
): CanonicalLod0HeadMesh {
  rawRoot.updateMatrixWorld(true);

  const ACCESSORY_NAME_RE =
    /\b(eye|eyes|eyeball|cornea|sclera|iris|teeth|tooth|gum|gums|tongue|saliva|lacrimal|caruncle|eyelash|lashes|eyebrow|brows|cartilage)\b/i;
  const HEAD_SKIN_NAME_RE = /\b(head|face|skin|lod0|body|metahuman)\b/i;

  interface CandidateMeshEntry {
    mesh: THREE.Mesh;
    triCount: number;
    isAccessory: boolean;
    score: number;
  }

  const candidates: CandidateMeshEntry[] = [];
  rawRoot.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh) || !obj.geometry) return;
    const geo = obj.geometry as THREE.BufferGeometry;
    const pos = geo.getAttribute('position');
    if (!pos || pos.count < 3) return;
    const index = geo.getIndex();
    const triCount = index
      ? Math.floor(index.count / 3)
      : Math.floor(pos.count / 3);
    if (triCount <= 0) return;
    const fullLabel = `${obj.name || ''} ${obj.parent?.name || ''}`;
    const isAccessory = ACCESSORY_NAME_RE.test(fullLabel);
    const isHeadNamed = HEAD_SKIN_NAME_RE.test(fullLabel);
    const score = triCount * (isHeadNamed ? 1.5 : 1.0) * (isAccessory ? 0.05 : 1.0);
    candidates.push({ mesh: obj, triCount, isAccessory, score });
  });

  if (candidates.length === 0) {
    throw new Error(
      `Mesh "${name}" contains no valid LOD0 triangle geometry.`
    );
  }

  const nonAccessory = candidates.filter((c) => !c.isAccessory);
  const pool = nonAccessory.length > 0 ? nonAccessory : candidates;
  pool.sort((a, b) => b.score - a.score);
  const chosen = pool[0].mesh;

  const geo = chosen.geometry as THREE.BufferGeometry;
  const pos = geo.getAttribute('position') as
    | THREE.BufferAttribute
    | THREE.InterleavedBufferAttribute;
  const uvAttr = geo.getAttribute('uv') as
    | THREE.BufferAttribute
    | THREE.InterleavedBufferAttribute
    | undefined;
  const hasMeshUVs = Boolean(uvAttr && uvAttr.itemSize >= 2);
  const index = geo.getIndex();
  const triCount = index
    ? Math.floor(index.count / 3)
    : Math.floor(pos.count / 3);
  const vertexCount = pos.count;
  const matWorld = chosen.matrixWorld;

  const indices = new Uint32Array(triCount * 3);
  const triangles: TargetHeadTriangle[] = new Array(triCount);

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const faceN = new THREE.Vector3();

  for (let t = 0; t < triCount; t++) {
    const i0 = index ? index.getX(t * 3) : t * 3;
    const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;

    indices[t * 3] = i0;
    indices[t * 3 + 1] = i1;
    indices[t * 3 + 2] = i2;

    vA.fromBufferAttribute(pos, i0).applyMatrix4(matWorld);
    vB.fromBufferAttribute(pos, i1).applyMatrix4(matWorld);
    vC.fromBufferAttribute(pos, i2).applyMatrix4(matWorld);

    e1.subVectors(vB, vA);
    e2.subVectors(vC, vA);
    faceN.crossVectors(e1, e2);
    const twiceArea = faceN.length();
    if (twiceArea > 1e-14) {
      faceN.multiplyScalar(1 / twiceArea);
    } else {
      faceN.set(0, 1, 0);
    }

    if (twiceArea > 1e-14) {
      if (vA.x < minX) minX = vA.x;
      if (vB.x < minX) minX = vB.x;
      if (vC.x < minX) minX = vC.x;
      if (vA.x > maxX) maxX = vA.x;
      if (vB.x > maxX) maxX = vB.x;
      if (vC.x > maxX) maxX = vC.x;

      if (vA.y < minY) minY = vA.y;
      if (vB.y < minY) minY = vB.y;
      if (vC.y < minY) minY = vC.y;
      if (vA.y > maxY) maxY = vA.y;
      if (vB.y > maxY) maxY = vB.y;
      if (vC.y > maxY) maxY = vC.y;

      if (vA.z < minZ) minZ = vA.z;
      if (vB.z < minZ) minZ = vB.z;
      if (vC.z < minZ) minZ = vC.z;
      if (vA.z > maxZ) maxZ = vA.z;
      if (vB.z > maxZ) maxZ = vB.z;
      if (vC.z > maxZ) maxZ = vC.z;
    }

    const ua = uvAttr ? uvAttr.getX(i0) : 0.5;
    const va = uvAttr ? uvAttr.getY(i0) : 0.5;
    const ub = uvAttr ? uvAttr.getX(i1) : 0.5;
    const vb = uvAttr ? uvAttr.getY(i1) : 0.5;
    const uc = uvAttr ? uvAttr.getX(i2) : 0.5;
    const vc = uvAttr ? uvAttr.getY(i2) : 0.5;

    triangles[t] = {
      ax: vA.x,
      ay: vA.y,
      az: vA.z,
      bx: vB.x,
      by: vB.y,
      bz: vB.z,
      cx: vC.x,
      cy: vC.y,
      cz: vC.z,
      px: (vA.x + vB.x + vC.x) / 3,
      py: (vA.y + vB.y + vC.y) / 3,
      pz: (vA.z + vB.z + vC.z) / 3,
      nx: faceN.x,
      ny: faceN.y,
      nz: faceN.z,
      vnAx: faceN.x,
      vnAy: faceN.y,
      vnAz: faceN.z,
      vnBx: faceN.x,
      vnBy: faceN.y,
      vnBz: faceN.z,
      vnCx: faceN.x,
      vnCy: faceN.y,
      vnCz: faceN.z,
      enABx: faceN.x,
      enABy: faceN.y,
      enABz: faceN.z,
      enBCx: faceN.x,
      enBCy: faceN.y,
      enBCz: faceN.z,
      enCAx: faceN.x,
      enCAy: faceN.y,
      enCAz: faceN.z,
      ua: Number.isFinite(ua) ? ua : 0.5,
      va: Number.isFinite(va) ? va : 0.5,
      ub: Number.isFinite(ub) ? ub : 0.5,
      vb: Number.isFinite(vb) ? vb : 0.5,
      uc: Number.isFinite(uc) ? uc : 0.5,
      vc: Number.isFinite(vc) ? vc : 0.5,
      area: twiceArea > 1e-14 ? twiceArea * 0.5 : 0,
      isScalp: false,
    };
  }

  if (!Number.isFinite(minX)) {
    throw new Error(`Mesh "${name}" contains only degenerate zero-area triangles.`);
  }

  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const spanZ = maxZ - minZ;

  const isFullBodyAspect = spanY > Math.max(spanX, spanZ) * 2.05;
  const roughCrownFloorY = isFullBodyAspect
    ? maxY - spanY * 0.13
    : maxY - Math.min(spanY * 0.58, Math.max(spanX, spanZ) * 0.85);

  let domeMinX = Infinity;
  let domeMaxX = -Infinity;
  let domeMinZ = Infinity;
  let domeMaxZ = -Infinity;
  for (let i = 0; i < triCount; i++) {
    const t = triangles[i];
    if (t.area <= 0 || t.py < roughCrownFloorY) continue;
    if (t.px < domeMinX) domeMinX = t.px;
    if (t.px > domeMaxX) domeMaxX = t.px;
    if (t.pz < domeMinZ) domeMinZ = t.pz;
    if (t.pz > domeMaxZ) domeMaxZ = t.pz;
  }
  if (!Number.isFinite(domeMinX)) {
    domeMinX = minX;
    domeMaxX = maxX;
    domeMinZ = minZ;
    domeMaxZ = maxZ;
  }

  const headHorizSpan = Math.max(domeMaxX - domeMinX, domeMaxZ - domeMinZ, 1e-4);
  const isCentimeters = headHorizSpan > 2.5;
  const unitToCm = isCentimeters ? 1.0 : 100.0;
  const unitToMeters = isCentimeters ? 0.01 : 1.0;
  const unitLabel: 'm' | 'cm' = isCentimeters ? 'cm' : 'm';

  const vaultFloorY = maxY - Math.min(spanY * 0.42, 9.0 / unitToCm);
  const vaultCeilY = maxY - Math.min(spanY * 0.06, 1.2 / unitToCm);
  const vaultXs: number[] = [];
  const vaultZs: number[] = [];
  for (let i = 0; i < triCount; i++) {
    const t = triangles[i];
    if (t.area <= 0 || t.py < vaultFloorY || t.py > vaultCeilY) continue;
    vaultXs.push(t.ax, t.bx, t.cx);
    vaultZs.push(t.az, t.bz, t.cz);
  }

  let cranCx: number;
  let cranCz: number;
  let cranRx: number;
  let cranRz: number;
  if (vaultXs.length >= 24) {
    vaultXs.sort((a, b) => a - b);
    vaultZs.sort((a, b) => a - b);
    const sx = Float64Array.from(vaultXs);
    const sz = Float64Array.from(vaultZs);
    const vMinX = computeQuantileSorted(sx, 0.005);
    const vMaxX = computeQuantileSorted(sx, 0.995);
    const vMinZ = computeQuantileSorted(sz, 0.005);
    const vMaxZ = computeQuantileSorted(sz, 0.995);
    cranCx = 0.5 * (vMinX + vMaxX);
    cranCz = 0.5 * (vMinZ + vMaxZ);
    cranRx = Math.max(4.5 / unitToCm, 0.5 * (vMaxX - vMinX) * 1.02);
    cranRz = Math.max(5.0 / unitToCm, 0.5 * (vMaxZ - vMinZ) * 1.02);
  } else {
    cranCx = 0.5 * (domeMinX + domeMaxX);
    cranCz = 0.5 * (domeMinZ + domeMaxZ);
    cranRx = Math.max(4.5 / unitToCm, 0.5 * (domeMaxX - domeMinX));
    cranRz = Math.max(5.0 / unitToCm, 0.5 * (domeMaxZ - domeMinZ));
  }
  const cranRy = Math.max(4.8 / unitToCm, 0.535 * (cranRx + cranRz));
  const cranCy = maxY - cranRy;

  populateAngleWeightedPseudonormals(
    triangles,
    0.002 / unitToCm,
    cranCx,
    cranCy,
    cranCz
  );

  // Detect anterior facial nose direction (+Z vs -Z)
  const midFaceTopY = cranCy - cranRy * 0.05;
  const midFaceBotY = cranCy - cranRy * 1.05;
  let maxMidPosZ = 0;
  let maxMidNegZ = 0;
  for (let i = 0; i < triCount; i++) {
    const t = triangles[i];
    if (t.area <= 0 || t.py > midFaceTopY || t.py < midFaceBotY) continue;
    if (Math.abs(t.px - cranCx) > cranRx * 0.36) continue;
    const dz = t.pz - cranCz;
    if (dz > maxMidPosZ) maxMidPosZ = dz;
    if (-dz > maxMidNegZ) maxMidNegZ = -dz;
  }
  const forwardSignZ: 1 | -1 = maxMidNegZ > maxMidPosZ * 1.12 ? -1 : 1;

  if (!hasMeshUVs) {
    for (let i = 0; i < triCount; i++) {
      const t = triangles[i];
      const writeCorner = (vx: number, vy: number, vz: number): [number, number] => {
        const dx = vx - cranCx;
        const dy = vy - cranCy;
        const dz = (vz - cranCz) * forwardSignZ;
        const r = Math.hypot(dx, dy, dz) || 1;
        const u = 0.5 + Math.atan2(dx * forwardSignZ, dz) / (Math.PI * 2);
        const v = 0.5 + Math.asin(clamp(dy / r, -1, 1)) / Math.PI;
        return [u, v];
      };
      [t.ua, t.va] = writeCorner(t.ax, t.ay, t.az);
      [t.ub, t.vb] = writeCorner(t.bx, t.by, t.bz);
      [t.uc, t.vc] = writeCorner(t.cx, t.cy, t.cz);
    }
  }

  // Detect bilateral Left & Right Ear Pinna Centres (`charLeftSign = forwardSignZ` so +X is char-left when +Z forward)
  const charLeftSign = forwardSignZ;
  const leftEarSamples: PinnaSample[] = [];
  const rightEarSamples: PinnaSample[] = [];
  const leftDists: number[] = [];
  const rightDists: number[] = [];
  const crownYs: number[] = [];

  for (let i = 0; i < triCount; i++) {
    const t = triangles[i];
    if (t.area <= 0) continue;
    const qy = (t.py - cranCy) / cranRy;
    const qzFwd = ((t.pz - cranCz) / cranRz) * forwardSignZ;
    const signedCharLeft = (t.px - cranCx) * charLeftSign;
    const absDx = Math.abs(signedCharLeft);

    if (
      qy >= -0.58 &&
      qy <= 0.16 &&
      qzFwd >= -0.44 &&
      qzFwd <= 0.24 &&
      absDx >= cranRx * 0.75
    ) {
      if (signedCharLeft >= 0) {
        leftEarSamples.push({
          x: t.px,
          y: t.py,
          z: t.pz,
          sideDist: absDx,
          area: t.area,
        });
        leftDists.push(absDx);
      } else {
        rightEarSamples.push({
          x: t.px,
          y: t.py,
          z: t.pz,
          sideDist: absDx,
          area: t.area,
        });
        rightDists.push(absDx);
      }
    }

    if (
      absDx <= cranRx * 0.45 &&
      Math.abs(t.pz - cranCz) <= cranRz * 0.55 &&
      t.py >= cranCy + cranRy * 0.4
    ) {
      crownYs.push(t.ay, t.by, t.cy);
    }
  }

  leftDists.sort((a, b) => a - b);
  rightDists.sort((a, b) => a - b);
  const maxLeftDist =
    leftDists.length > 0
      ? computeQuantileSorted(Float64Array.from(leftDists), 0.995)
      : cranRx * 1.02;
  const maxRightDist =
    rightDists.length > 0
      ? computeQuantileSorted(Float64Array.from(rightDists), 0.995)
      : cranRx * 1.02;

  const fallbackLeftEar: [number, number, number] = [
    cranCx + charLeftSign * cranRx * 1.01,
    cranCy - cranRy * 0.22,
    cranCz - forwardSignZ * cranRz * 0.08,
  ];
  const fallbackRightEar: [number, number, number] = [
    cranCx - charLeftSign * cranRx * 1.01,
    cranCy - cranRy * 0.22,
    cranCz - forwardSignZ * cranRz * 0.08,
  ];

  const leftEarCenter = computeStabilizedPinnaCentroid(
    leftEarSamples,
    maxLeftDist,
    fallbackLeftEar
  );
  const rightEarCenter = computeStabilizedPinnaCentroid(
    rightEarSamples,
    maxRightDist,
    fallbackRightEar
  );
  const earMidpoint: [number, number, number] = [
    0.5 * (leftEarCenter[0] + rightEarCenter[0]),
    0.5 * (leftEarCenter[1] + rightEarCenter[1]),
    0.5 * (leftEarCenter[2] + rightEarCenter[2]),
  ];
  const earSpan = Math.max(
    1e-4,
    Math.hypot(
      leftEarCenter[0] - rightEarCenter[0],
      leftEarCenter[1] - rightEarCenter[1],
      leftEarCenter[2] - rightEarCenter[2]
    )
  );

  crownYs.sort((a, b) => a - b);
  const crownTopY =
    crownYs.length > 0
      ? computeQuantileSorted(Float64Array.from(crownYs), 0.996)
      : maxY;
  const crownApex: [number, number, number] = [
    earMidpoint[0],
    crownTopY,
    cranCz,
  ];
  const earToCrownHeight = Math.max(1e-4, crownApex[1] - earMidpoint[1]);

  const landmarks: HeadAnatomicalLandmarks = {
    leftEarCenter,
    rightEarCenter,
    earMidpoint,
    crownApex,
    earSpan,
    earToCrownHeight,
    forwardSignZ,
    unitToCm,
  };

  // Build BVH sets:
  // 1) `anchorableScalpIndices`: full exterior cranial dome, lateral temples, pre-auricular sideburns,
  //    AND full posterior occiput + lower nape (`qy >= -1.30`, zero premature nape cutoff!),
  //    excluding ONLY internal eye/mouth/nostril cavities, protruding ear pinna cartilage, and lower central face.
  // 2) `exteriorSkinIndices`: all non-degenerate exterior head triangles (for facial hair & full-head queries).
  const anchorableList: number[] = [];
  const exteriorList: number[] = [];

  const earAbsQx =
    0.5 *
    (Math.abs(leftEarCenter[0] - cranCx) + Math.abs(rightEarCenter[0] - cranCx)) /
    cranRx;
  const earQy = (earMidpoint[1] - cranCy) / cranRy;
  const earQzFwd = ((earMidpoint[2] - cranCz) / cranRz) * forwardSignZ;

  for (let i = 0; i < triCount; i++) {
    const t = triangles[i];
    if (t.area <= 0) continue;
    exteriorList.push(i);

    const qx = (t.px - cranCx) / cranRx;
    const absQx = Math.abs(qx);
    const qy = (t.py - cranCy) / cranRy;
    const qzRaw = (t.pz - cranCz) / cranRz;
    const qzFwd = qzRaw * forwardSignZ;
    const qRad = Math.hypot(qx, qy, qzFwd) || 1;

    // Allow full posterior nape/neck down to qy = -1.30; exclude lower chest/torso if full-body GLB
    if (qy < -1.3 || qRad > 1.55) continue;

    // Outward normal check rejects inward-facing eye sockets, inner mouth cavity, and inner ear canal
    const radialDot = (t.nx * qx + t.ny * qy + t.nz * qzRaw) / qRad;
    if (radialDot < 0.14 && qy > -0.65) continue;

    // Exclude protruding ear pinna cartilage so adjacent temple/sideburn/post-auricular roots anchor to skull skin, not ear helix
    const earEllip = Math.hypot(
      (absQx - earAbsQx) / 0.165,
      (qy - earQy) / 0.26,
      (qzFwd - earQzFwd) / 0.158
    );
    if (earEllip < 0.96) continue;

    // Exclude central facial mask below supra-orbital brow (eyes, nose, lips, chin) for scalp group 0
    if (qzFwd > 0.36 && qy < 0.16 && absQx < 0.64) continue;

    anchorableList.push(i);
  }

  const finalAnchorable =
    anchorableList.length >= 16 ? anchorableList : exteriorList;

  const anchorableBVH = new TargetTriangleBVH(
    triangles,
    new Uint32Array(finalAnchorable)
  );
  const exteriorBVH = new TargetTriangleBVH(
    triangles,
    new Uint32Array(exteriorList)
  );

  const indexBufferHash = hashIntSequenceFnv64Hex(indices, 0x4c4f4430);
  const edgeAdjacencyHash = computeWeldedEdgeAdjacencyHash(
    triangles,
    0.002 / unitToCm
  );

  return {
    name,
    meshName: chosen.name || 'LOD0',
    triangleCount: triCount,
    vertexCount,
    hasMeshUVs,
    unitToCm,
    unitToMeters,
    unitLabel,
    forwardSignZ,
    boundsMin: [minX, minY, minZ],
    boundsMax: [maxX, maxY, maxZ],
    cranCenter: [cranCx, cranCy, cranCz],
    cranRadii: [cranRx, cranRy, cranRz],
    landmarks,
    indices,
    indexBufferHash,
    edgeAdjacencyHash,
    triangles,
    queryAnchorableScalpPoint: (
      x,
      y,
      z,
      out,
      prefDirX = 0,
      prefDirY = 0,
      prefDirZ = 0,
      minNormalDot = -2
    ) =>
      anchorableBVH.queryClosest(
        x,
        y,
        z,
        Infinity,
        out,
        prefDirX,
        prefDirY,
        prefDirZ,
        minNormalDot
      ),
    queryNearestSkinPoint: (
      x,
      y,
      z,
      out,
      prefDirX = 0,
      prefDirY = 0,
      prefDirZ = 0,
      minNormalDot = -2
    ) =>
      exteriorBVH.queryClosest(
        x,
        y,
        z,
        Infinity,
        out,
        prefDirX,
        prefDirY,
        prefDirZ,
        minNormalDot
      ),
  };
}

/**
 * Measures anatomical Left Ear Centre, Right Ear Centre, and Inner Dermal Skull Crown
 * on the normalized Source Mannequin (`AnalyzedSurface` + `SegmentedHairVolume`) using the
 * exact same stabilized pinna-centroid metric as `extractCanonicalLod0HeadMesh`.
 */
export function detectSourceMannequinLandmarks(
  surface: AnalyzedSurface,
  volume?: SegmentedHairVolume | null
): HeadAnatomicalLandmarks {
  const samples = surface.samples;
  const totalTris = surface.totalTriangles;
  const sem = volume?.semantics ?? null;

  const faceUnit = sem ? Math.max(0.16, sem.faceUnit) : 0.42;
  const unitToCm = (0.074 / faceUnit) * 100;
  const noseX = sem ? sem.noseTip[0] : surface.center.x;
  const noseZ = sem ? sem.noseTip[2] : surface.boundsMax.z;
  const cranCx = sem ? sem.craniumCenter[0] : surface.center.x;
  const cranCy = sem ? sem.craniumCenter[1] : surface.center.y + 0.25;
  const cranCz = sem ? sem.craniumCenter[2] : surface.center.z;
  const cranRx = sem ? Math.max(0.06, sem.craniumRadii[0]) : 0.22;
  const cranRy = sem ? Math.max(0.06, sem.craniumRadii[1]) : 0.25;
  const cranRz = sem ? Math.max(0.06, sem.craniumRadii[2]) : 0.24;

  const earMinY = sem
    ? sem.mouthCleftY - faceUnit * 0.1
    : cranCy - cranRy * 0.58;
  const earMaxY = sem ? sem.browY + faceUnit * 0.18 : cranCy + cranRy * 0.16;
  const earMinZ = cranCz - cranRz * 0.56;
  const earMaxZ = sem ? noseZ - faceUnit * 0.38 : cranCz + cranRz * 0.24;

  const leftEarSamples: PinnaSample[] = [];
  const rightEarSamples: PinnaSample[] = [];
  const leftDists: number[] = [];
  const rightDists: number[] = [];

  const zoneIds = volume?.triangleZoneIds ?? null;
  const dermalMask = volume?.dermalUnderlayerMask ?? null;
  const hasChroma = surface.hasChromaKeyMask;

  for (let t = 0; t < totalTris; t++) {
    const s = samples[t];
    if (s.area <= 1e-9) continue;

    const isBareSkin = zoneIds
      ? zoneIds[t] === -1 ||
        zoneIds[t] === 3 ||
        (dermalMask !== null && dermalMask[t] === 1)
      : hasChroma
        ? s.greenScore >= 0.28
        : true;
    if (!isBareSkin) continue;

    if (s.py < earMinY || s.py > earMaxY || s.pz < earMinZ || s.pz > earMaxZ) {
      continue;
    }

    const dxSigned = s.px - noseX; // +X is character Left in Three.js (+Z forward)
    const absDx = Math.abs(dxSigned);
    if (absDx < cranRx * 0.68) continue;

    if (dxSigned >= 0) {
      leftEarSamples.push({
        x: s.px,
        y: s.py,
        z: s.pz,
        sideDist: absDx,
        area: s.area,
      });
      leftDists.push(absDx);
    } else {
      rightEarSamples.push({
        x: s.px,
        y: s.py,
        z: s.pz,
        sideDist: absDx,
        area: s.area,
      });
      rightDists.push(absDx);
    }
  }

  const semEarAbsX = sem ? sem.earCenter[0] : cranRx * 0.96;
  const semEarY = sem ? sem.earCenter[1] : cranCy - cranRy * 0.2;
  const semEarZ = sem ? sem.earCenter[2] : cranCz - cranRz * 0.08;

  const fallbackLeft: [number, number, number] = [
    noseX + semEarAbsX,
    semEarY,
    semEarZ,
  ];
  const fallbackRight: [number, number, number] = [
    noseX - semEarAbsX,
    semEarY,
    semEarZ,
  ];

  leftDists.sort((a, b) => a - b);
  rightDists.sort((a, b) => a - b);
  const maxLeft =
    leftDists.length > 0
      ? computeQuantileSorted(Float64Array.from(leftDists), 0.995)
      : semEarAbsX;
  const maxRight =
    rightDists.length > 0
      ? computeQuantileSorted(Float64Array.from(rightDists), 0.995)
      : semEarAbsX;

  let leftEarCenter = computeStabilizedPinnaCentroid(
    leftEarSamples,
    maxLeft,
    fallbackLeft
  );
  let rightEarCenter = computeStabilizedPinnaCentroid(
    rightEarSamples,
    maxRight,
    fallbackRight
  );

  // If one ear is occluded by draped hair while the opposite ear is cleanly exposed, mirror across noseX
  if (leftEarSamples.length >= 6 && rightEarSamples.length < 4) {
    rightEarCenter = [
      2 * noseX - leftEarCenter[0],
      leftEarCenter[1],
      leftEarCenter[2],
    ];
  } else if (rightEarSamples.length >= 6 && leftEarSamples.length < 4) {
    leftEarCenter = [
      2 * noseX - rightEarCenter[0],
      rightEarCenter[1],
      rightEarCenter[2],
    ];
  }

  const earMidpoint: [number, number, number] = [
    0.5 * (leftEarCenter[0] + rightEarCenter[0]),
    0.5 * (leftEarCenter[1] + rightEarCenter[1]),
    0.5 * (leftEarCenter[2] + rightEarCenter[2]),
  ];
  const earSpan = Math.max(
    1e-4,
    Math.hypot(
      leftEarCenter[0] - rightEarCenter[0],
      leftEarCenter[1] - rightEarCenter[1],
      leftEarCenter[2] - rightEarCenter[2]
    )
  );

  // Estimate inner dermal skull crown (underneath tall pompadour/sculpted hair!)
  const anthropometricCrownY = earMidpoint[1] + 0.785 * earSpan;
  let crownTopY = anthropometricCrownY;

  if (volume && volume.inferredRootPositions.length >= 9) {
    const roots = volume.inferredRootPositions;
    const grp = volume.sampleGroupIds;
    const crownInferredYs: number[] = [];
    const capRadius = earSpan * 0.36;
    for (let i = 0; i < grp.length; i++) {
      if (grp[i] !== 0) continue;
      const rx = roots[i * 3];
      const ry = roots[i * 3 + 1];
      const rz = roots[i * 3 + 2];
      if (
        ry > earMidpoint[1] + earSpan * 0.32 &&
        Math.hypot(rx - earMidpoint[0], rz - earMidpoint[2]) <= capRadius
      ) {
        crownInferredYs.push(ry);
      }
    }
    if (crownInferredYs.length >= 8) {
      crownInferredYs.sort((a, b) => a - b);
      // Lower 32nd-percentile of inferred crown origins tracks the inner dermal skull cap beneath thick hair locks
      const dermalCapY = computeQuantileSorted(
        Float64Array.from(crownInferredYs),
        0.32
      );
      crownTopY = 0.52 * dermalCapY + 0.48 * anthropometricCrownY;
    } else {
      crownTopY = 0.5 * (cranCy + cranRy) + 0.5 * anthropometricCrownY;
    }
  } else {
    crownTopY = Math.min(surface.boundsMax.y, anthropometricCrownY);
  }

  const minCrownY = sem
    ? Math.max(sem.foreheadHairlineY + faceUnit * 0.16, earMidpoint[1] + earSpan * 0.55)
    : earMidpoint[1] + earSpan * 0.55;
  crownTopY = clamp(
    crownTopY,
    minCrownY,
    Math.max(minCrownY, surface.boundsMax.y - 0.002)
  );

  const crownApex: [number, number, number] = [
    earMidpoint[0],
    crownTopY,
    cranCz,
  ];
  const earToCrownHeight = Math.max(1e-4, crownApex[1] - earMidpoint[1]);

  return {
    leftEarCenter,
    rightEarCenter,
    earMidpoint,
    crownApex,
    earSpan,
    earToCrownHeight,
    forwardSignZ: 1,
    unitToCm,
  };
}

function buildHeadOrthonormalFrame(landmarks: HeadAnatomicalLandmarks): {
  ex: [number, number, number];
  ey: [number, number, number];
  ez: [number, number, number];
} {
  // eX points from character's Right ear to character's Left ear
  let xx = landmarks.leftEarCenter[0] - landmarks.rightEarCenter[0];
  let xy = landmarks.leftEarCenter[1] - landmarks.rightEarCenter[1];
  let xz = landmarks.leftEarCenter[2] - landmarks.rightEarCenter[2];
  const xLen = Math.hypot(xx, xy, xz);
  if (xLen > 1e-6) {
    xx /= xLen;
    xy /= xLen;
    xz /= xLen;
  } else {
    xx = landmarks.forwardSignZ;
    xy = 0;
    xz = 0;
  }

  // eY is world Up (0, 1, 0) orthogonalized against inter-aural axis eX (immune to crown Z jitter!)
  let yx = -xy * xx;
  let yy = 1 - xy * xy;
  let yz = -xy * xz;
  const yLen = Math.hypot(yx, yy, yz);
  if (yLen > 1e-6) {
    yx /= yLen;
    yy /= yLen;
    yz /= yLen;
  } else {
    yx = 0;
    yy = 1;
    yz = 0;
  }

  // eZ = eX x eY (character Forward, ensuring det([eX, eY, eZ]) === +1)
  const zx = xy * yz - xz * yy;
  const zy = xz * yx - xx * yz;
  const zz = xx * yy - xy * yx;

  return {
    ex: [xx, xy, xz],
    ey: [yx, yy, yz],
    ez: [zx, zy, zz],
  };
}

function computeFrameRotationMat9(
  fromLandmarks: HeadAnatomicalLandmarks,
  toLandmarks: HeadAnatomicalLandmarks
): [number, number, number, number, number, number, number, number, number] {
  const f = buildHeadOrthonormalFrame(fromLandmarks);
  const t = buildHeadOrthonormalFrame(toLandmarks);

  // R = [t.ex, t.ey, t.ez] * [f.ex, f.ey, f.ez]^T
  return [
    t.ex[0] * f.ex[0] + t.ey[0] * f.ey[0] + t.ez[0] * f.ez[0],
    t.ex[0] * f.ex[1] + t.ey[0] * f.ey[1] + t.ez[0] * f.ez[1],
    t.ex[0] * f.ex[2] + t.ey[0] * f.ey[2] + t.ez[0] * f.ez[2],

    t.ex[1] * f.ex[0] + t.ey[1] * f.ey[0] + t.ez[1] * f.ez[0],
    t.ex[1] * f.ex[1] + t.ey[1] * f.ey[1] + t.ez[1] * f.ez[1],
    t.ex[1] * f.ex[2] + t.ey[1] * f.ey[2] + t.ez[1] * f.ez[2],

    t.ex[2] * f.ex[0] + t.ey[2] * f.ey[0] + t.ez[2] * f.ez[0],
    t.ex[2] * f.ex[1] + t.ey[2] * f.ey[1] + t.ez[2] * f.ez[1],
    t.ex[2] * f.ex[2] + t.ey[2] * f.ey[2] + t.ez[2] * f.ez[2],
  ];
}

function multiplyMat9(
  a: readonly number[],
  b: readonly number[]
): [number, number, number, number, number, number, number, number, number] {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],

    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],

    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

function eulerAdjustMat9(
  pitchDeg: number,
  yawDeg: number,
  rollDeg: number
): [number, number, number, number, number, number, number, number, number] {
  const euler = new THREE.Euler(
    THREE.MathUtils.degToRad(pitchDeg),
    THREE.MathUtils.degToRad(yawDeg),
    THREE.MathUtils.degToRad(rollDeg),
    'YXZ'
  );
  const m4 = new THREE.Matrix4().makeRotationFromEuler(euler);
  const e = m4.elements;
  // Three.js Matrix4.elements is column-major
  return [e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]];
}

/**
 * Aligns a custom Reference `LOD0` head (`metahuman-head.glb`) onto the normalized SOURCE mannequin
 * using **bilateral ear centres and crown**, composed with interactive user overlay adjustments
 * (`scale`, `offsetXMm`, `offsetYMm`, `offsetZMm`, `pitchDeg`, `yawDeg`, `rollDeg`).
 */
export function computeReferenceToSourceAlignment(
  referenceMesh: CanonicalLod0HeadMesh,
  surface: AnalyzedSurface,
  volume?: SegmentedHairVolume | null,
  rawAdjustment?: Partial<ReferenceOverlayAdjustment> | null
): ReferenceToSourceAlignment {
  const adjustment = sanitizeReferenceOverlayAdjustment(rawAdjustment);
  const refLm = referenceMesh.landmarks;
  const srcLm = detectSourceMannequinLandmarks(surface, volume);

  const scaleEar = srcLm.earSpan / Math.max(1e-5, refLm.earSpan);
  const scaleCrown =
    srcLm.earToCrownHeight / Math.max(1e-5, refLm.earToCrownHeight);
  const autoRefToSrcScale = clamp(
    0.58 * scaleEar + 0.42 * scaleCrown,
    scaleEar * 0.76,
    scaleEar * 1.28
  );
  const refToSrcScale = autoRefToSrcScale * adjustment.scale;

  // 1.0 physical millimeter of the reference head expressed in normalized source units
  const sourceUnitsPerMm = autoRefToSrcScale * (0.1 / referenceMesh.unitToCm);

  const baseR = computeFrameRotationMat9(refLm, srcLm);
  const userR = eulerAdjustMat9(
    adjustment.pitchDeg,
    adjustment.yawDeg,
    adjustment.rollDeg
  );
  const refToSrcRotation = multiplyMat9(userR, baseR);

  // Align earMidpoint X/Z and split vertical residual between ear centres and crown apex
  const crownResidualY =
    srcLm.crownApex[1] -
    (srcLm.earMidpoint[1] + autoRefToSrcScale * refLm.earToCrownHeight);
  const pivotSrcX =
    srcLm.earMidpoint[0] + adjustment.offsetXMm * sourceUnitsPerMm;
  const pivotSrcY =
    srcLm.earMidpoint[1] +
    0.45 * crownResidualY +
    adjustment.offsetYMm * sourceUnitsPerMm;
  const pivotSrcZ =
    srcLm.earMidpoint[2] + adjustment.offsetZMm * sourceUnitsPerMm;

  const rx = refLm.earMidpoint[0];
  const ry = refLm.earMidpoint[1];
  const rz = refLm.earMidpoint[2];
  const rotEarX =
    refToSrcRotation[0] * rx +
    refToSrcRotation[1] * ry +
    refToSrcRotation[2] * rz;
  const rotEarY =
    refToSrcRotation[3] * rx +
    refToSrcRotation[4] * ry +
    refToSrcRotation[5] * rz;
  const rotEarZ =
    refToSrcRotation[6] * rx +
    refToSrcRotation[7] * ry +
    refToSrcRotation[8] * rz;

  const refToSrcTranslation: [number, number, number] = [
    pivotSrcX - refToSrcScale * rotEarX,
    pivotSrcY - refToSrcScale * rotEarY,
    pivotSrcZ - refToSrcScale * rotEarZ,
  ];

  return {
    refToSrcScale,
    autoRefToSrcScale,
    refToSrcRotation,
    refToSrcTranslation,
    sourceUnitsPerMm,
    referenceLandmarks: refLm,
    sourceLandmarks: srcLm,
    adjustment,
  };
}

/**
 * Maps a 3D point `X_src` from Source normalized Three.js space into Reference `LOD0` native space:
 * `X_ref = (1 / refToSrcScale) * R^T * (X_src - T)`.
 */
export function mapSourcePointToReferenceSpace(
  alignment: ReferenceToSourceAlignment,
  sx: number,
  sy: number,
  sz: number,
  out: Float64Array
): void {
  const invS = 1 / Math.max(1e-8, alignment.refToSrcScale);
  const dx = (sx - alignment.refToSrcTranslation[0]) * invS;
  const dy = (sy - alignment.refToSrcTranslation[1]) * invS;
  const dz = (sz - alignment.refToSrcTranslation[2]) * invS;
  const r = alignment.refToSrcRotation;
  // R^T * d
  out[0] = r[0] * dx + r[3] * dy + r[6] * dz;
  out[1] = r[1] * dx + r[4] * dy + r[7] * dz;
  out[2] = r[2] * dx + r[5] * dy + r[8] * dz;
}

/**
 * Maps a 3D point `X_ref` from Reference `LOD0` native space into Source normalized Three.js space:
 * `X_src = refToSrcScale * (R * X_ref) + T`.
 */
export function mapReferencePointToSourceSpace(
  alignment: ReferenceToSourceAlignment,
  rx: number,
  ry: number,
  rz: number
): [number, number, number] {
  const s = alignment.refToSrcScale;
  const r = alignment.refToSrcRotation;
  const t = alignment.refToSrcTranslation;
  return [
    s * (r[0] * rx + r[1] * ry + r[2] * rz) + t[0],
    s * (r[3] * rx + r[4] * ry + r[5] * rz) + t[1],
    s * (r[6] * rx + r[7] * ry + r[8] * rz) + t[2],
  ];
}

/**
 * Applies `ReferenceToSourceAlignment` (`X_src = s * R * X_ref + T`) directly to a Three.js `Object3D`
 * wrapping the untouched Reference `.GLB` scene so the 3D viewport overlay matches the mathematical
 * anchor projection bit-for-bit.
 */
export function applyReferenceAlignmentToObject3D(
  targetObject: THREE.Object3D,
  alignment: ReferenceToSourceAlignment
): void {
  const r = alignment.refToSrcRotation;
  const s = alignment.refToSrcScale;
  const t = alignment.refToSrcTranslation;
  const m = new THREE.Matrix4().set(
    r[0] * s,
    r[1] * s,
    r[2] * s,
    t[0],
    r[3] * s,
    r[4] * s,
    r[5] * s,
    t[1],
    r[6] * s,
    r[7] * s,
    r[8] * s,
    t[2],
    0,
    0,
    0,
    1
  );
  m.decompose(targetObject.position, targetObject.quaternion, targetObject.scale);
  targetObject.updateMatrixWorld(true);
}

/**
 * Projects every strand root `p = 0` of `cloud` onto the aligned Reference `LOD0` head mesh
 * and stores each root as `(LOD0 triangleIndex, barycentricWeights [wB, wC])` (`wA = 1 - wB - wC`).
 */
export function bakeReferenceLod0RootAnchors(
  cloud: TracedStrandCloud,
  referenceMesh: CanonicalLod0HeadMesh,
  alignment: ReferenceToSourceAlignment
): ReferenceRootAnchorSet {
  const N = cloud.strandCount;
  const P = cloud.pointsPerStrand;

  const triIndices = new Uint32Array(N);
  const baryUV = new Float32Array(N * 2);
  const refAnchorPositions = new Float32Array(N * 3);
  const refAnchorNormals = new Float32Array(N * 3);

  const refPt = new Float64Array(3);
  const hit: TargetSurfaceHit = {
    qx: 0,
    qy: 0,
    qz: 0,
    nx: 0,
    ny: 1,
    nz: 0,
    pnx: 0,
    pny: 1,
    pnz: 0,
    u: 0.5,
    v: 0.5,
    baryU: 0,
    baryV: 0,
    dist: 0,
    signedDist: 0,
    triIndex: 0,
  };

  const [cranCx, cranCy, cranCz] = referenceMesh.cranCenter;
  let anchoredScalpCount = 0;

  for (let s = 0; s < N; s++) {
    const gid = cloud.strandGroupIds[s] ?? 0;
    const isActive = !cloud.strandActive || cloud.strandActive[s] !== 0;
    const b = s * P * 3;
    mapSourcePointToReferenceSpace(
      alignment,
      cloud.positions[b],
      cloud.positions[b + 1],
      cloud.positions[b + 2],
      refPt
    );

    let outX = refPt[0] - cranCx;
    let outY = refPt[1] - cranCy;
    let outZ = refPt[2] - cranCz;
    const outLen = Math.hypot(outX, outY, outZ) || 1;
    outX /= outLen;
    outY /= outLen;
    outZ /= outLen;

    let okHit = false;
    if (gid === 0) {
      okHit = referenceMesh.queryAnchorableScalpPoint(
        refPt[0],
        refPt[1],
        refPt[2],
        hit,
        outX,
        outY,
        outZ,
        -0.12
      );
      if (!okHit) {
        okHit = referenceMesh.queryAnchorableScalpPoint(
          refPt[0],
          refPt[1],
          refPt[2],
          hit
        );
      }
      if (isActive && okHit) anchoredScalpCount++;
    } else {
      okHit = referenceMesh.queryNearestSkinPoint(
        refPt[0],
        refPt[1],
        refPt[2],
        hit,
        outX,
        outY,
        outZ,
        -0.2
      );
      if (!okHit) {
        okHit = referenceMesh.queryNearestSkinPoint(
          refPt[0],
          refPt[1],
          refPt[2],
          hit
        );
      }
    }

    const triIdx = okHit
      ? Math.min(referenceMesh.triangleCount - 1, Math.max(0, hit.triIndex))
      : 0;
    const wB = okHit ? clamp(hit.baryU ?? 0, 0, 1) : 0;
    const wC = okHit ? clamp(hit.baryV ?? 0, 0, Math.max(0, 1 - wB)) : 0;
    const wA = Math.max(0, 1 - wB - wC);

    const tr = referenceMesh.triangles[triIdx];
    const qx = wA * tr.ax + wB * tr.bx + wC * tr.cx;
    const qy = wA * tr.ay + wB * tr.by + wC * tr.cy;
    const qz = wA * tr.az + wB * tr.bz + wC * tr.cz;

    let nx = wA * tr.vnAx + wB * tr.vnBx + wC * tr.vnCx;
    let ny = wA * tr.vnAy + wB * tr.vnBy + wC * tr.vnCy;
    let nz = wA * tr.vnAz + wB * tr.vnBz + wC * tr.vnCz;
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-8) {
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;
    } else {
      nx = tr.nx;
      ny = tr.ny;
      nz = tr.nz;
    }

    triIndices[s] = triIdx;
    baryUV[s * 2] = wB;
    baryUV[s * 2 + 1] = wC;
    refAnchorPositions[s * 3] = qx;
    refAnchorPositions[s * 3 + 1] = qy;
    refAnchorPositions[s * 3 + 2] = qz;
    refAnchorNormals[s * 3] = nx;
    refAnchorNormals[s * 3 + 1] = ny;
    refAnchorNormals[s * 3 + 2] = nz;
  }

  return {
    referenceName: referenceMesh.name,
    referenceMeshName: referenceMesh.meshName,
    referenceTriangleCount: referenceMesh.triangleCount,
    referenceVertexCount: referenceMesh.vertexCount,
    referenceTopologyHash: referenceMesh.indexBufferHash,
    referenceEdgeAdjacencyHash: referenceMesh.edgeAdjacencyHash,
    referenceUnitToCm: referenceMesh.unitToCm,
    referenceLandmarks: referenceMesh.landmarks,
    alignment,
    strandCount: N,
    pointsPerStrand: P,
    triIndices,
    baryUV,
    refAnchorPositions,
    refAnchorNormals,
    anchoredScalpCount,
    createdAt: new Date().toISOString(),
  };
}

/**
 * Verifies whether a destination MetaHuman `.GLB` (`CanonicalLod0HeadMesh`) has compatible
 * `LOD0` triangle topology with a baked `ReferenceRootAnchorSet`.
 * Explicitly rejects any triangle-count or connectivity mismatch.
 */
export function verifyTargetHeadTopology(
  anchorSet: ReferenceRootAnchorSet | null | undefined,
  targetLod0: CanonicalLod0HeadMesh
): TopologyCompatibilityResult {
  if (!anchorSet) {
    return {
      compatible: false,
      matchedBy: 'none',
      reason: 'noAnchorSet',
      expectedTriangles: 0,
      actualTriangles: targetLod0.triangleCount,
      expectedTopologyHash: '',
      actualTopologyHash: targetLod0.indexBufferHash,
      expectedAdjacencyHash: '',
      actualAdjacencyHash: targetLod0.edgeAdjacencyHash,
      message:
        'Reference MetaHuman LOD0 root anchors have not been baked yet. Upload metahuman-head.glb first.',
    };
  }

  if (targetLod0.triangleCount !== anchorSet.referenceTriangleCount) {
    return {
      compatible: false,
      matchedBy: 'none',
      reason: 'triangleCountMismatch',
      expectedTriangles: anchorSet.referenceTriangleCount,
      actualTriangles: targetLod0.triangleCount,
      expectedTopologyHash: anchorSet.referenceTopologyHash,
      actualTopologyHash: targetLod0.indexBufferHash,
      expectedAdjacencyHash: anchorSet.referenceEdgeAdjacencyHash,
      actualAdjacencyHash: targetLod0.edgeAdjacencyHash,
      message: `Incompatible target topology: "${targetLod0.name}" has ${targetLod0.triangleCount.toLocaleString()} LOD0 triangles, expected ${anchorSet.referenceTriangleCount.toLocaleString()} matching "${anchorSet.referenceName}".`,
    };
  }

  const indexMatch =
    targetLod0.indexBufferHash === anchorSet.referenceTopologyHash;
  const adjacencyMatch =
    targetLod0.edgeAdjacencyHash === anchorSet.referenceEdgeAdjacencyHash;

  if (!indexMatch && !adjacencyMatch) {
    return {
      compatible: false,
      matchedBy: 'none',
      reason: 'topologyConnectivityMismatch',
      expectedTriangles: anchorSet.referenceTriangleCount,
      actualTriangles: targetLod0.triangleCount,
      expectedTopologyHash: anchorSet.referenceTopologyHash,
      actualTopologyHash: targetLod0.indexBufferHash,
      expectedAdjacencyHash: anchorSet.referenceEdgeAdjacencyHash,
      actualAdjacencyHash: targetLod0.edgeAdjacencyHash,
      message: `Incompatible target topology: "${targetLod0.name}" (${targetLod0.triangleCount.toLocaleString()} tris, hash ${targetLod0.indexBufferHash.slice(0, 8)}) does not match reference "${anchorSet.referenceName}" connectivity (${anchorSet.referenceTopologyHash.slice(0, 8)}).`,
    };
  }

  for (let i = 0; i < anchorSet.triIndices.length; i++) {
    if (anchorSet.triIndices[i] >= targetLod0.triangleCount) {
      return {
        compatible: false,
        matchedBy: 'none',
        reason: 'anchorIndexOutOfBounds',
        expectedTriangles: anchorSet.referenceTriangleCount,
        actualTriangles: targetLod0.triangleCount,
        expectedTopologyHash: anchorSet.referenceTopologyHash,
        actualTopologyHash: targetLod0.indexBufferHash,
        expectedAdjacencyHash: anchorSet.referenceEdgeAdjacencyHash,
        actualAdjacencyHash: targetLod0.edgeAdjacencyHash,
        message: `Anchor triangle index ${anchorSet.triIndices[i]} exceeds target triangle count ${targetLod0.triangleCount}.`,
      };
    }
  }

  return {
    compatible: true,
    matchedBy: indexMatch ? 'indexBuffer' : 'edgeAdjacency',
    reason: 'ok',
    expectedTriangles: anchorSet.referenceTriangleCount,
    actualTriangles: targetLod0.triangleCount,
    expectedTopologyHash: anchorSet.referenceTopologyHash,
    actualTopologyHash: targetLod0.indexBufferHash,
    expectedAdjacencyHash: anchorSet.referenceEdgeAdjacencyHash,
    actualAdjacencyHash: targetLod0.edgeAdjacencyHash,
    message: `Compatible MetaHuman LOD0 topology verified (${targetLod0.triangleCount.toLocaleString()} triangles).`,
  };
}

/**
 * Transfers an anchored `TracedStrandCloud` onto a topology-compatible MetaHuman Target `.GLB`:
 * 1. Verifies `LOD0` topology compatibility and throws `TargetTopologyMismatchError` on mismatch.
 * 2. Evaluates each root `p = 0` directly from `(triIndices[s], wA, wB, wC)` on the destination `LOD0` mesh
 *    (`0.00 mm` skin error, zero polar compression, faithful lower occipital nape edge, full lateral temples).
 * 3. Interpolates destination `FLOAT2` `groom_root_uv` strictly from the destination mesh's own UV buffer
 *    (`UVs differ despite identical index buffers`).
 * 4. Preserves outer 3D lock silhouette away from roots (`p = 1..P-1`) via rigid cranial frame transport,
 *    smooth root-to-core elevation ramp, root-localized surface normal blend, and exterior BVH skin clearance.
 */
export function transferAnchoredStrandsToTargetHead(
  cloud: TracedStrandCloud,
  anchorSet: ReferenceRootAnchorSet,
  targetHead: TargetHeadSurface,
  options: {
    exportTransform?: Partial<GroomExportTransform> | null;
    targetImportFrame?: TargetImportFrame;
  } = {}
): FittedTargetGroom {
  const targetLod0 = targetHead.canonicalLod0;
  const compat = verifyTargetHeadTopology(anchorSet, targetLod0);
  if (!compat.compatible) {
    throw new TargetTopologyMismatchError(compat);
  }

  const N = cloud.strandCount;
  const P = cloud.pointsPerStrand;
  if (anchorSet.strandCount !== N) {
    throw new Error(
      `Reference anchor count (${anchorSet.strandCount}) does not match active strand count (${N}). Re-bake reference anchors.`
    );
  }

  const cleanXf = sanitizeGroomExportTransform(options.exportTransform);
  const targetImportFrame: TargetImportFrame =
    options.targetImportFrame ?? 'ue5InterchangeXZY';

  // Global rigid similarity between Reference `LOD0` landmarks and Destination `LOD0` landmarks
  const refLm = anchorSet.referenceLandmarks;
  const dstLm = targetLod0.landmarks;

  const earRatio = dstLm.earSpan / Math.max(1e-5, refLm.earSpan);
  const crownRatio =
    dstLm.earToCrownHeight / Math.max(1e-5, refLm.earToCrownHeight);
  const refToDstScale = clamp(
    0.58 * earRatio + 0.42 * crownRatio,
    earRatio * 0.78,
    earRatio * 1.26
  );
  const refToDstRot = computeFrameRotationMat9(refLm, dstLm);

  const cmToNative = 1 / targetHead.unitToCm;
  const nativeToCm = targetHead.unitToCm;
  // Physical cm per 1 normalized source unit
  const srcToRefScale = 1 / Math.max(1e-8, anchorSet.alignment.refToSrcScale);
  const baseLengthScaleToNative = srcToRefScale * refToDstScale;
  const lengthScaleToCm = baseLengthScaleToNative * cleanXf.scale * nativeToCm;

  const xfOffsetNativeX =
    targetImportFrame === 'ue5XForwardZNegXY'
      ? -cleanXf.offsetYCm * cmToNative
      : cleanXf.offsetXCm * cmToNative;
  const xfOffsetNativeY = cleanXf.offsetZCm * cmToNative;
  const xfOffsetNativeZ =
    targetImportFrame === 'ue5XForwardZNegXY'
      ? cleanXf.offsetXCm * cmToNative
      : cleanXf.offsetYCm * cmToNative;
  const [pivX, pivY, pivZ] = targetHead.neckPivot;

  const applyExportTransformNative = (
    bx: number,
    by: number,
    bz: number,
    out: Float64Array
  ): void => {
    out[0] = pivX + (bx - pivX) * cleanXf.scale + xfOffsetNativeX;
    out[1] = pivY + (by - pivY) * cleanXf.scale + xfOffsetNativeY;
    out[2] = pivZ + (bz - pivZ) * cleanXf.scale + xfOffsetNativeZ;
  };

  const nativePositions = new Float32Array(N * P * 3);
  const rootUVs = new Float32Array(N * 2);
  const fittedMask = new Uint8Array(N);

  const srcRootRef = new Float64Array(3);
  const ptRef = new Float64Array(3);
  const xfPt = new Float64Array(3);
  const rotMat = new Float64Array(9);
  const hit: TargetSurfaceHit = {
    qx: 0,
    qy: 0,
    qz: 0,
    nx: 0,
    ny: 1,
    nz: 0,
    pnx: 0,
    pny: 1,
    pnz: 0,
    u: 0.5,
    v: 0.5,
    dist: 0,
    signedDist: 0,
    triIndex: -1,
  };

  const [tgtCx, tgtCy, tgtCz] = targetHead.cranCenter;
  const [, tgtRy] = targetHead.cranRadii;
  const skinClearanceNative = 0.04 * cmToNative; // 0.40 mm exterior shaft clearance
  const shaftQueryRadius = Math.max(2.0 * cmToNative, skinClearanceNative * 6);

  const activeScalpIndices: number[] = [];
  let fittedScalpRootCount = 0;
  let totalScalpRootCount = 0;

  for (let s = 0; s < N; s++) {
    const isActive = !cloud.strandActive || cloud.strandActive[s] !== 0;
    const gid = cloud.strandGroupIds[s] ?? 0;
    const sBase = s * P * 3;

    const triIdx = anchorSet.triIndices[s];
    const wB = anchorSet.baryUV[s * 2];
    const wC = anchorSet.baryUV[s * 2 + 1];
    const wA = Math.max(0, 1 - wB - wC);

    const dstTri = targetLod0.triangles[triIdx];
    const qDstX = wA * dstTri.ax + wB * dstTri.bx + wC * dstTri.cx;
    const qDstY = wA * dstTri.ay + wB * dstTri.by + wC * dstTri.cy;
    const qDstZ = wA * dstTri.az + wB * dstTri.bz + wC * dstTri.cz;

    // Interpolate destination FLOAT2 groom_root_uv strictly from destination LOD0 triangle UVs
    const dstU = wA * dstTri.ua + wB * dstTri.ub + wC * dstTri.uc;
    const dstV = wA * dstTri.va + wB * dstTri.vb + wC * dstTri.vc;
    rootUVs[s * 2] = dstU;
    rootUVs[s * 2 + 1] = dstV;

    let dstNx = wA * dstTri.vnAx + wB * dstTri.vnBx + wC * dstTri.vnCx;
    let dstNy = wA * dstTri.vnAy + wB * dstTri.vnBy + wC * dstTri.vnCy;
    let dstNz = wA * dstTri.vnAz + wB * dstTri.vnBz + wC * dstTri.vnCz;
    const dstNLen = Math.hypot(dstNx, dstNy, dstNz);
    if (dstNLen > 1e-8) {
      dstNx /= dstNLen;
      dstNy /= dstNLen;
      dstNz /= dstNLen;
    } else {
      dstNx = dstTri.nx;
      dstNy = dstTri.ny;
      dstNz = dstTri.nz;
    }

    if (isActive) {
      fittedMask[s] = 1;
      if (gid === 0) {
        totalScalpRootCount++;
        fittedScalpRootCount++;
        activeScalpIndices.push(s);
      }
    }

    applyExportTransformNative(qDstX, qDstY, qDstZ, xfPt);
    nativePositions[sBase] = xfPt[0];
    nativePositions[sBase + 1] = xfPt[1];
    nativePositions[sBase + 2] = xfPt[2];

    const qRefX = anchorSet.refAnchorPositions[s * 3];
    const qRefY = anchorSet.refAnchorPositions[s * 3 + 1];
    const qRefZ = anchorSet.refAnchorPositions[s * 3 + 2];

    const nRefX = anchorSet.refAnchorNormals[s * 3];
    const nRefY = anchorSet.refAnchorNormals[s * 3 + 1];
    const nRefZ = anchorSet.refAnchorNormals[s * 3 + 2];

    const nRefInDstX =
      refToDstRot[0] * nRefX + refToDstRot[1] * nRefY + refToDstRot[2] * nRefZ;
    const nRefInDstY =
      refToDstRot[3] * nRefX + refToDstRot[4] * nRefY + refToDstRot[5] * nRefZ;
    const nRefInDstZ =
      refToDstRot[6] * nRefX + refToDstRot[7] * nRefY + refToDstRot[8] * nRefZ;

    // Source root p = 0 mapped into Reference LOD0 native space (captures elevated 3D Lock-Core start height!)
    mapSourcePointToReferenceSpace(
      anchorSet.alignment,
      cloud.positions[sBase],
      cloud.positions[sBase + 1],
      cloud.positions[sBase + 2],
      srcRootRef
    );
    const elevRefX = srcRootRef[0] - qRefX;
    const elevRefY = srcRootRef[1] - qRefY;
    const elevRefZ = srcRootRef[2] - qRefZ;

    let srcArcLen = 0;
    for (let p = 1; p < P; p++) {
      const i0 = sBase + (p - 1) * 3;
      const i1 = sBase + p * 3;
      srcArcLen += Math.hypot(
        cloud.positions[i1] - cloud.positions[i0],
        cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
        cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
      );
    }
    const isShortStrand = srcArcLen * lengthScaleToCm < 2.0;

    let carryPushX = 0;
    let carryPushY = 0;
    let carryPushZ = 0;

    for (let p = 1; p < P; p++) {
      const idx = sBase + p * 3;
      mapSourcePointToReferenceSpace(
        anchorSet.alignment,
        cloud.positions[idx],
        cloud.positions[idx + 1],
        cloud.positions[idx + 2],
        ptRef
      );

      const relFromSrcRootX = ptRef[0] - srcRootRef[0];
      const relFromSrcRootY = ptRef[1] - srcRootRef[1];
      const relFromSrcRootZ = ptRef[2] - srcRootRef[2];

      // Smooth C1 root-to-core elevation ramp so elevated 3D Lock-Core fibers rise cleanly out of Q_dst
      // at p = 1, 2 while reaching 100.0% of their authored outer lock height & silhouette for p >= 3!
      const elevRamp =
        p === 1 && P >= 4 ? 0.55 : p === 2 && P >= 5 ? 0.88 : 1.0;

      const dRefX = elevRefX * elevRamp + relFromSrcRootX;
      const dRefY = elevRefY * elevRamp + relFromSrcRootY;
      const dRefZ = elevRefZ * elevRamp + relFromSrcRootZ;

      const dGlobX =
        refToDstScale *
        (refToDstRot[0] * dRefX +
          refToDstRot[1] * dRefY +
          refToDstRot[2] * dRefZ);
      const dGlobY =
        refToDstScale *
        (refToDstRot[3] * dRefX +
          refToDstRot[4] * dRefY +
          refToDstRot[5] * dRefZ);
      const dGlobZ =
        refToDstScale *
        (refToDstRot[6] * dRefX +
          refToDstRot[7] * dRefY +
          refToDstRot[8] * dRefZ);

      // Root-localized normal adaptation that decays to 0 away from the skin so outer locks never splay or squash
      const tNorm = P > 1 ? p / (P - 1) : 1;
      const localWeight = isShortStrand
        ? 0.82 * (1 - smoothstep(0.0, 0.78, tNorm))
        : 0.42 * (1 - smoothstep(0.0, 0.4, tNorm));

      let rotX = dGlobX;
      let rotY = dGlobY;
      let rotZ = dGlobZ;
      if (localWeight > 1e-4) {
        buildClampedTransportRotation(
          nRefInDstX,
          nRefInDstY,
          nRefInDstZ,
          dstNx,
          dstNy,
          dstNz,
          localWeight,
          isShortStrand ? 0.38 : 0.22,
          rotMat
        );
        rotX = rotMat[0] * dGlobX + rotMat[1] * dGlobY + rotMat[2] * dGlobZ;
        rotY = rotMat[3] * dGlobX + rotMat[4] * dGlobY + rotMat[5] * dGlobZ;
        rotZ = rotMat[6] * dGlobX + rotMat[7] * dGlobY + rotMat[8] * dGlobZ;
      }

      let rawDstX = qDstX + rotX + carryPushX;
      let rawDstY = qDstY + rotY + carryPushY;
      let rawDstZ = qDstZ + rotZ + carryPushZ;

      const minClear =
        p === 1 ? skinClearanceNative * 0.35 : skinClearanceNative;

      if (
        isActive &&
        rawDstY > tgtCy - tgtRy * 1.48 &&
        Math.hypot(rawDstX - tgtCx, rawDstZ - tgtCz) <
          targetHead.cranRadii[0] * 1.85 &&
        targetHead.queryNearestHeadPoint(
          rawDstX,
          rawDstY,
          rawDstZ,
          shaftQueryRadius,
          hit
        )
      ) {
        if (hit.signedDist < minClear && hit.signedDist > -2.8 * cmToNative) {
          const push = minClear - hit.signedDist;
          const pushX = hit.pnx * push;
          const pushY = hit.pny * push;
          const pushZ = hit.pnz * push;
          rawDstX += pushX;
          rawDstY += pushY;
          rawDstZ += pushZ;
          carryPushX = (carryPushX + pushX) * 0.78;
          carryPushY = (carryPushY + pushY) * 0.78;
          carryPushZ = (carryPushZ + pushZ) * 0.78;
        } else {
          carryPushX *= 0.84;
          carryPushY *= 0.84;
          carryPushZ *= 0.84;
        }
      }

      applyExportTransformNative(rawDstX, rawDstY, rawDstZ, xfPt);
      nativePositions[idx] = xfPt[0];
      nativePositions[idx + 1] = xfPt[1];
      nativePositions[idx + 2] = xfPt[2];
    }
  }

  const residuals = evaluateFullHeadRootResiduals(
    targetHead,
    nativePositions,
    P,
    activeScalpIndices
  );

  return {
    nativePositions,
    rootUVs,
    fittedMask,
    lengthScaleToCm,
    cmToNative,
    nativeToCm,
    fittedScalpRootCount,
    totalScalpRootCount,
    residuals,
  };
}

interface NodeBufferLike {
  from(
    arrayBuffer: ArrayBufferLike,
    byteOffset?: number,
    length?: number
  ): { toString(encoding: 'base64'): string };
  from(
    data: string,
    encoding: 'base64'
  ): { buffer: ArrayBufferLike; byteOffset: number; byteLength: number };
}

function getOptionalNodeBuffer(): NodeBufferLike | undefined {
  return (globalThis as unknown as { Buffer?: NodeBufferLike }).Buffer;
}

function encodeBytesToBase64(bytes: Uint8Array): string {
  const nodeBuf = getOptionalNodeBuffer();
  if (nodeBuf) {
    return nodeBuf
      .from(bytes.buffer, bytes.byteOffset, bytes.byteLength)
      .toString('base64');
  }
  const CHUNK = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += CHUNK) {
    const slice = bytes.subarray(i, Math.min(bytes.length, i + CHUNK));
    parts.push(String.fromCharCode(...slice));
  }
  return btoa(parts.join(''));
}

function decodeBase64ToBytes(b64: string): Uint8Array {
  const nodeBuf = getOptionalNodeBuffer();
  if (nodeBuf) {
    const buf = nodeBuf.from(b64, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength).slice();
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

const ANCHOR_RECORD_STRIDE_BYTES = 32;

/**
 * Serializes a `ReferenceRootAnchorSet` (`LOD0` triangle indices + barycentric weights + reference
 * skin positions/normals & alignment) into a compact JSON-safe `SerializedReferenceRootAnchorSet`
 * for project persistence.
 */
export function serializeReferenceRootAnchorSet(
  anchorSet: ReferenceRootAnchorSet
): SerializedReferenceRootAnchorSet {
  const N = anchorSet.strandCount;
  const buf = new ArrayBuffer(N * ANCHOR_RECORD_STRIDE_BYTES);
  const dv = new DataView(buf);

  for (let s = 0; s < N; s++) {
    const off = s * ANCHOR_RECORD_STRIDE_BYTES;
    dv.setUint32(off, anchorSet.triIndices[s] >>> 0, true);
    dv.setFloat32(off + 4, anchorSet.baryUV[s * 2], true);
    dv.setFloat32(off + 8, anchorSet.baryUV[s * 2 + 1], true);
    dv.setFloat32(off + 12, anchorSet.refAnchorPositions[s * 3], true);
    dv.setFloat32(off + 16, anchorSet.refAnchorPositions[s * 3 + 1], true);
    dv.setFloat32(off + 20, anchorSet.refAnchorPositions[s * 3 + 2], true);
    const qNorm = (v: number): number =>
      Math.round(clamp(v, -1, 1) * 32767);
    dv.setInt16(off + 24, qNorm(anchorSet.refAnchorNormals[s * 3]), true);
    dv.setInt16(off + 26, qNorm(anchorSet.refAnchorNormals[s * 3 + 1]), true);
    dv.setInt16(off + 28, qNorm(anchorSet.refAnchorNormals[s * 3 + 2]), true);
    dv.setInt16(off + 30, 0, true);
  }

  return {
    format: 'mesh2hair.lod0_anchors.v1',
    referenceName: anchorSet.referenceName,
    referenceMeshName: anchorSet.referenceMeshName,
    referenceTriangleCount: anchorSet.referenceTriangleCount,
    referenceVertexCount: anchorSet.referenceVertexCount,
    referenceTopologyHash: anchorSet.referenceTopologyHash,
    referenceEdgeAdjacencyHash: anchorSet.referenceEdgeAdjacencyHash,
    referenceUnitToCm: anchorSet.referenceUnitToCm,
    referenceLandmarks: anchorSet.referenceLandmarks,
    alignment: anchorSet.alignment,
    strandCount: anchorSet.strandCount,
    pointsPerStrand: anchorSet.pointsPerStrand,
    anchoredScalpCount: anchorSet.anchoredScalpCount,
    createdAt: anchorSet.createdAt,
    packedBinaryBase64: encodeBytesToBase64(new Uint8Array(buf)),
  };
}

/**
 * Restores a live `ReferenceRootAnchorSet` from its persisted `SerializedReferenceRootAnchorSet`.
 */
export function deserializeReferenceRootAnchorSet(
  doc: SerializedReferenceRootAnchorSet
): ReferenceRootAnchorSet {
  if (!doc || doc.format !== 'mesh2hair.lod0_anchors.v1') {
    throw new Error('Invalid serialized LOD0 anchor set format.');
  }
  const N = doc.strandCount;
  const bytes = decodeBase64ToBytes(doc.packedBinaryBase64);
  if (bytes.byteLength < N * ANCHOR_RECORD_STRIDE_BYTES) {
    throw new Error(
      `Corrupted LOD0 anchor binary payload: expected ${N * ANCHOR_RECORD_STRIDE_BYTES} bytes, got ${bytes.byteLength}.`
    );
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const triIndices = new Uint32Array(N);
  const baryUV = new Float32Array(N * 2);
  const refAnchorPositions = new Float32Array(N * 3);
  const refAnchorNormals = new Float32Array(N * 3);
  const inv32767 = 1 / 32767;

  for (let s = 0; s < N; s++) {
    const off = s * ANCHOR_RECORD_STRIDE_BYTES;
    triIndices[s] = dv.getUint32(off, true);
    baryUV[s * 2] = dv.getFloat32(off + 4, true);
    baryUV[s * 2 + 1] = dv.getFloat32(off + 8, true);
    refAnchorPositions[s * 3] = dv.getFloat32(off + 12, true);
    refAnchorPositions[s * 3 + 1] = dv.getFloat32(off + 16, true);
    refAnchorPositions[s * 3 + 2] = dv.getFloat32(off + 20, true);
    let nx = dv.getInt16(off + 24, true) * inv32767;
    let ny = dv.getInt16(off + 26, true) * inv32767;
    let nz = dv.getInt16(off + 28, true) * inv32767;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;
    refAnchorNormals[s * 3] = nx;
    refAnchorNormals[s * 3 + 1] = ny;
    refAnchorNormals[s * 3 + 2] = nz;
  }

  return {
    referenceName: doc.referenceName,
    referenceMeshName: doc.referenceMeshName,
    referenceTriangleCount: doc.referenceTriangleCount,
    referenceVertexCount: doc.referenceVertexCount,
    referenceTopologyHash: doc.referenceTopologyHash,
    referenceEdgeAdjacencyHash: doc.referenceEdgeAdjacencyHash,
    referenceUnitToCm: doc.referenceUnitToCm,
    referenceLandmarks: doc.referenceLandmarks,
    alignment: {
      ...doc.alignment,
      adjustment: sanitizeReferenceOverlayAdjustment(doc.alignment?.adjustment),
    },
    strandCount: doc.strandCount,
    pointsPerStrand: doc.pointsPerStrand,
    triIndices,
    baryUV,
    refAnchorPositions,
    refAnchorNormals,
    anchoredScalpCount: doc.anchoredScalpCount,
    createdAt: doc.createdAt,
  };
}

