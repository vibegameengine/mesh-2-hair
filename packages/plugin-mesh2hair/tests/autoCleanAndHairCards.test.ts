// Run with `bun test` from the workspace root.
import { equal, ok } from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import {
  ChaosHairSimulator,
  Mesh2HairPipeline,
  applyPresetToConfig,
  cleanInteriorMeshStrands,
  createDefaultChaosPhysicsConfig,
  createDefaultGroomExportTransform,
  createDefaultPipelineConfig,
  createDefaultReferenceOverlayAdjustment,
  createGroomExportFilter,
  createMaskedHairCardsPreviewMaterial,
  decodePngToRgba,
  encodeRgbaToPng,
  inspectHairCardsGlbBytes,
  parseHairCardsGlbToThreeGroup,
  type TracedStrandCloud,
} from '../src/mesh2hair';
import {
  createProjectDocumentV1,
  parseProjectFromJsonString,
  serializeProjectToJsonString,
} from '../src/projectPersistence';

const CHROMA_GREEN = 0x16e038;
const HAIR_CHESTNUT = 0x7c3f1c;
const CUFF_CYAN = 0x14c6de;

function addMeshPart(
  group: THREE.Group,
  disposables: { dispose: () => void }[],
  geo: THREE.BufferGeometry,
  colorHex: number,
  pos: [number, number, number] = [0, 0, 0],
  scale: [number, number, number] = [1, 1, 1],
  rotX = 0
): THREE.Mesh {
  const g = geo.clone();
  g.scale(scale[0], scale[1], scale[2]);
  if (rotX !== 0) g.rotateX(rotX);
  g.translate(pos[0], pos[1], pos[2]);
  g.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex,
    roughness: 0.65,
  });
  const mesh = new THREE.Mesh(g, mat);
  group.add(mesh);
  disposables.push(geo, g, mat);
  return mesh;
}

/**
 * Builds a green chroma-keyed bust with wide lateral shoulders (to stress-test posterior `-Z`
 * torso/neck depth clamping), anatomical head/ears/nose/neck, and a scalp hair cap.
 */
function createBaseShoulderBust(): {
  group: THREE.Group;
  disposables: { dispose: () => void }[];
} {
  const group = new THREE.Group();
  const disposables: { dispose: () => void }[] = [];

  // Cranium centered at Y = 1.62 m
  addMeshPart(
    group,
    disposables,
    new THREE.SphereGeometry(0.108, 36, 28),
    CHROMA_GREEN,
    [0, 1.62, 0],
    [0.92, 1.12, 1.0]
  );
  // Neck column (Y = 1.38..1.54, Z = -0.014, radius ~ 0.052..0.060)
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.05, 0.058, 0.17, 24, 6),
    CHROMA_GREEN,
    [0, 1.455, -0.014]
  );
  // Wide lateral shoulders / upper chest bust (wide X = ±0.21 m, flat AP Z = 0.085 m)
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.18, 0.21, 0.16, 32, 6),
    CHROMA_GREEN,
    [0, 1.3, -0.01],
    [1.05, 1.0, 0.44]
  );
  // Nose (+Z) & bilateral ears
  addMeshPart(
    group,
    disposables,
    new THREE.ConeGeometry(0.02, 0.042, 12),
    CHROMA_GREEN,
    [0, 1.6, 0.116],
    [0.85, 1.0, 1.15]
  );
  addMeshPart(
    group,
    disposables,
    new THREE.SphereGeometry(0.022, 12, 10),
    CHROMA_GREEN,
    [-0.103, 1.605, -0.01],
    [0.45, 1.1, 0.7]
  );
  addMeshPart(
    group,
    disposables,
    new THREE.SphereGeometry(0.022, 12, 10),
    CHROMA_GREEN,
    [0.103, 1.605, -0.01],
    [0.45, 1.1, 0.7]
  );

  // Attached cranial scalp hair cap leaving forehead and ear pinnae exposed
  const scalpGeo = new THREE.SphereGeometry(
    0.118,
    38,
    28,
    0,
    Math.PI * 2,
    0,
    Math.PI * 0.68
  );
  const sPos = scalpGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < sPos.count; i++) {
    const vx = sPos.getX(i) * 0.95;
    let vy = sPos.getY(i) * 1.13;
    const vz = sPos.getZ(i) * 1.03;
    if (vz > 0.032 && vy < 0.054) vy = 0.054 + (vy - 0.054) * 0.18;
    if (Math.abs(vx) > 0.086 && Math.abs(vz + 0.01) < 0.04 && vy < 0.02) {
      vy = 0.022;
    }
    sPos.setXYZ(i, vx, vy + 1.624, vz - 0.006);
  }
  addMeshPart(group, disposables, scalpGeo, HAIR_CHESTNUT);

  return { group, disposables };
}

/**
 * Single rear chestnut plait with clear open-air neck gap (`Z ~ -0.148` vs neck back `Z ~ -0.072`),
 * alternating woven lobes, two rigid cyan cuffs (`Y = 1.46` and `Y = 1.31`), and a full lower brush.
 */
function buildSinglePlaitTwoCyanCuffsBust(): {
  group: THREE.Group;
  upperCuffY: number;
  lowerCuffY: number;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();
  const upperCuffY = 1.46;
  const lowerCuffY = 1.31;

  // Closed 3D braided plait tube arching out from high occiput (Y = 1.57, Z = -0.116)
  // across clear open neck air (`Z = -0.148`) through upper cuff, woven mid-plait, lower cuff, and full brush tip (Y = 1.21)
  const plaitTopY = 1.57;
  const plaitBotY = 1.21;
  const plaitH = plaitTopY - plaitBotY;
  const plaitGeo = new THREE.CylinderGeometry(
    0.032,
    0.026,
    plaitH,
    24,
    44,
    false
  );
  const pPos = plaitGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pPos.count; i++) {
    let x = pPos.getX(i);
    const yLocal = pPos.getY(i);
    let z = pPos.getZ(i);
    const yWorld = yLocal + (plaitTopY + plaitBotY) * 0.5;
    const t = (plaitTopY - yWorld) / plaitH;

    const dUpper = Math.abs(yWorld - upperCuffY);
    const dLower = Math.abs(yWorld - lowerCuffY);
    const cuffPinch =
      1 -
      0.24 * Math.exp(-Math.pow(dUpper / 0.018, 2)) -
      0.26 * Math.exp(-Math.pow(dLower / 0.018, 2));
    const lobeWave = 1 + 0.14 * Math.sin(t * Math.PI * 12);
    const brushFlare =
      yWorld < lowerCuffY
        ? 1 +
          0.35 *
            Math.sin(
              ((lowerCuffY - yWorld) / (lowerCuffY - plaitBotY)) * Math.PI
            )
        : 1;

    x =
      x * cuffPinch * lobeWave * brushFlare +
      0.004 * Math.sin(t * Math.PI * 10);
    const centerZ =
      -0.116 - 0.036 * Math.sin(Math.min(1, t * 1.35) * Math.PI * 0.82);
    z = z * cuffPinch * brushFlare + centerZ;
    pPos.setXYZ(i, x, yWorld, z);
  }
  addMeshPart(group, disposables, plaitGeo, HAIR_CHESTNUT);

  // Two rigid cyan cuffs (`CUFF_CYAN`) wrapping the plait at `upperCuffY` and `lowerCuffY`
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.031, 0.031, 0.024, 22, 3, false),
    CUFF_CYAN,
    [0, upperCuffY, -0.147]
  );
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.028, 0.028, 0.024, 22, 3, false),
    CUFF_CYAN,
    [0, lowerCuffY, -0.149]
  );

  group.updateMatrixWorld(true);
  return {
    group,
    upperCuffY,
    lowerCuffY,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Real-GLB single-shell Tripo braided bust:
 * - One continuous welded mesh for the entire S-woven plait AND both cyan cuffs (no separate inner hair cylinder inside cuffs!),
 * - Bilinear UV-seam green bleed (`G > max(R, B)`) along the chestnut-to-cyan transition rings at both cuffs,
 * - Small isolated green chroma-spill patches on the `+Z` neck-facing inner wall of the mid-plait between cuffs.
 */
function buildSingleShellBleedSWeavePlaitBust(): {
  group: THREE.Group;
  upperCuffY: number;
  lowerCuffY: number;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();
  const upperCuffY = 1.46;
  const lowerCuffY = 1.31;
  const plaitTopY = 1.575;
  const plaitBotY = 1.205;
  const plaitH = plaitTopY - plaitBotY;

  const radialSegs = 26;
  const heightSegs = 72;
  const shellGeo = new THREE.CylinderGeometry(
    0.032,
    0.025,
    plaitH,
    radialSegs,
    heightSegs,
    false
  );
  const pPos = shellGeo.getAttribute('position') as THREE.BufferAttribute;
  const uvs = new Float32Array(pPos.count * 2);

  for (let i = 0; i < pPos.count; i++) {
    let x = pPos.getX(i);
    const yLocal = pPos.getY(i);
    let z = pPos.getZ(i);
    const yWorld = yLocal + (plaitTopY + plaitBotY) * 0.5;
    const t = (plaitTopY - yWorld) / plaitH;
    const radialAngle = Math.atan2(z, x);

    const dUpper = Math.abs(yWorld - upperCuffY);
    const dLower = Math.abs(yWorld - lowerCuffY);
    const inUpperCuff = dUpper <= 0.0115;
    const inLowerCuff = dLower <= 0.0115;

    // Single-shell waist pinch at cuffs + alternating S-woven lobes between cuffs
    const cuffPinch =
      1 -
      0.27 * Math.exp(-Math.pow(dUpper / 0.017, 2)) -
      0.29 * Math.exp(-Math.pow(dLower / 0.017, 2));
    const lobeWave =
      inUpperCuff || inLowerCuff
        ? 1.04
        : 1 + 0.19 * Math.sin(t * Math.PI * 13 + Math.sin(radialAngle * 2) * 0.5);
    const brushFlare =
      yWorld < lowerCuffY - 0.012
        ? 1 +
          0.38 *
            Math.sin(
              Math.min(
                1,
                (lowerCuffY - 0.012 - yWorld) / (lowerCuffY - 0.012 - plaitBotY)
              ) * Math.PI
            )
        : 1;

    const sCurveX = 0.011 * Math.sin(t * Math.PI * 6.5);
    const centerZ =
      -0.115 -
      0.038 * Math.sin(Math.min(1, t * 1.32) * Math.PI * 0.82) +
      0.006 * Math.cos(t * Math.PI * 8.0);

    x = x * cuffPinch * lobeWave * brushFlare + sCurveX;
    z = z * cuffPinch * (0.92 + 0.08 * lobeWave) * brushFlare + centerZ;
    pPos.setXYZ(i, x, yWorld, z);

    // Explicit cylindrical UV mapping (`u` wraps radial angle, `v` spans plaitBotY..plaitTopY)
    const uCoord = (radialAngle + Math.PI) / (Math.PI * 2);
    const vCoord = Math.min(0.999, Math.max(0.001, (yWorld - plaitBotY) / plaitH));
    uvs[i * 2] = uCoord;
    uvs[i * 2 + 1] = vCoord;
  }

  // Paint a 256x256 RGBA UV DataTexture replicating real 4K UV-textured Tripo GLBs:
  // chestnut plait, two cyan cuff bands, brown+cyan green-bleed UV seam rows, and isolated `+Z` inner chroma-spill patches
  const texSize = 256;
  const texData = new Uint8Array(texSize * texSize * 4);
  for (let py = 0; py < texSize; py++) {
    const v = py / (texSize - 1);
    const yWorld = plaitBotY + v * plaitH;
    const dUpper = Math.abs(yWorld - upperCuffY);
    const dLower = Math.abs(yWorld - lowerCuffY);
    const inCuff = dUpper <= 0.0115 || dLower <= 0.0115;
    const inSeamBleed =
      !inCuff && (dUpper <= 0.0175 || dLower <= 0.0175);

    for (let px = 0; px < texSize; px++) {
      const u = px / (texSize - 1);
      const radialAngle = u * Math.PI * 2 - Math.PI;
      // `+Z` neck-facing inner wall corresponds to `radialAngle` near `+PI/2` (`sin(radialAngle) > 0.85`)
      const inInnerSpillPatch =
        Math.sin(radialAngle) > 0.86 &&
        ((yWorld > 1.386 && yWorld < 1.401) ||
          (yWorld > 1.346 && yWorld < 1.358));

      let r = 0x7c;
      let g = 0x3f;
      let b = 0x1c;
      if (inCuff) {
        r = 0x14;
        g = 0xc6;
        b = 0xde;
      } else if (inSeamBleed) {
        r = 0x32;
        g = 0xa8;
        b = 0x42;
      } else if (inInnerSpillPatch) {
        r = 0x2d;
        g = 0xb0;
        b = 0x3b;
      }

      const pIdx = (py * texSize + px) * 4;
      texData[pIdx] = r;
      texData[pIdx + 1] = g;
      texData[pIdx + 2] = b;
      texData[pIdx + 3] = 255;
    }
  }

  const shellTex = new THREE.DataTexture(texData, texSize, texSize);
  shellTex.colorSpace = THREE.SRGBColorSpace;
  shellTex.flipY = false;
  shellTex.needsUpdate = true;

  shellGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  shellGeo.computeVertexNormals();
  const shellMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: shellTex,
    roughness: 0.65,
  });
  const shellMesh = new THREE.Mesh(shellGeo, shellMat);
  group.add(shellMesh);
  disposables.push(shellGeo, shellTex, shellMat);

  group.updateMatrixWorld(true);
  return {
    group,
    upperCuffY,
    lowerCuffY,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Twin tails bust: two closed 3D hanging tails on left and right (`X = ±0.125`, `Z = -0.065`)
 * draping from `Y = 1.585` down to `Y = 1.23` with open air between each tail and the neck.
 */
function buildTwinTailsBust(): {
  group: THREE.Group;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();
  const topY = 1.585;
  const botY = 1.23;
  const h = topY - botY;

  for (const side of [-1, 1] as const) {
    const tailGeo = new THREE.CylinderGeometry(0.03, 0.018, h, 22, 36, false);
    const pos = tailGeo.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      const yWorld = pos.getY(i) + (topY + botY) * 0.5;
      let z = pos.getZ(i);
      const t = (topY - yWorld) / h;
      const archOut = Math.sin(Math.min(1, t * 1.2) * Math.PI * 0.78);
      x += side * (0.102 + 0.034 * archOut);
      z += -0.055 - 0.022 * archOut;
      pos.setXYZ(i, x, yWorld, z);
    }
    addMeshPart(group, disposables, tailGeo, HAIR_CHESTNUT);
  }

  group.updateMatrixWorld(true);
  return {
    group,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Long thick draped back locks (closed 3D hair curtain behind occiput, neck, and upper back)
 * reproducing the Female Long Locks thick back-volume geometry.
 */
function buildThickDrapedBackLocksBust(): {
  group: THREE.Group;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();
  const topY = 1.61;
  const botY = 1.24;
  const h = topY - botY;

  const curtainGeo = new THREE.BoxGeometry(0.21, h, 0.068, 26, 34, 10);
  const pos = curtainGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    const yWorld = pos.getY(i) + (topY + botY) * 0.5;
    let z = pos.getZ(i);
    const t = (topY - yWorld) / h;
    const curveZ =
      -0.112 - 0.026 * Math.sin(t * Math.PI * 0.85) + 0.22 * (x * x);
    x *= 1 + 0.1 * t;
    z += curveZ;
    pos.setXYZ(i, x, yWorld, z);
  }
  addMeshPart(group, disposables, curtainGeo, HAIR_CHESTNUT);

  group.updateMatrixWorld(true);
  return {
    group,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Builds a topology-compatible procedural MetaHuman-like LOD0 head mesh in either meters (`unitScale = 1`)
 * or centimeters (`unitScale = 100`) to test fitted Hair Cards `.GLB` scale roundtrip.
 */
function buildCompatibleLod0Head(opts: {
  unitScale: number;
  cranialScale?: [number, number, number];
  worldOffsetMeters?: [number, number, number];
}): {
  group: THREE.Group;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  dispose: () => void;
} {
  const u = opts.unitScale;
  const [sx, sy, sz] = opts.cranialScale ?? [1, 1, 1];
  const [ox, oy, oz] = opts.worldOffsetMeters ?? [0, 1.62, 0];

  const geo = new THREE.SphereGeometry(1, 36, 28);
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const minB: [number, number, number] = [Infinity, Infinity, Infinity];
  const maxB: [number, number, number] = [-Infinity, -Infinity, -Infinity];

  for (let i = 0; i < pos.count; i++) {
    const ux = pos.getX(i);
    const uy = pos.getY(i);
    const uz = pos.getZ(i);

    let x = ux * 0.095 * sx;
    let y = uy * 0.118 * sy;
    let z = uz * 0.104 * sz;

    if (
      Math.abs(ux) > 0.82 &&
      uy > -0.34 &&
      uy < 0.05 &&
      uz > -0.25 &&
      uz < 0.08
    ) {
      const ew =
        Math.exp(-Math.pow((uy + 0.16) / 0.15, 2)) *
        Math.exp(-Math.pow((uz + 0.08) / 0.11, 2));
      x += Math.sign(ux) * 0.016 * sx * ew;
    }
    if (Math.abs(ux) < 0.22 && uy > -0.25 && uy < 0.08 && uz > 0.82) {
      z += 0.018 * sz * (1 - Math.abs(ux) / 0.22);
    }

    const wx = (x + ox) * u;
    const wy = (y + oy) * u;
    const wz = (z + oz) * u;
    pos.setXYZ(i, wx, wy, wz);

    if (wx < minB[0]) minB[0] = wx;
    if (wy < minB[1]) minB[1] = wy;
    if (wz < minB[2]) minB[2] = wz;
    if (wx > maxB[0]) maxB[0] = wx;
    if (wy > maxB[1]) maxB[1] = wy;
    if (wz > maxB[2]) maxB[2] = wz;
  }
  geo.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({ color: 0xb5bcc6 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'Head_LOD0';
  const group = new THREE.Group();
  group.add(mesh);
  group.updateMatrixWorld(true);

  return {
    group,
    boundsMin: minB,
    boundsMax: maxB,
    dispose: () => {
      geo.dispose();
      mat.dispose();
    },
  };
}

function countActiveStrandsAndBandPoints(
  cloud: TracedStrandCloud,
  predicate: (x: number, y: number, z: number) => boolean
): { activeStrands: number; matchingPoints: number } {
  const P = cloud.pointsPerStrand;
  let activeStrands = 0;
  let matchingPoints = 0;
  for (let s = 0; s < cloud.strandCount; s++) {
    if (cloud.strandActive && cloud.strandActive[s] === 0) continue;
    activeStrands++;
    const base = s * P * 3;
    for (let p = 0; p < P; p++) {
      const idx = base + p * 3;
      if (
        predicate(
          cloud.positions[idx],
          cloud.positions[idx + 1],
          cloud.positions[idx + 2]
        )
      ) {
        matchingPoints++;
      }
    }
  }
  return { activeStrands, matchingPoints };
}

function appendSyntheticStrands(
  base: TracedStrandCloud,
  extraPolylines: { points: Float32Array; markerId: number }[]
): TracedStrandCloud {
  const P = base.pointsPerStrand;
  const oldN = base.strandCount;
  const addN = extraPolylines.length;
  const totalN = oldN + addN;

  const growVec3 = (src: Float32Array) => {
    const out = new Float32Array(totalN * P * 3);
    out.set(src);
    return out;
  };

  const positions = growVec3(base.positions);
  const tangents = growVec3(base.tangents);
  const sideVectors = growVec3(base.sideVectors);
  const fiberNormals = growVec3(base.fiberNormals);
  const proxyNormals = growVec3(base.proxyNormals);
  const colors = growVec3(base.colors);
  const pointMeta = growVec3(base.pointMeta);

  const strandGroupIds = new Uint8Array(totalN);
  strandGroupIds.set(base.strandGroupIds);
  const strandGuideFlags = new Uint8Array(totalN);
  strandGuideFlags.set(base.strandGuideFlags);
  const strandWidthScales = new Float32Array(totalN);
  if (base.strandWidthScales) {
    strandWidthScales.set(base.strandWidthScales);
  } else {
    strandWidthScales.fill(1, 0, oldN);
  }
  const strandActive = new Uint8Array(totalN);
  if (base.strandActive) {
    strandActive.set(base.strandActive);
  } else {
    strandActive.fill(1, 0, oldN);
  }

  for (let i = 0; i < addN; i++) {
    const s = oldN + i;
    const poly = extraPolylines[i].points;
    const marker = extraPolylines[i].markerId;
    positions.set(poly, s * P * 3);
    colors.fill(0.45, s * P * 3, (s + 1) * P * 3);
    for (let p = 0; p < P; p++) {
      const idx = (s * P + p) * 3;
      const pPrev = Math.max(0, p - 1) * 3;
      const pNext = Math.min(P - 1, p + 1) * 3;
      let tx = poly[pNext] - poly[pPrev];
      let ty = poly[pNext + 1] - poly[pPrev + 1];
      let tz = poly[pNext + 2] - poly[pPrev + 2];
      const tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;
      tangents[idx] = tx;
      tangents[idx + 1] = ty;
      tangents[idx + 2] = tz;
      sideVectors[idx] = 1;
      fiberNormals[idx + 2] = -1;
      proxyNormals[idx + 2] = -1;
      pointMeta[idx] = marker;
      pointMeta[idx + 1] = -1;
      pointMeta[idx + 2] = 1;
    }
    strandGroupIds[s] = 0;
    strandGuideFlags[s] = 0;
    strandWidthScales[s] = 1;
    strandActive[s] = 1;
  }

  return {
    strandCount: totalN,
    pointsPerStrand: P,
    resolvedGenerationMethod: base.resolvedGenerationMethod,
    positions,
    tangents,
    sideVectors,
    fiberNormals,
    proxyNormals,
    colors,
    pointMeta,
    strandGroupIds,
    strandGuideFlags,
    strandWidthScales,
    strandActive,
  };
}

function hasStrandWithMarker(
  cloud: TracedStrandCloud,
  markerId: number
): boolean {
  const P = cloud.pointsPerStrand;
  for (let s = 0; s < cloud.strandCount; s++) {
    if (cloud.strandActive && cloud.strandActive[s] === 0) continue;
    if (Math.abs(cloud.pointMeta[s * P * 3] - markerId) < 1e-3) {
      return true;
    }
  }
  return false;
}

test(
  'Auto-Clean: Dense Braids 7200 single plait preserves braid between two cyan cuffs & lower brush while removing open-air neck bridges and hollow throat strands',
  { timeout: 25000 },
  () => {
    const bust = buildSinglePlaitTwoCyanCuffsBust();
    try {
      const cfgOff = applyPresetToConfig(
        createDefaultPipelineConfig(),
        'braided'
      );
      cfgOff.segmentation.useAccessoryKey = true;
      cfgOff.trace.generationMethod = 'macroLocks';
      cfgOff.trace.strandCount = 7200;
      cfgOff.trace.segments = 16;
      cfgOff.trace.autoCleanInterior = false;

      const pipelineOff = new Mesh2HairPipeline();
      pipelineOff.setSource(bust.group, 'single-plait-cyan-cuffs.glb');
      const outOff = pipelineOff.run(cfgOff);

      // Verify both cyan cuffs were keyed as rigid cuff anchors (`zId === -2`)
      ok(
        (outOff.volume.cuffAnchors?.length ?? 0) >= 2,
        `expected >= 2 keyed cyan cuff anchors, got ${outOff.volume.cuffAnchors?.length ?? 0}`
      );

      const cfgOn = structuredClone(cfgOff);
      cfgOn.trace.autoCleanInterior = true;
      const pipelineOn = new Mesh2HairPipeline();
      pipelineOn.setSource(bust.group, 'single-plait-cyan-cuffs.glb');
      const outOn = pipelineOn.run(cfgOn);

      // Convert world coordinates into normalized pipeline units (`p_norm = (p_world + offset) * scale`)
      const off = outOff.surface.normalizationOffset;
      const sc = outOff.surface.normalizationScale;
      const normY = (worldY: number) => (worldY + off[1]) * sc;
      const normZ = (worldZ: number) => (worldZ + off[2]) * sc;

      const upperCuffNormY = normY(bust.upperCuffY);
      const lowerCuffNormY = normY(bust.lowerCuffY);
      const plaitRearThresholdZ = normZ(-0.095);

      const betweenCuffsOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, y, z) =>
          z < plaitRearThresholdZ &&
          y <= upperCuffNormY &&
          y >= lowerCuffNormY
      );
      const betweenCuffsOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, y, z) =>
          z < plaitRearThresholdZ &&
          y <= upperCuffNormY &&
          y >= lowerCuffNormY
      );

      const lowerBrushOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, y, z) => z < plaitRearThresholdZ && y < lowerCuffNormY
      );
      const lowerBrushOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, y, z) => z < plaitRearThresholdZ && y < lowerCuffNormY
      );

      ok(
        betweenCuffsOff.matchingPoints > 400,
        `expected substantial braid coverage between the two cyan cuffs before Auto-Clean, got ${betweenCuffsOff.matchingPoints} points`
      );

      const totalRetention =
        betweenCuffsOn.activeStrands /
        Math.max(1, betweenCuffsOff.activeStrands);
      const midCuffRetention =
        betweenCuffsOn.matchingPoints /
        Math.max(1, betweenCuffsOff.matchingPoints);
      const brushRetention =
        lowerBrushOn.matchingPoints /
        Math.max(1, lowerBrushOff.matchingPoints);

      ok(
        totalRetention >= 0.92,
        `Auto-Clean must not collapse Dense Braids 7200 strand count (expected >= 92% retention, got ${(totalRetention * 100).toFixed(1)}%: ${betweenCuffsOff.activeStrands} -> ${betweenCuffsOn.activeStrands})`
      );
      ok(
        midCuffRetention >= 0.92,
        `Braid must NOT vanish between the two cyan cuffs (expected >= 92% retention, got ${(midCuffRetention * 100).toFixed(1)}%: ${betweenCuffsOff.matchingPoints} -> ${betweenCuffsOn.matchingPoints})`
      );
      ok(
        brushRetention >= 0.9,
        `Lower plait brush below bottom cuff must remain full (expected >= 90% retention, got ${(brushRetention * 100).toFixed(1)}%)`
      );

      // Inject explicit horizontal open-air NECK BRIDGES (attached nape -> empty neck air -> detached plait),
      // an valid control strand inside the mid-plait between the cyan cuffs, AND an impossible strand
      // deep inside the hollow green neck/throat cylinder, and verify Auto-Clean removes the defects!
      const P = outOff.strands.pointsPerStrand;
      const normPt = (
        wx: number,
        wy: number,
        wz: number
      ): [number, number, number] => [
        (wx + off[0]) * sc,
        (wy + off[1]) * sc,
        (wz + off[2]) * sc,
      ];

      const makeLinearPolyline = (
        a: [number, number, number],
        b: [number, number, number]
      ): Float32Array => {
        const arr = new Float32Array(P * 3);
        for (let p = 0; p < P; p++) {
          const t = p / (P - 1);
          arr[p * 3] = a[0] + (b[0] - a[0]) * t;
          arr[p * 3 + 1] = a[1] + (b[1] - a[1]) * t;
          arr[p * 3 + 2] = a[2] + (b[2] - a[2]) * t;
        }
        return arr;
      };

      // 1) Horizontal neck bridge from attached scalp hair (`Y = 1.56, Z = -0.075`) across open neck air onto mid-plait (`Y = 1.41, Z = -0.148`)
      const neckBridge1 = makeLinearPolyline(
        normPt(0.01, 1.56, -0.075),
        normPt(0.0, 1.41, -0.148)
      );
      // 2) Diagonal temple/ear-to-plait open-air bridge (`X = 0.088, Y = 1.58, Z = -0.02` -> `X = 0.0, Y = 1.38, Z = -0.148`)
      const neckBridge2 = makeLinearPolyline(
        normPt(0.088, 1.58, -0.02),
        normPt(0.0, 1.38, -0.148)
      );
      // 3) Impossible interior strand running straight down the hollow green throat/neck axis (`X = 0, Y = 1.52..1.39, Z = -0.014`)
      const throatInteriorStrand = makeLinearPolyline(
        normPt(0.0, 1.52, -0.014),
        normPt(0.0, 1.39, -0.014)
      );
      // 4) Valid hanging braid strand running cleanly inside the mid-plait between the two cyan cuffs (`Y = 1.47..1.30, Z = -0.148`)
      const validMidPlaitStrand = makeLinearPolyline(
        normPt(0.0, 1.47, -0.148),
        normPt(0.0, 1.3, -0.148)
      );

      const polluted = appendSyntheticStrands(outOff.strands, [
        { points: neckBridge1, markerId: -101 },
        { points: neckBridge2, markerId: -102 },
        { points: throatInteriorStrand, markerId: -103 },
        { points: validMidPlaitStrand, markerId: -104 },
      ]);
      const cleaned = cleanInteriorMeshStrands(
        outOff.surface,
        outOff.volume,
        polluted
      );

      equal(
        hasStrandWithMarker(cleaned, -101),
        false,
        'horizontal nape-to-braid open-air neck bridge must be culled'
      );
      equal(
        hasStrandWithMarker(cleaned, -102),
        false,
        'diagonal temple-to-braid open-air bridge must be culled'
      );
      equal(
        hasStrandWithMarker(cleaned, -103),
        false,
        'impossible strand inside hollow throat/neck skin cavity must be culled'
      );
      equal(
        hasStrandWithMarker(cleaned, -104),
        true,
        'valid braid strand running inside the plait between the cyan cuffs must be preserved'
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Auto-Clean: Real single-shell welded S-woven plait with brown+cyan UV-seam green bleed & inner chroma spill preserves full braid between cuffs (no stub truncation to threads)',
  { timeout: 25000 },
  () => {
    const bust = buildSingleShellBleedSWeavePlaitBust();
    try {
      const cfgOff = applyPresetToConfig(
        createDefaultPipelineConfig(),
        'braided'
      );
      cfgOff.segmentation.useAccessoryKey = true;
      cfgOff.trace.generationMethod = 'macroLocks';
      cfgOff.trace.strandCount = 7200;
      cfgOff.trace.segments = 16;
      cfgOff.trace.autoCleanInterior = false;

      const pipelineOff = new Mesh2HairPipeline();
      pipelineOff.setSource(bust.group, 'tripo-single-shell-bleed-plait.glb');
      const outOff = pipelineOff.run(cfgOff);

      ok(
        (outOff.volume.cuffAnchors?.length ?? 0) >= 2,
        `expected >= 2 cyan cuff anchors on single-shell welded plait, got ${outOff.volume.cuffAnchors?.length ?? 0}`
      );

      const cfgOn = structuredClone(cfgOff);
      cfgOn.trace.autoCleanInterior = true;
      const pipelineOn = new Mesh2HairPipeline();
      pipelineOn.setSource(bust.group, 'tripo-single-shell-bleed-plait.glb');
      const outOn = pipelineOn.run(cfgOn);

      const off = outOff.surface.normalizationOffset;
      const sc = outOff.surface.normalizationScale;
      const normY = (worldY: number) => (worldY + off[1]) * sc;
      const normZ = (worldZ: number) => (worldZ + off[2]) * sc;

      const upperCuffNormY = normY(bust.upperCuffY);
      const lowerCuffNormY = normY(bust.lowerCuffY);
      const plaitRearThresholdZ = normZ(-0.095);

      const betweenCuffsOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, y, z) =>
          z < plaitRearThresholdZ &&
          y <= upperCuffNormY &&
          y >= lowerCuffNormY
      );
      const betweenCuffsOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, y, z) =>
          z < plaitRearThresholdZ &&
          y <= upperCuffNormY &&
          y >= lowerCuffNormY
      );

      const lowerBrushOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, y, z) => z < plaitRearThresholdZ && y < lowerCuffNormY
      );
      const lowerBrushOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, y, z) => z < plaitRearThresholdZ && y < lowerCuffNormY
      );

      ok(
        betweenCuffsOff.matchingPoints > 400,
        `expected substantial single-shell braid coverage between cuffs before Auto-Clean, got ${betweenCuffsOff.matchingPoints}`
      );

      const totalRetention =
        betweenCuffsOn.activeStrands /
        Math.max(1, betweenCuffsOff.activeStrands);
      const midCuffRetention =
        betweenCuffsOn.matchingPoints /
        Math.max(1, betweenCuffsOff.matchingPoints);
      const brushRetention =
        lowerBrushOn.matchingPoints /
        Math.max(1, lowerBrushOff.matchingPoints);

      ok(
        totalRetention >= 0.92,
        `Single-shell welded plait must retain >= 92% active strands (got ${(totalRetention * 100).toFixed(1)}%: ${betweenCuffsOff.activeStrands} -> ${betweenCuffsOn.activeStrands})`
      );
      ok(
        midCuffRetention >= 0.92,
        `Single-shell welded plait must NOT truncate braid into scalp stubs leaving only threads between cuffs (expected >= 92% mid-cuff point retention, got ${(midCuffRetention * 100).toFixed(1)}%: ${betweenCuffsOff.matchingPoints} -> ${betweenCuffsOn.matchingPoints})`
      );
      ok(
        brushRetention >= 0.9,
        `Single-shell welded plait lower brush must remain full (expected >= 90% retention, got ${(brushRetention * 100).toFixed(1)}%: ${lowerBrushOff.matchingPoints} -> ${lowerBrushOn.matchingPoints})`
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Auto-Clean: Twin Tails preserves continuous left and right hanging tails without mid-tail gaps while removing cross-gap bridges',
  { timeout: 25000 },
  () => {
    const bust = buildTwinTailsBust();
    try {
      const cfgOff = createDefaultPipelineConfig();
      cfgOff.trace.generationMethod = 'macroLocks';
      cfgOff.trace.strandCount = 5400;
      cfgOff.trace.segments = 16;
      cfgOff.trace.autoCleanInterior = false;

      const pipelineOff = new Mesh2HairPipeline();
      pipelineOff.setSource(bust.group, 'twin-tails.glb');
      const outOff = pipelineOff.run(cfgOff);

      const cfgOn = structuredClone(cfgOff);
      cfgOn.trace.autoCleanInterior = true;
      const pipelineOn = new Mesh2HairPipeline();
      pipelineOn.setSource(bust.group, 'twin-tails.glb');
      const outOn = pipelineOn.run(cfgOn);

      const off = outOff.surface.normalizationOffset;
      const sc = outOff.surface.normalizationScale;
      const normX = (wx: number) => (wx + off[0]) * sc;
      const normY = (wy: number) => (wy + off[1]) * sc;

      const totalOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        () => true
      ).activeStrands;
      const totalOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        () => true
      ).activeStrands;
      const retention = totalOn / Math.max(1, totalOff);

      ok(
        retention >= 0.92,
        `Auto-Clean must not collapse Twin Tails strand count (expected >= 92% retention, got ${(retention * 100).toFixed(1)}%: ${totalOff} -> ${totalOn})`
      );

      // Check 6 vertical Y slices along BOTH left (`X < -0.07 m`) and right (`X > +0.07 m`) tails for zero gaps
      const bandTopM = 1.56;
      const bandBotM = 1.26;
      const numBands = 6;
      const stepM = (bandTopM - bandBotM) / numBands;

      for (const side of [-1, 1] as const) {
        for (let b = 0; b < numBands; b++) {
          const yHi = normY(bandTopM - b * stepM);
          const yLo = normY(bandTopM - (b + 1) * stepM);
          const xThresh = normX(side * 0.07);

          const offBand = countActiveStrandsAndBandPoints(
            outOff.strands,
            (x, y) =>
              (side < 0 ? x < xThresh : x > xThresh) && y <= yHi && y >= yLo
          ).matchingPoints;
          const onBand = countActiveStrandsAndBandPoints(
            outOn.strands,
            (x, y) =>
              (side < 0 ? x < xThresh : x > xThresh) && y <= yHi && y >= yLo
          ).matchingPoints;

          if (offBand >= 25) {
            const bandRetention = onBand / offBand;
            ok(
              bandRetention >= 0.88,
              `Twin tail (${side < 0 ? 'left' : 'right'}) band ${b} must have zero gaps (expected >= 88% retention, got ${(bandRetention * 100).toFixed(1)}%: ${offBand} -> ${onBand})`
            );
          }
        }
      }

      // Inject an open-air bridge jumping horizontally from the left tail across empty air behind the neck to the right tail
      const P = outOff.strands.pointsPerStrand;
      const bridge = new Float32Array(P * 3);
      for (let p = 0; p < P; p++) {
        const t = p / (P - 1);
        const wx = -0.13 + 0.26 * t;
        const wy = 1.4;
        const wz = -0.075;
        bridge[p * 3] = (wx + off[0]) * sc;
        bridge[p * 3 + 1] = (wy + off[1]) * sc;
        bridge[p * 3 + 2] = (wz + off[2]) * sc;
      }
      const polluted = appendSyntheticStrands(outOff.strands, [
        { points: bridge, markerId: -201 },
      ]);
      const cleaned = cleanInteriorMeshStrands(
        outOff.surface,
        outOff.volume,
        polluted
      );
      equal(
        hasStrandWithMarker(cleaned, -201),
        false,
        'cross-tail open-air bridge behind neck must be culled'
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Auto-Clean: Female Long Locks thick draped back curtain retains full rear coverage without a back bald patch',
  { timeout: 25000 },
  () => {
    const bust = buildThickDrapedBackLocksBust();
    try {
      const cfgOff = createDefaultPipelineConfig();
      cfgOff.trace.generationMethod = 'macroLocks';
      cfgOff.trace.strandCount = 4800;
      cfgOff.trace.underfillRefinement = 1.0;
      cfgOff.geometry.strandWidth = 0.007;
      cfgOff.trace.autoCleanInterior = false;

      const pipelineOff = new Mesh2HairPipeline();
      pipelineOff.setSource(bust.group, 'female-long-locks.glb');
      const outOff = pipelineOff.run(cfgOff);

      const cfgOn = structuredClone(cfgOff);
      cfgOn.trace.autoCleanInterior = true;
      const pipelineOn = new Mesh2HairPipeline();
      pipelineOn.setSource(bust.group, 'female-long-locks.glb');
      const outOn = pipelineOn.run(cfgOn);

      const rearZThresh =
        outOff.volume.semantics.craniumCenter[2] -
        outOff.volume.semantics.craniumRadii[2] * 0.45;
      const rearOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, _y, z) => z < rearZThresh
      );
      const rearOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, _y, z) => z < rearZThresh
      );

      const rearRetention =
        rearOn.matchingPoints / Math.max(1, rearOff.matchingPoints);
      ok(
        rearRetention >= 0.92,
        `Thick draped back hair curtain must not develop a back bald patch with Auto-Clean ON (expected >= 92% rear point retention, got ${(rearRetention * 100).toFixed(1)}%: ${rearOff.matchingPoints} -> ${rearOn.matchingPoints})`
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Hair Cards Export: clusters strands by lock and flow into tapered strips, bakes lossless Color+Alpha/Alpha/Flow/Depth PNG atlases, roundtrips masked .GLB into Three.js preview, and keeps 1:1 fitted Target Head scale',
  { timeout: 30000 },
  () => {
    // 1. Direct lossless PNG codec roundtrip validation
    const sampleW = 23;
    const sampleH = 19;
    const sampleRgba = new Uint8Array(sampleW * sampleH * 4);
    for (let i = 0; i < sampleRgba.length; i += 4) {
      sampleRgba[i] = (i * 37) & 0xff;
      sampleRgba[i + 1] = (i * 73 + 19) & 0xff;
      sampleRgba[i + 2] = (i * 113 + 91) & 0xff;
      sampleRgba[i + 3] = (i * 53 + 7) & 0xff;
    }
    const encodedPng = encodeRgbaToPng(sampleRgba, sampleW, sampleH);
    const decodedPng = decodePngToRgba(encodedPng);
    equal(decodedPng.width, sampleW);
    equal(decodedPng.height, sampleH);
    equal(decodedPng.rgba.length, sampleRgba.length);
    for (let i = 0; i < sampleRgba.length; i++) {
      equal(decodedPng.rgba[i], sampleRgba[i]);
    }

    // 2. Full pipeline -> LOD0 Reference Head -> fitted Target Head -> Hair Cards .GLB roundtrip
    const bust = buildTwinTailsBust();
    const refHead = buildCompatibleLod0Head({
      unitScale: 1,
      cranialScale: [1, 1, 1],
      worldOffsetMeters: [0, 1.62, 0],
    });
    const destHeadMeters = buildCompatibleLod0Head({
      unitScale: 1,
      cranialScale: [1.05, 1.04, 1.03],
      worldOffsetMeters: [0.08, 1.68, -0.05],
    });
    // Centimeter-authored target head (100x glTF coordinates, e.g. Y ~ 168 cm)
    const destHeadCentimeters = buildCompatibleLod0Head({
      unitScale: 100,
      cranialScale: [1.05, 1.04, 1.03],
      worldOffsetMeters: [0.08, 1.68, -0.05],
    });

    try {
      const cfg = createDefaultPipelineConfig();
      cfg.trace.strandCount = 1600;
      cfg.trace.segments = 14;

      const pipeline = new Mesh2HairPipeline();
      pipeline.setSource(bust.group, 'twin-tails-cards.glb');
      pipeline.run(cfg);

      const refSurf = pipeline.setReferenceHead(
        refHead.group,
        'ref-metahuman-lod0.glb'
      );
      ok(refSurf !== null, 'expected valid reference LOD0 surface');

      const tgtSurfM = pipeline.setTargetHead(
        destHeadMeters.group,
        'target-head-meters.glb'
      );
      ok(tgtSurfM !== null, 'expected valid meter-scale target head');

      const scalpOnly = createGroomExportFilter('scalpOnly');
      const transform = createDefaultGroomExportTransform();

      const cardsExportM = pipeline.exportHairCardsGlbBytes({
        geoConfig: cfg.geometry,
        hairCardsConfig: {
          targetCardCount: 96,
          atlasSize: 512,
          lengthSegments: 10,
          alphaCutoff: 0.34,
        },
        allowedGroups: scalpOnly,
        exportTransform: transform,
        unfittedLabel: false,
      });

      equal(cardsExportM.filename, 'twin-tails-cards-scalp-only-hair-cards.glb');
      ok(
        cardsExportM.metrics.cardCount >= 24 &&
          cardsExportM.metrics.cardCount <= 160,
        `expected clustered strip count near target budget, got ${cardsExportM.metrics.cardCount}`
      );
      equal(cardsExportM.metrics.atlasSize, 512);
      equal(cardsExportM.metrics.alphaCutoff, 0.34);

      // Inspect binary glTF 2.0 `.GLB` container and all 4 embedded PNG atlases
      const inspected = inspectHairCardsGlbBytes(cardsExportM.glbBytes);
      equal(inspected.version, 2);
      equal(inspected.images.length, 4);
      equal(inspected.alphaMode, 'MASK');
      equal(inspected.alphaCutoff, 0.34);
      equal(inspected.doubleSided, true);

      // Re-decode raw PNG bytes from each embedded `.GLB` image view
      const colorAlphaImg = decodePngToRgba(inspected.images[0].pngBytes);
      const alphaImg = decodePngToRgba(inspected.images[1].pngBytes);
      const flowImg = decodePngToRgba(inspected.images[2].pngBytes);
      const depthImg = decodePngToRgba(inspected.images[3].pngBytes);

      equal(colorAlphaImg.width, 512);
      equal(colorAlphaImg.height, 512);
      equal(alphaImg.width, 512);
      equal(flowImg.width, 512);
      equal(depthImg.width, 512);

      let opaquePixels = 0;
      let cutoutOrFeatheredPixelsNearHair = 0;
      let dilatedBorderPixels = 0;
      let validFlowVectors = 0;
      let minDepthVal = 255;
      let maxDepthVal = 0;
      let sumOpaqueR = 0;
      let sumOpaqueG = 0;
      let sumOpaqueB = 0;

      for (let i = 0; i < 512 * 512; i++) {
        const p = i * 4;
        const r = colorAlphaImg.rgba[p];
        const g = colorAlphaImg.rgba[p + 1];
        const b = colorAlphaImg.rgba[p + 2];
        const a = colorAlphaImg.rgba[p + 3];

        // Alpha atlas must match Color+Alpha's alpha channel
        equal(alphaImg.rgba[p], a);

        if (a >= 110) {
          opaquePixels++;
          sumOpaqueR += r;
          sumOpaqueG += g;
          sumOpaqueB += b;
          const fx = (flowImg.rgba[p] / 255) * 2 - 1;
          const fy = (flowImg.rgba[p + 1] / 255) * 2 - 1;
          const fLen = Math.hypot(fx, fy);
          if (fLen > 0.75 && fLen < 1.25) {
            validFlowVectors++;
          }
          const dv = depthImg.rgba[p];
          if (dv < minDepthVal) minDepthVal = dv;
          if (dv > maxDepthVal) maxDepthVal = dv;
        } else {
          if (a > 0 && a < 110) {
            cutoutOrFeatheredPixelsNearHair++;
          }
          if (a === 0 && r + g + b > 30) {
            // Zero-alpha pixel carrying dilated non-black hair RGB to prevent dark mipmap fringes
            dilatedBorderPixels++;
          }
        }
      }

      ok(
        opaquePixels > 4000,
        `expected > 4000 covered hair pixels in 512x512 atlas, got ${opaquePixels}`
      );
      ok(
        cutoutOrFeatheredPixelsNearHair + dilatedBorderPixels > 1200,
        `expected genuine serrated multi-fiber tip/margin alpha cutouts rather than 100% solid opaque rectangular sheets (feathered=${cutoutOrFeatheredPixelsNearHair}, dilated=${dilatedBorderPixels})`
      );
      ok(
        dilatedBorderPixels > 500,
        `expected 4px RGB edge dilation outside alpha mask, got ${dilatedBorderPixels} dilated pixels`
      );
      const meanOpaqueR = sumOpaqueR / Math.max(1, opaquePixels);
      const meanOpaqueG = sumOpaqueG / Math.max(1, opaquePixels);
      const meanOpaqueB = sumOpaqueB / Math.max(1, opaquePixels);
      ok(
        meanOpaqueR > meanOpaqueG &&
          meanOpaqueG > meanOpaqueB &&
          meanOpaqueR >= 55 &&
          meanOpaqueR <= 155,
        `baked chestnut hair color must remain rich dark brown rather than washed-out pale grey/white (mean sRGB = [${meanOpaqueR.toFixed(1)}, ${meanOpaqueG.toFixed(1)}, ${meanOpaqueB.toFixed(1)}])`
      );

      const gltfMat0 = (inspected.gltfJson.materials as any[])?.[0];
      ok(
        (gltfMat0?.pbrMetallicRoughness?.roughnessFactor ?? 0) >= 0.8,
        `Hair Cards GLB roughnessFactor must be >= 0.8 to prevent plastic specular washout (got ${gltfMat0?.pbrMetallicRoughness?.roughnessFactor})`
      );
      ok(
        (gltfMat0?.extensions?.KHR_materials_specular?.specularFactor ?? 1) <=
          0.3,
        `Hair Cards GLB KHR_materials_specular.specularFactor must be <= 0.3 to prevent dielectric Fresnel glare`
      );
      ok(
        validFlowVectors > opaquePixels * 0.95,
        `expected unit tangent directions in Flow PNG atlas (${validFlowVectors}/${opaquePixels})`
      );
      ok(
        maxDepthVal - minDepthVal >= 40,
        `expected non-flat relief in Depth PNG atlas (min=${minDepthVal}, max=${maxDepthVal})`
      );

      // Parse the actual emitted `.GLB` bytes back into a Three.js preview group (`parseHairCardsGlbToThreeGroup`)
      const parsedPreviewM = parseHairCardsGlbToThreeGroup(
        cardsExportM.glbBytes
      );
      try {
        const stdMat = parsedPreviewM.mesh
          .material as THREE.MeshStandardMaterial;
        equal(stdMat.alphaTest, 0.34);
        equal(stdMat.side, THREE.DoubleSide);
        equal(parsedPreviewM.colorAlphaTexture.colorSpace, THREE.SRGBColorSpace);

        // Also verify the WebGPU TSL anisotropic Hair Cards preview material (`createMaskedHairCardsPreviewMaterial`)
        const tslCardsPreview = parseHairCardsGlbToThreeGroup(
          cardsExportM.glbBytes,
          {
            createMaterial: (p) =>
              createMaskedHairCardsPreviewMaterial(p, cfg.shader),
          }
        );
        try {
          const tslMat = tslCardsPreview.mesh.material as THREE.Material;
          equal(tslMat.name, 'MaskedHairCardsTSLNodeMaterial');
          ok(
            Boolean(tslMat.userData?._hairTslUniforms),
            'expected TSL anisotropic hair uniform handles on masked Hair Cards preview material'
          );
        } finally {
          tslCardsPreview.dispose();
        }

        const geoM = parsedPreviewM.mesh.geometry;
        const posAttr = geoM.getAttribute('position') as THREE.BufferAttribute;
        const uvAttr = geoM.getAttribute('uv') as THREE.BufferAttribute;
        const idxAttr = geoM.getIndex()!;
        equal(idxAttr.count / 3, cardsExportM.metrics.triangleCount);

        // Verify all UVs lie cleanly in [0, 1] and no triangle bridges laterally across the entire head
        for (let i = 0; i < uvAttr.count; i++) {
          const u = uvAttr.getX(i);
          const v = uvAttr.getY(i);
          ok(u >= -1e-4 && u <= 1.0001 && v >= -1e-4 && v <= 1.0001);
        }

        let maxTriEdgeM = 0;
        let sumRootWidths = 0;
        let sumMidWidths = 0;
        let sumTipWidths = 0;
        const rowsPerCard = 10 + 1; // lengthSegments + 1
        const colsPerRow = 3; // V-cambered ribbon: left, center spine, right
        const vertsPerCard = rowsPerCard * colsPerRow;
        const cardCount = Math.floor(posAttr.count / vertsPerCard);
        equal(cardCount, cardsExportM.metrics.cardCount);

        for (let cIdx = 0; cIdx < cardCount; cIdx++) {
          const vBase = cIdx * vertsPerCard;
          const widthAtRow = (row: number) => {
            const iL = vBase + row * 3;
            const iR = vBase + row * 3 + 2;
            return Math.hypot(
              posAttr.getX(iR) - posAttr.getX(iL),
              posAttr.getY(iR) - posAttr.getY(iL),
              posAttr.getZ(iR) - posAttr.getZ(iL)
            );
          };
          sumRootWidths += widthAtRow(0);
          sumMidWidths += widthAtRow(4);
          sumTipWidths += widthAtRow(rowsPerCard - 1);
        }

        // Strips must taper cleanly at tips (`avgTipWidth < avgMidWidth * 0.72`)
        const avgMidW = sumMidWidths / Math.max(1, cardCount);
        const avgTipW = sumTipWidths / Math.max(1, cardCount);
        const avgRootW = sumRootWidths / Math.max(1, cardCount);
        ok(
          avgTipW < avgMidW * 0.72 && avgRootW < avgMidW,
          `card strips must taper cleanly toward tips and roots (root=${(avgRootW * 1000).toFixed(2)}mm, mid=${(avgMidW * 1000).toFixed(2)}mm, tip=${(avgTipW * 1000).toFixed(2)}mm)`
        );
        ok(
          avgMidW <= 0.017,
          `card strips must remain slender lock ribbons rather than wide rigid sheets (expected avgMidW <= 17mm, got ${(avgMidW * 1000).toFixed(2)}mm)`
        );

        for (let t = 0; t < idxAttr.count; t += 3) {
          const i0 = idxAttr.getX(t);
          const i1 = idxAttr.getX(t + 1);
          const i2 = idxAttr.getX(t + 2);
          const e01 = Math.hypot(
            posAttr.getX(i1) - posAttr.getX(i0),
            posAttr.getY(i1) - posAttr.getY(i0),
            posAttr.getZ(i1) - posAttr.getZ(i0)
          );
          const e12 = Math.hypot(
            posAttr.getX(i2) - posAttr.getX(i1),
            posAttr.getY(i2) - posAttr.getY(i1),
            posAttr.getZ(i2) - posAttr.getZ(i1)
          );
          maxTriEdgeM = Math.max(maxTriEdgeM, e01, e12);
        }
        ok(
          maxTriEdgeM < 0.14,
          `no card triangle may bridge across separate locks/sides of the head (max edge = ${(maxTriEdgeM * 100).toFixed(2)} cm)`
        );

        // Verify 1:1 fitted scale & alignment with meter-scale Target Head `.GLB`
        geoM.computeBoundingBox();
        const boxM = geoM.boundingBox!;
        const headCenterXM =
          0.5 * (destHeadMeters.boundsMin[0] + destHeadMeters.boundsMax[0]);
        const cardsCenterXM = 0.5 * (boxM.min.x + boxM.max.x);
        ok(
          Math.abs(cardsCenterXM - headCenterXM) < 0.025,
          `fitted Hair Cards X center (${cardsCenterXM.toFixed(3)} m) must align with Target Head X center (${headCenterXM.toFixed(3)} m)`
        );
        ok(
          Math.abs(boxM.max.y - destHeadMeters.boundsMax[1]) < 0.045,
          `fitted Hair Cards crown Y (${boxM.max.y.toFixed(3)} m) must match Target Head crown Y (${destHeadMeters.boundsMax[1].toFixed(3)} m)`
        );

        // 3. Now switch to the 100x centimeter-authored Target Head `.GLB` and verify Hair Cards `.GLB` keeps exact 100x fitted scale!
        const tgtSurfCm = pipeline.setTargetHead(
          destHeadCentimeters.group,
          'target-head-centimeters.glb'
        );
        ok(tgtSurfCm !== null, 'expected valid centimeter-scale target head');

        const cardsExportCm = pipeline.exportHairCardsGlbBytes({
          geoConfig: cfg.geometry,
          hairCardsConfig: {
            targetCardCount: 96,
            atlasSize: 512,
            lengthSegments: 10,
            alphaCutoff: 0.34,
          },
          allowedGroups: scalpOnly,
          exportTransform: transform,
          unfittedLabel: false,
        });
        const parsedPreviewCm = parseHairCardsGlbToThreeGroup(
          cardsExportCm.glbBytes
        );
        try {
          const geoCm = parsedPreviewCm.mesh.geometry;
          geoCm.computeBoundingBox();
          const boxCm = geoCm.boundingBox!;
          const spanRatioY =
            (boxCm.max.y - boxCm.min.y) /
            Math.max(1e-6, boxM.max.y - boxM.min.y);
          ok(
            Math.abs(spanRatioY - 100) < 0.5,
            `centimeter-authored Target Head must produce 100x scaled Hair Cards GLB matching native target units (got ratio ${spanRatioY.toFixed(3)})`
          );
          ok(
            Math.abs(boxCm.max.y - destHeadCentimeters.boundsMax[1]) < 4.5,
            `centimeter Hair Cards crown (${boxCm.max.y.toFixed(2)} cm) must match Target Head crown (${destHeadCentimeters.boundsMax[1].toFixed(2)} cm)`
          );
        } finally {
          parsedPreviewCm.dispose();
        }
      } finally {
        parsedPreviewM.dispose();
      }

      // 4. Project JSON persistence roundtrip for `exportDestination: 'hairCards'` & `hairCardsConfig`
      const doc = createProjectDocumentV1({
        sourceModelName: 'twin-tails-cards.glb',
        activeExample: null,
        activePreset: 'sculpted',
        config: cfg,
        manualOverrides: null,
        exportDestination: 'hairCards',
        exportSpace: 'ue5MetaHumanCentimeters',
        exportFilter: scalpOnly,
        exportTransform: transform,
        hairCardsConfig: {
          targetCardCount: 240,
          atlasSize: 2048,
          lengthSegments: 12,
          alphaCutoff: 0.42,
        },
        targetImportFrame: 'ue5InterchangeXZY',
        unfittedExportFrame: 'metaHumanApprox',
        referenceOverlayAdjustment: createDefaultReferenceOverlayAdjustment(),
        referenceAnchors: null,
      });
      const restored = parseProjectFromJsonString(
        serializeProjectToJsonString(doc)
      );
      equal(restored.exportDestination, 'hairCards');
      equal(restored.hairCardsConfig?.targetCardCount, 240);
      equal(restored.hairCardsConfig?.atlasSize, 2048);
      equal(restored.hairCardsConfig?.alphaCutoff, 0.42);
    } finally {
      bust.dispose();
      refHead.dispose();
      destHeadMeters.dispose();
      destHeadCentimeters.dispose();
    }
  }
);

test(
  'Physics 60Hz Manual Yaw Head-Local Drift: Twin Tails pins swept scalp & rear nape through ties (0 drift) while loose tail lengths & untied hair swing dynamically',
  { timeout: 45000 },
  () => {
    const twinBust = buildTwinTailsBust();
    const untiedBust = buildThickDrapedBackLocksBust();
    const simTwin = new ChaosHairSimulator();
    const simUntied = new ChaosHairSimulator();

    const napeGeo = new THREE.CylinderGeometry(
      0.048,
      0.044,
      0.075,
      20,
      8,
      false,
      Math.PI * 0.65,
      Math.PI * 0.7
    );
    napeGeo.translate(0, 1.525, -0.024);
    napeGeo.computeVertexNormals();
    const napeMat = new THREE.MeshStandardMaterial({
      color: HAIR_CHESTNUT,
      roughness: 0.65,
    });
    const napeMesh = new THREE.Mesh(napeGeo, napeMat);
    twinBust.group.add(napeMesh);
    twinBust.group.updateMatrixWorld(true);

    try {
      // --- Part A: Twin Tails (Tied Groom) under vigorous 60Hz Manual Yaw ---
      const twinPipeline = new Mesh2HairPipeline();
      let twinCfg = createDefaultPipelineConfig();
      twinCfg = applyPresetToConfig(twinCfg, 'sculpted');
      twinCfg.trace.generationMethod = 'macroLocks';
      twinCfg.trace.strandCount = 3000;
      twinCfg.trace.autoCleanInterior = true;

      twinPipeline.setSource(twinBust.group);
      const twinOut = twinPipeline.run(twinCfg);
      const twinCloud = twinOut.strands;
      const twinVol = twinPipeline.getVolume()!;

      simTwin.bind(twinCloud, twinVol);
      simTwin.attachGpuSkinning(twinOut.hairGeometry, twinCfg.geometry);

      equal(
        simTwin.isTiedGroom(),
        true,
        'Twin Tails must be detected as a tied hairstyle so swept scalp & rear nape pin rigidly through ties'
      );

      const pinEnds = simTwin.getStrandPinEnds();
      const S = twinCloud.strandCount;
      const P = twinCloud.pointsPerStrand;
      const activeMask = twinCloud.strandActive;

      // Verify GPU `aGuideBind` attribute disables guide displacement (`x === -1`) on every pinned vertex `p <= pinEnd`
      const bindAttr = twinOut.hairGeometry.getAttribute(
        'aGuideBind'
      ) as THREE.BufferAttribute;
      ok(Boolean(bindAttr), 'expected aGuideBind attribute on hairGeometry');
      const colsPerRing =
        twinCfg.geometry.geometryType === 'ribbons'
          ? 2
          : twinCfg.geometry.geometryType === 'vLocks' ||
              twinCfg.geometry.geometryType === 'strands'
            ? 3
            : 4;

      let fullPinnedScalpNapeStrands = 0;
      let rearNapePinnedStrands = 0;
      let tailDynamicStrands = 0;
      const cy = twinVol.semantics.craniumCenter[1];
      const cz = twinVol.semantics.craniumCenter[2];
      const crz = twinVol.semantics.craniumRadii[2];

      for (let s = 0; s < S; s++) {
        if (activeMask && activeMask[s] === 0) continue;
        if ((twinCloud.strandGroupIds[s] ?? 0) !== 0) continue;
        const pinS = pinEnds[s];
        const sBase = s * P * 3;
        const rootY = twinCloud.positions[sBase + 1];
        const rootZ = twinCloud.positions[sBase + 2];

        if (pinS >= P - 1) {
          fullPinnedScalpNapeStrands++;
          if (rootZ < cz - crz * 0.28 && rootY < cy) {
            rearNapePinnedStrands++;
          }
        } else {
          tailDynamicStrands++;
        }

        for (let p = 0; p < P; p++) {
          const ringVert = (s * P + p) * colsPerRing;
          const g0 = bindAttr.getX(ringVert);
          if (p <= pinS) {
            equal(
              g0,
              -1,
              `GPU aGuideBind.x must be -1 for pinned vertex (s=${s}, p=${p}, pinEnd=${pinS})`
            );
          } else {
            ok(
              g0 >= 0,
              `GPU aGuideBind.x must reference an active guide for loose tail vertex (s=${s}, p=${p}, pinEnd=${pinS})`
            );
          }
        }
      }

      ok(
        fullPinnedScalpNapeStrands >= 40 && rearNapePinnedStrands >= 12,
        `expected swept scalp & posterior nape strands to be pinned (fullPinned=${fullPinnedScalpNapeStrands}, rearNape=${rearNapePinnedStrands})`
      );
      ok(
        tailDynamicStrands >= 60,
        `expected loose hanging twin-tail strands to remain dynamic past ties (got ${tailDynamicStrands})`
      );

      // Step 120 frames at 60Hz (`dt = 1/60`) in `manualDrag` mode with vigorous head yaw sweeps
      const physCfg = createDefaultChaosPhysicsConfig();
      physCfg.enabled = true;
      physCfg.headMotion = 'manualDrag';
      physCfg.windStrength = 0;

      const restPos = twinCloud.positions;
      const invScaleMeters =
        1 / Math.max(1e-6, twinOut.surface.normalizationScale);
      const invQuat = new THREE.Quaternion();
      const tmpLocal = new THREE.Vector3();

      let maxNapeAndSweptDriftMeters = 0;
      let maxTiePrefixDriftMeters = 0;
      let maxLooseTailSwingMeters = 0;

      for (let frame = 0; frame < 120; frame++) {
        const yawRad = Math.sin((frame + 1) * 0.24) * 0.68;
        simTwin.setManualHeadAngles(yawRad, 0);
        simTwin.step(1 / 60, physCfg, twinOut.hairGeometry, twinCfg.geometry);

        const { pivot, translation, quaternion } = simTwin.getHeadTransform();
        invQuat.copy(quaternion).invert();
        const defPos = simTwin.getDeformedStrandPositions();

        for (let s = 0; s < S; s++) {
          if (activeMask && activeMask[s] === 0) continue;
          if ((twinCloud.strandGroupIds[s] ?? 0) !== 0) continue;
          const pinS = pinEnds[s];
          const sBase = s * P * 3;

          for (let p = 0; p < P; p++) {
            const idx = sBase + p * 3;
            const wx = defPos[idx];
            const wy = defPos[idx + 1];
            const wz = defPos[idx + 2];
            ok(
              Number.isFinite(wx) && Number.isFinite(wy) && Number.isFinite(wz),
              `non-finite physics vertex at frame=${frame}, s=${s}, p=${p}`
            );

            // Transform world vertex back into head-local space:
            // p_local = invQuat * (p_world - pivot - translation) + pivot
            tmpLocal
              .set(
                wx - pivot[0] - translation.x,
                wy - pivot[1] - translation.y,
                wz - pivot[2] - translation.z
              )
              .applyQuaternion(invQuat);
            const lx = tmpLocal.x + pivot[0];
            const ly = tmpLocal.y + pivot[1];
            const lz = tmpLocal.z + pivot[2];

            const driftMeters =
              Math.hypot(
                lx - restPos[idx],
                ly - restPos[idx + 1],
                lz - restPos[idx + 2]
              ) * invScaleMeters;

            if (pinS >= P - 1) {
              if (driftMeters > maxNapeAndSweptDriftMeters) {
                maxNapeAndSweptDriftMeters = driftMeters;
              }
            } else if (p <= pinS) {
              if (driftMeters > maxTiePrefixDriftMeters) {
                maxTiePrefixDriftMeters = driftMeters;
              }
            } else if (driftMeters > maxLooseTailSwingMeters) {
              maxLooseTailSwingMeters = driftMeters;
            }
          }
        }
      }

      ok(
        maxNapeAndSweptDriftMeters < 0.00005,
        `rear nape & swept scalp hair must have ~0 head-local drift during 60Hz manual yaw (got ${(maxNapeAndSweptDriftMeters * 1000).toFixed(4)} mm)`
      );
      ok(
        maxTiePrefixDriftMeters < 0.00005,
        `swept hair upstream of ties (p <= pinEnd) must have ~0 head-local drift during 60Hz manual yaw (got ${(maxTiePrefixDriftMeters * 1000).toFixed(4)} mm)`
      );
      ok(
        maxLooseTailSwingMeters > 0.025,
        `loose twin-tail lengths beyond ties must swing dynamically under 60Hz manual yaw (expected > 25 mm excursion, got ${(maxLooseTailSwingMeters * 1000).toFixed(2)} mm)`
      );

      twinOut.hairGeometry.dispose();

      // --- Part B: Untied Loose Hair (Female Long Locks draped curtain) remains dynamic ---
      const untiedPipeline = new Mesh2HairPipeline();
      let untiedCfg = createDefaultPipelineConfig();
      untiedCfg = applyPresetToConfig(untiedCfg, 'sculpted');
      untiedCfg.trace.generationMethod = 'macroLocks';
      untiedCfg.trace.strandCount = 2400;
      untiedCfg.trace.autoCleanInterior = true;

      untiedPipeline.setSource(untiedBust.group);
      const untiedOut = untiedPipeline.run(untiedCfg);
      const untiedCloud = untiedOut.strands;
      const untiedVol = untiedPipeline.getVolume()!;

      simUntied.bind(untiedCloud, untiedVol);
      equal(
        simUntied.isTiedGroom(),
        false,
        'Untied draped hair (Female Long Locks) must NOT be classified as a tied hairstyle'
      );

      const untiedRest = untiedCloud.positions;
      const untiedInvScaleM =
        1 / Math.max(1e-6, untiedOut.surface.normalizationScale);
      const uS = untiedCloud.strandCount;
      const uP = untiedCloud.pointsPerStrand;
      const uActive = untiedCloud.strandActive;
      const uCz = untiedVol.semantics.craniumCenter[2];
      let maxUntiedRearSwingMeters = 0;

      for (let frame = 0; frame < 90; frame++) {
        const yawRad = Math.sin((frame + 1) * 0.24) * 0.68;
        simUntied.setManualHeadAngles(yawRad, 0);
        simUntied.step(
          1 / 60,
          physCfg,
          untiedOut.hairGeometry,
          untiedCfg.geometry
        );

        const { pivot, translation, quaternion } = simUntied.getHeadTransform();
        invQuat.copy(quaternion).invert();
        const defPos = simUntied.getDeformedStrandPositions();

        for (let s = 0; s < uS; s++) {
          if (uActive && uActive[s] === 0) continue;
          if ((untiedCloud.strandGroupIds[s] ?? 0) !== 0) continue;
          const sBase = s * uP * 3;
          if (untiedRest[sBase + 2] >= uCz) continue; // measure rear strands

          const tipIdx = sBase + (uP - 1) * 3;
          tmpLocal
            .set(
              defPos[tipIdx] - pivot[0] - translation.x,
              defPos[tipIdx + 1] - pivot[1] - translation.y,
              defPos[tipIdx + 2] - pivot[2] - translation.z
            )
            .applyQuaternion(invQuat);
          const lx = tmpLocal.x + pivot[0];
          const ly = tmpLocal.y + pivot[1];
          const lz = tmpLocal.z + pivot[2];

          const swingM =
            Math.hypot(
              lx - untiedRest[tipIdx],
              ly - untiedRest[tipIdx + 1],
              lz - untiedRest[tipIdx + 2]
            ) * untiedInvScaleM;
          if (swingM > maxUntiedRearSwingMeters) {
            maxUntiedRearSwingMeters = swingM;
          }
        }
      }

      ok(
        maxUntiedRearSwingMeters > 0.025,
        `untied rear locks must remain dynamic during 60Hz manual yaw (expected > 25 mm excursion, got ${(maxUntiedRearSwingMeters * 1000).toFixed(2)} mm)`
      );

      untiedOut.hairGeometry.dispose();
    } finally {
      simTwin.dispose();
      simUntied.dispose();
      napeGeo.dispose();
      napeMat.dispose();
      twinBust.dispose();
      untiedBust.dispose();
    }
  }
);

/**
 * Builds a Cuffed Twin Tails bust matching the real-GLB rear review triptych:
 * - Attached posterior & retro-auricular lower-nape hair cap extending down to `Y = 1.502` above the bare green neck,
 * - Two slanted cyan scrunchies (`CUFF_CYAN`) seated on the upper-lateral occiput (`X = ±0.104, Y = 1.622, Z = -0.056`),
 * - Two S-wave ponytails arching smoothly outward from the cuffs (`Y = 1.634` shoulder arch) down to `Y = 1.22`.
 */
function buildCuffedTwinTailsWithLowerNapeBust(): {
  group: THREE.Group;
  cuffCenters: [[number, number, number], [number, number, number]];
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();

  // Lower-nape & retro-auricular attached scalp extension (`Y = 1.502 .. 1.585`, wrapping back of skull/upper neck)
  const napeCap = new THREE.CylinderGeometry(
    0.068,
    0.054,
    0.084,
    28,
    10,
    false,
    Math.PI * 0.56,
    Math.PI * 0.88
  );
  napeCap.translate(0, 1.544, -0.026);
  napeCap.computeVertexNormals();
  addMeshPart(group, disposables, napeCap, HAIR_CHESTNUT);

  const cuffCenters: [[number, number, number], [number, number, number]] = [
    [-0.104, 1.622, -0.056],
    [0.104, 1.622, -0.056],
  ];

  const topY = 1.632;
  const botY = 1.22;
  const h = topY - botY;

  for (const side of [-1, 1] as const) {
    // Slanted cyan scrunchie seated between lateral skull and ponytail shoulder
    const cuffGeo = new THREE.CylinderGeometry(0.025, 0.025, 0.02, 22, 3, false);
    cuffGeo.rotateZ(-side * 1.18);
    cuffGeo.rotateY(-side * 0.36);
    addMeshPart(
      group,
      disposables,
      cuffGeo,
      CUFF_CYAN,
      side < 0 ? cuffCenters[0] : cuffCenters[1]
    );

    // Smooth S-wave ponytail emerging outward through the cuff mouth and draping down
    const tailGeo = new THREE.CylinderGeometry(0.031, 0.019, h, 24, 42, false);
    const pos = tailGeo.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      const yLocal = pos.getY(i);
      let z = pos.getZ(i);
      const t = (0.5 * h - yLocal) / h; // 0 at cuff exit -> 1 at tip

      const cuffPinch = 1 - 0.22 * Math.exp(-Math.pow(t / 0.075, 2));
      const shoulderLift = 0.014 * Math.sin(Math.min(1, t / 0.18) * Math.PI);
      const outwardArch =
        0.106 +
        0.048 * Math.sin(Math.min(1, t * 1.15) * Math.PI * 0.72) +
        0.013 * Math.sin(t * Math.PI * 3.2);
      const sWaveZ =
        -0.058 -
        0.024 * Math.sin(Math.min(1, t * 1.2) * Math.PI * 0.75) +
        0.008 * Math.cos(t * Math.PI * 3.0);

      x = x * cuffPinch + side * outwardArch;
      const yWorld = yLocal + (topY + botY) * 0.5 + shoulderLift;
      z = z * cuffPinch + sWaveZ;
      pos.setXYZ(i, x, yWorld, z);
    }
    addMeshPart(group, disposables, tailGeo, HAIR_CHESTNUT);
  }

  group.updateMatrixWorld(true);
  return {
    group,
    cuffCenters,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Builds a Single High-Occipital Scrunchie Rear Braid bust matching `braidReview17.png`:
 * - Attached retro-auricular (behind-ear) and lower-nape hair extending down to `Y = 1.502`,
 * - High occipital cyan scrunchie (`CUFF_CYAN`) seated directly on the back of the skull (`[0, 1.586, -0.116]`),
 * - S-woven braid hanging down through a lower cyan cuff (`[0, 1.305, -0.146]`) into a lower brush (`Y = 1.205`).
 */
function buildHighOccipitalScrunchieBraidBust(): {
  group: THREE.Group;
  upperScrunchieCenter: [number, number, number];
  lowerCuffY: number;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();

  // Retro-auricular (behind-ear) & lower-nape attached hair cap (`Y = 1.502 .. 1.588`)
  const napeBehindEarCap = new THREE.CylinderGeometry(
    0.074,
    0.056,
    0.086,
    30,
    10,
    false,
    Math.PI * 0.52,
    Math.PI * 0.96
  );
  napeBehindEarCap.translate(0, 1.545, -0.022);
  napeBehindEarCap.computeVertexNormals();
  addMeshPart(group, disposables, napeBehindEarCap, HAIR_CHESTNUT);

  const upperScrunchieCenter: [number, number, number] = [0, 1.586, -0.116];
  const lowerCuffY = 1.305;

  // High occipital cyan scrunchie tilted along the braid emergence angle
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.028, 0.028, 0.022, 22, 3, false),
    CUFF_CYAN,
    upperScrunchieCenter,
    [1, 1, 1],
    0.62
  );

  // S-woven braid emerging from the occipital scrunchie down through the lower cuff to the brush tip
  const plaitTopY = 1.588;
  const plaitBotY = 1.205;
  const plaitH = plaitTopY - plaitBotY;
  const plaitGeo = new THREE.CylinderGeometry(
    0.031,
    0.025,
    plaitH,
    24,
    48,
    false
  );
  const pPos = plaitGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pPos.count; i++) {
    let x = pPos.getX(i);
    const yWorld = pPos.getY(i) + (plaitTopY + plaitBotY) * 0.5;
    let z = pPos.getZ(i);
    const t = (plaitTopY - yWorld) / plaitH;

    const dTop = Math.abs(yWorld - upperScrunchieCenter[1]);
    const dLow = Math.abs(yWorld - lowerCuffY);
    const pinch =
      1 -
      0.24 * Math.exp(-Math.pow(dTop / 0.02, 2)) -
      0.26 * Math.exp(-Math.pow(dLow / 0.018, 2));
    const lobeWave = 1 + 0.16 * Math.sin(t * Math.PI * 12);
    const brushFlare =
      yWorld < lowerCuffY
        ? 1 +
          0.34 *
            Math.sin(
              ((lowerCuffY - yWorld) / (lowerCuffY - plaitBotY)) * Math.PI
            )
        : 1;

    x =
      x * pinch * lobeWave * brushFlare + 0.006 * Math.sin(t * Math.PI * 9.0);
    const centerZ =
      -0.118 - 0.032 * Math.sin(Math.min(1, t * 1.25) * Math.PI * 0.8);
    z = z * pinch * brushFlare + centerZ;
    pPos.setXYZ(i, x, yWorld, z);
  }
  addMeshPart(group, disposables, plaitGeo, HAIR_CHESTNUT);

  // Lower cyan cuff near the braid tip
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.027, 0.027, 0.022, 22, 3, false),
    CUFF_CYAN,
    [0, lowerCuffY, -0.146]
  );

  group.updateMatrixWorld(true);
  return {
    group,
    upperScrunchieCenter,
    lowerCuffY,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

function measurePostCuffEmergenceAnglesDeg(
  positions: Float32Array,
  cloud: TracedStrandCloud,
  pinEnds: Int16Array
): {
  sampleCount: number;
  meanDeg: number;
  p95Deg: number;
  sharpBuckleCount: number;
} {
  const S = cloud.strandCount;
  const P = cloud.pointsPerStrand;
  const active = cloud.strandActive;
  const angles: number[] = [];
  let sharpBuckleCount = 0;

  for (let s = 0; s < S; s++) {
    if (active && active[s] === 0) continue;
    if ((cloud.strandGroupIds[s] ?? 0) !== 0) continue;
    const pinS = pinEnds[s];
    if (pinS >= P - 3) continue; // Only measure dynamic free-tail/braid strands

    const sBase = s * P * 3;
    const pStart = Math.max(1, pinS);
    const pEnd = Math.min(P - 2, pinS + 6);
    for (let p = pStart; p <= pEnd; p++) {
      const i0 = sBase + (p - 1) * 3;
      const i1 = sBase + p * 3;
      const i2 = sBase + (p + 1) * 3;
      const ax = positions[i1] - positions[i0];
      const ay = positions[i1 + 1] - positions[i0 + 1];
      const az = positions[i1 + 2] - positions[i0 + 2];
      const bx = positions[i2] - positions[i1];
      const by = positions[i2 + 1] - positions[i1 + 1];
      const bz = positions[i2 + 2] - positions[i1 + 2];
      const la = Math.hypot(ax, ay, az);
      const lb = Math.hypot(bx, by, bz);
      if (la < 1e-5 || lb < 1e-5) continue;
      const cosA = Math.max(
        -1,
        Math.min(1, (ax * bx + ay * by + az * bz) / (la * lb))
      );
      const deg = (Math.acos(cosA) * 180) / Math.PI;
      angles.push(deg);
      if (deg > 52) sharpBuckleCount++;
    }
  }

  if (angles.length === 0) {
    return { sampleCount: 0, meanDeg: 0, p95Deg: 0, sharpBuckleCount: 0 };
  }
  angles.sort((a, b) => a - b);
  const sum = angles.reduce((acc, v) => acc + v, 0);
  const p95 = angles[Math.min(angles.length - 1, Math.floor(angles.length * 0.95))];
  return {
    sampleCount: angles.length,
    meanDeg: sum / angles.length,
    p95Deg: p95,
    sharpBuckleCount,
  };
}

test(
  'Tied Hair Rest & 60Hz Motion: Cuffed Twin Tails routes lower nape outward & upward into scrunchies without neck spikes and keeps free tails un-kinked at rest and in motion',
  { timeout: 55000 },
  () => {
    const bust = buildCuffedTwinTailsWithLowerNapeBust();
    const sim = new ChaosHairSimulator();
    try {
      for (const autoClean of [false, true]) {
        const pipeline = new Mesh2HairPipeline();
        let cfg = createDefaultPipelineConfig();
        cfg = applyPresetToConfig(cfg, 'sculpted');
        cfg.trace.generationMethod = 'macroLocks';
        cfg.trace.strandCount = 3600;
        cfg.trace.autoCleanInterior = autoClean;

        pipeline.setSource(bust.group);
        const out = pipeline.run(cfg);
        const cloud = out.strands;
        const vol = pipeline.getVolume()!;
        const invScaleM = 1 / Math.max(1e-6, out.surface.normalizationScale);
        const toWorldPos = (idx: number): [number, number, number] => [
          cloud.positions[idx] * invScaleM - out.surface.normalizationOffset[0],
          cloud.positions[idx + 1] * invScaleM -
            out.surface.normalizationOffset[1],
          cloud.positions[idx + 2] * invScaleM -
            out.surface.normalizationOffset[2],
        ];

        try {
          equal(
            vol.tiedGatherHubs?.length,
            2,
            `Cuffed Twin Tails (autoClean=${autoClean}) must detect 2 bilateral tiedGatherHubs`
          );

          sim.bind(cloud, vol);
          sim.attachGpuSkinning(out.hairGeometry, cfg.geometry);
          equal(sim.isTiedGroom(), true);

          const pinEnds = sim.getStrandPinEnds();
          const S = cloud.strandCount;
          const P = cloud.pointsPerStrand;
          const active = cloud.strandActive;

          let lowerNapeCount = 0;
          let lowerNapeUpAndOutCount = 0;
          let medialNeckSpikeVerts = 0;
          let crossPartViolations = 0;
          let crownRearCoverageCount = 0;

          for (let s = 0; s < S; s++) {
            if (active && active[s] === 0) continue;
            if ((cloud.strandGroupIds[s] ?? 0) !== 0) continue;
            const sBase = s * P * 3;
            const [rx, ry, rz] = toWorldPos(sBase);
            const [tx, ty, tz] = toWorldPos(sBase + (P - 1) * 3);
            const pMid = Math.min(P - 1, Math.max(3, Math.floor(P * 0.45)));
            const [mx, my] = toWorldPos(sBase + pMid * 3);

            // Upper posterior crown coverage check (`Y > 1.65, Z < -0.04`)
            if (ry > 1.65 && rz < -0.04 && Math.abs(rx) < 0.055) {
              crownRearCoverageCount++;
            }

            // Posterior sagittal parting check on attached scalp strands
            if (pinEnds[s] >= P - 1 && rz < -0.03 && Math.abs(rx) > 0.016) {
              if (rx < 0 && tx > 0.035) crossPartViolations++;
              if (rx > 0 && tx < -0.035) crossPartViolations++;
            }

            // Actual lower nape region (`Y < 1.555`, posterior `Z < -0.045`, between ears `|X| < 0.068`)
            if (ry < 1.555 && ry > 1.495 && rz < -0.045 && Math.abs(rx) < 0.068) {
              lowerNapeCount++;
              const chordX = tx - rx;
              const chordY = ty - ry;
              const chordZ = tz - rz;
              const chordLen = Math.hypot(chordX, chordY, chordZ);
              if (chordLen < 0.015) {
                const invL = 1 / Math.max(1e-6, chordLen);
                const uy = chordY * invL;
                const ux =
                  Math.abs(rx) > 0.008
                    ? chordX * invL * Math.sign(rx)
                    : Math.abs(chordX) * invL;
                if (uy > 0.35 && ux > 0.22) {
                  lowerNapeUpAndOutCount++;
                }
              } else {
                const dy = Math.max(ty - ry, my - ry);
                const dx =
                  Math.abs(rx) > 0.008
                    ? (tx - rx) * Math.sign(rx)
                    : Math.abs(tx - rx);
                const mxOut =
                  Math.abs(rx) > 0.008
                    ? (mx - rx) * Math.sign(rx)
                    : Math.abs(mx - rx);
                if (dy > 0.008 && Math.max(dx, mxOut) > 0.006) {
                  lowerNapeUpAndOutCount++;
                }
              }
            }

            // Zero downward neck spikes in the bare posterior neck corridor (`Y < 1.482`, `|X| < 0.062`, `Z < -0.015`)
            for (let p = 0; p < P; p++) {
              const [vx, vy, vz] = toWorldPos(sBase + p * 3);
              if (vy < 1.482 && Math.abs(vx) < 0.062 && vz < -0.015) {
                medialNeckSpikeVerts++;
              }
            }
          }

          ok(
            crownRearCoverageCount >= 35,
            `expected full upper posterior crown coverage on Twin Tails (autoClean=${autoClean}, got ${crownRearCoverageCount})`
          );
          ok(
            lowerNapeCount >= 16,
            `expected populated lower-nape strands on Twin Tails (autoClean=${autoClean}, got ${lowerNapeCount})`
          );
          const lowerNapeUpRatio = lowerNapeUpAndOutCount / lowerNapeCount;
          ok(
            lowerNapeUpRatio >= 0.85,
            `actual lower-nape strands must sweep upward & outward toward bilateral scrunchies (autoClean=${autoClean}, ratio=${(lowerNapeUpRatio * 100).toFixed(1)}%, ${lowerNapeUpAndOutCount}/${lowerNapeCount})`
          );
          equal(
            medialNeckSpikeVerts,
            0,
            `Twin Tails must have zero downward neck spikes below the nape hairline (autoClean=${autoClean}, got ${medialNeckSpikeVerts})`
          );
          equal(
            crossPartViolations,
            0,
            `Posterior sagittal part on Twin Tails must keep left/right scalp strands on their ipsilateral side (got ${crossPartViolations})`
          );

          // Rest-pose post-cuff free-tail smoothness (zero post-cuff kink!)
          const restAngles = measurePostCuffEmergenceAnglesDeg(
            cloud.positions,
            cloud,
            pinEnds
          );
          ok(
            restAngles.sampleCount >= 120 &&
              restAngles.meanDeg < 16 &&
              restAngles.p95Deg < 28 &&
              restAngles.sharpBuckleCount === 0,
            `Rest free ponytails must emerge in smooth arcs without post-cuff kinks (autoClean=${autoClean}, mean=${restAngles.meanDeg.toFixed(2)}°, p95=${restAngles.p95Deg.toFixed(2)}°, buckles=${restAngles.sharpBuckleCount})`
          );

          // 60Hz manual yaw test on autoClean=false pass: zero scalp/nape drift + smooth un-kinked dynamic ponytail arcs
          if (!autoClean) {
            const physCfg = createDefaultChaosPhysicsConfig();
            physCfg.enabled = true;
            physCfg.headMotion = 'manualDrag';
            physCfg.windStrength = 0;

            const invQuat = new THREE.Quaternion();
            const tmpLocal = new THREE.Vector3();
            let maxPinnedDriftM = 0;
            let maxTailSwingM = 0;
            let worstMotionMeanDeg = 0;
            let worstMotionP95Deg = 0;
            let totalMotionBuckles = 0;

            for (let frame = 0; frame < 90; frame++) {
              const yawRad = Math.sin((frame + 1) * 0.24) * 0.68;
              sim.setManualHeadAngles(yawRad, 0);
              sim.step(1 / 60, physCfg, out.hairGeometry, cfg.geometry);

              const defPos = sim.getDeformedStrandPositions();
              const motionAngles = measurePostCuffEmergenceAnglesDeg(
                defPos,
                cloud,
                pinEnds
              );
              if (motionAngles.meanDeg > worstMotionMeanDeg) {
                worstMotionMeanDeg = motionAngles.meanDeg;
              }
              if (motionAngles.p95Deg > worstMotionP95Deg) {
                worstMotionP95Deg = motionAngles.p95Deg;
              }
              totalMotionBuckles += motionAngles.sharpBuckleCount;

              const { pivot, translation, quaternion } = sim.getHeadTransform();
              invQuat.copy(quaternion).invert();

              for (let s = 0; s < S; s++) {
                if (active && active[s] === 0) continue;
                if ((cloud.strandGroupIds[s] ?? 0) !== 0) continue;
                const pinS = pinEnds[s];
                const sBase = s * P * 3;
                for (let p = 0; p < P; p++) {
                  const idx = sBase + p * 3;
                  tmpLocal
                    .set(
                      defPos[idx] - pivot[0] - translation.x,
                      defPos[idx + 1] - pivot[1] - translation.y,
                      defPos[idx + 2] - pivot[2] - translation.z
                    )
                    .applyQuaternion(invQuat);
                  const driftM =
                    Math.hypot(
                      tmpLocal.x + pivot[0] - cloud.positions[idx],
                      tmpLocal.y + pivot[1] - cloud.positions[idx + 1],
                      tmpLocal.z + pivot[2] - cloud.positions[idx + 2]
                    ) * invScaleM;
                  if (p <= pinS) {
                    if (driftM > maxPinnedDriftM) maxPinnedDriftM = driftM;
                  } else if (driftM > maxTailSwingM) {
                    maxTailSwingM = driftM;
                  }
                }
              }
            }

            ok(
              maxPinnedDriftM < 0.00005,
              `Pinned swept scalp & lower nape on Cuffed Twin Tails must stay < 0.05 mm drift under 60Hz yaw (got ${(maxPinnedDriftM * 1000).toFixed(4)} mm)`
            );
            ok(
              maxTailSwingM > 0.025,
              `Free ponytails on Cuffed Twin Tails must swing > 25 mm under 60Hz yaw (got ${(maxTailSwingM * 1000).toFixed(2)} mm)`
            );
            ok(
              worstMotionMeanDeg < 18.5 &&
                worstMotionP95Deg < 33 &&
                totalMotionBuckles === 0,
              `Free ponytails must keep smooth un-kinked post-cuff arcs through 60Hz motion (worstMean=${worstMotionMeanDeg.toFixed(2)}°, worstP95=${worstMotionP95Deg.toFixed(2)}°, buckles=${totalMotionBuckles})`
            );
          }
        } finally {
          out.hairGeometry.dispose();
        }
      }
    } finally {
      sim.dispose();
      bust.dispose();
    }
  }
);

test(
  'Tied Hair Rest & 60Hz Motion: High-Occipital Scrunchie Rear Braid sweeps behind-ear & lower nape upward into scrunchie without spikes while preserving S-woven braid & untied invariance',
  { timeout: 55000 },
  () => {
    const braidBust = buildHighOccipitalScrunchieBraidBust();
    const untiedBust = buildThickDrapedBackLocksBust();
    const sim = new ChaosHairSimulator();
    try {
      for (const autoClean of [false, true]) {
        const pipeline = new Mesh2HairPipeline();
        let cfg = createDefaultPipelineConfig();
        cfg = applyPresetToConfig(cfg, 'sculpted');
        cfg.trace.generationMethod = 'macroLocks';
        cfg.trace.strandCount = 3600;
        cfg.trace.autoCleanInterior = autoClean;

        pipeline.setSource(braidBust.group);
        const out = pipeline.run(cfg);
        const cloud = out.strands;
        const vol = pipeline.getVolume()!;
        const invScaleM = 1 / Math.max(1e-6, out.surface.normalizationScale);
        const toWorldPos = (idx: number): [number, number, number] => [
          cloud.positions[idx] * invScaleM - out.surface.normalizationOffset[0],
          cloud.positions[idx + 1] * invScaleM -
            out.surface.normalizationOffset[1],
          cloud.positions[idx + 2] * invScaleM -
            out.surface.normalizationOffset[2],
        ];

        try {
          equal(
            vol.tiedGatherHubs?.length,
            1,
            `High-Occipital Scrunchie Braid (autoClean=${autoClean}) must detect 1 rear tiedGatherHub`
          );
          equal(vol.tiedGatherHubs?.[0]?.side, 'rear');

          sim.bind(cloud, vol);
          sim.attachGpuSkinning(out.hairGeometry, cfg.geometry);
          equal(sim.isTiedGroom(), true);

          const pinEnds = sim.getStrandPinEnds();
          const S = cloud.strandCount;
          const P = cloud.pointsPerStrand;
          const active = cloud.strandActive;

          const [scX, scY, scZ] = braidBust.upperScrunchieCenter;
          let behindEarAndNapeCount = 0;
          let behindEarAndNapeUpBackCount = 0;
          let neckAndBehindEarSpikeVerts = 0;
          let midBraidStrands = 0;
          let lowerBrushStrands = 0;
          let scalpThroughTieToBraidCount = 0;
          let tieApproachReversalStrands = 0;
          let exposedBelowTieShelfRoots = 0;

          for (let s = 0; s < S; s++) {
            if (active && active[s] === 0) continue;
            if ((cloud.strandGroupIds[s] ?? 0) !== 0) continue;
            const sBase = s * P * 3;
            const [rx, ry, rz] = toWorldPos(sBase);
            const [tx, ty, tz] = toWorldPos(sBase + (P - 1) * 3);

            // Detect flat-cut disconnected upper-braid roots sticking out immediately below the top cyan scrunchie
            if (
              ry < scY - 0.008 &&
              ry > scY - 0.055 &&
              rz < -0.106 &&
              Math.hypot(rx - scX, ry - scY, rz - scZ) > 0.028
            ) {
              exposedBelowTieShelfRoots++;
            }

            let arcLenM = 0;
            let peakPreTieY = ry;
            let minPreTieZ = rz;
            let passesUnderTopTie = false;
            let hitsMidBraid = false;
            let hitsLowerBrush = false;
            let hasApproachReversal = false;
            let prevVx = rx;
            let prevVy = ry;
            let prevVz = rz;

            for (let p = 0; p < P; p++) {
              const [vx, vy, vz] = toWorldPos(sBase + p * 3);
              if (p > 0) {
                const segDx = vx - prevVx;
                const segDy = vy - prevVy;
                const segDz = vz - prevVz;
                const segL = Math.hypot(segDx, segDy, segDz);
                arcLenM += segL;

                // Check for 180-deg bunching/reversal right ahead of the top cyan scrunchie
                const dToSc = Math.hypot(prevVx - scX, prevVy - scY, prevVz - scZ);
                if (
                  prevVz > scZ + 0.008 &&
                  dToSc > 0.014 &&
                  dToSc < 0.045 &&
                  segL > 1e-4
                ) {
                  const toScX = (scX - prevVx) / dToSc;
                  const toScY = (scY - prevVy) / dToSc;
                  const toScZ = (scZ - prevVz) / dToSc;
                  const approachCos =
                    (segDx * toScX + segDy * toScY + segDz * toScZ) / segL;
                  if (approachCos < -0.45) {
                    hasApproachReversal = true;
                  }
                }
                prevVx = vx;
                prevVy = vy;
                prevVz = vz;
              }

              const dScVert = Math.hypot(vx - scX, vy - scY, vz - scZ);
              if (dScVert <= 0.028) {
                passesUnderTopTie = true;
              }
              if (!passesUnderTopTie || vz >= scZ - 0.015) {
                if (vy > peakPreTieY) peakPreTieY = vy;
                if (vz < minPreTieZ) minPreTieZ = vz;
              }

              // Zero hanging spikes below nape hairline (`Y < 1.482`) in the neck / behind-ear zone ahead of the braid (`Z > -0.098`)
              if (vy < 1.482 && vz > -0.098 && Math.abs(vx) < 0.095) {
                neckAndBehindEarSpikeVerts++;
              }
              if (vy < 1.47 && vy > 1.38 && vz < -0.105) hitsMidBraid = true;
              if (vy < braidBust.lowerCuffY - 0.025 && vz < -0.105) {
                hitsLowerBrush = true;
              }
            }

            if (hasApproachReversal) {
              tieApproachReversalStrands++;
            }
            if (
              rz > -0.102 &&
              passesUnderTopTie &&
              ty < scY - 0.065 &&
              tz < -0.105
            ) {
              scalpThroughTieToBraidCount++;
            }

            // Actual behind-ear & lower-nape follicles (`Y = 1.495..1.565`, `Z < -0.018`, ahead of detached braid `Z > -0.104`)
            if (ry < 1.565 && ry > 1.495 && rz < -0.018 && rz > -0.104) {
              behindEarAndNapeCount++;
              if (arcLenM < 0.015) {
                const chordLen = Math.max(
                  1e-6,
                  Math.hypot(tx - rx, ty - ry, tz - rz)
                );
                const uy = (ty - ry) / chordLen;
                const uz = (tz - rz) / chordLen;
                if (uy > 0.35 && uz < -0.25) {
                  behindEarAndNapeUpBackCount++;
                }
              } else {
                const dy = peakPreTieY - ry;
                const dz = minPreTieZ - rz;
                if (dy > 0.008 && dz < -0.006) {
                  behindEarAndNapeUpBackCount++;
                }
              }
            }

            if (hitsMidBraid) midBraidStrands++;
            if (hitsLowerBrush) lowerBrushStrands++;
          }

          ok(
            behindEarAndNapeCount >= 16,
            `expected populated behind-ear & lower-nape strands on Rear Braid (autoClean=${autoClean}, got ${behindEarAndNapeCount})`
          );
          const upBackRatio = behindEarAndNapeUpBackCount / behindEarAndNapeCount;
          ok(
            upBackRatio >= 0.85,
            `behind-ear & lower-nape strands on Rear Braid must sweep upward & backward into the occipital scrunchie (autoClean=${autoClean}, ratio=${(upBackRatio * 100).toFixed(1)}%, ${behindEarAndNapeUpBackCount}/${behindEarAndNapeCount})`
          );
          ok(
            scalpThroughTieToBraidCount >= 40,
            `Rear Braid must sweep continuous strands from scalp under the top tie into the continuous braid (autoClean=${autoClean}, got ${scalpThroughTieToBraidCount})`
          );
          equal(
            tieApproachReversalStrands,
            0,
            `Rear Braid must have zero bunched/reversing strands ahead of the top tie (autoClean=${autoClean}, got ${tieApproachReversalStrands})`
          );
          equal(
            exposedBelowTieShelfRoots,
            0,
            `Rear Braid must have zero disconnected flat-cut upper-braid roots jutting out below the top tie (autoClean=${autoClean}, got ${exposedBelowTieShelfRoots})`
          );
          equal(
            neckAndBehindEarSpikeVerts,
            0,
            `Rear Braid must have zero hanging spikes behind the ear or down the neck (autoClean=${autoClean}, got ${neckAndBehindEarSpikeVerts})`
          );
          ok(
            midBraidStrands >= 70 && lowerBrushStrands >= 45,
            `Rear Braid must preserve full S-woven mid-braid and lower brush past second cuff (autoClean=${autoClean}, mid=${midBraidStrands}, brush=${lowerBrushStrands})`
          );

          const restAngles = measurePostCuffEmergenceAnglesDeg(
            cloud.positions,
            cloud,
            pinEnds
          );
          ok(
            restAngles.sampleCount >= 60 &&
              restAngles.meanDeg < 16 &&
              restAngles.sharpBuckleCount === 0,
            `Rear Braid must emerge smoothly from the high occipital scrunchie (autoClean=${autoClean}, mean=${restAngles.meanDeg.toFixed(2)}°, buckles=${restAngles.sharpBuckleCount})`
          );

          if (!autoClean) {
            const physCfg = createDefaultChaosPhysicsConfig();
            physCfg.enabled = true;
            physCfg.headMotion = 'manualDrag';
            physCfg.windStrength = 0;

            const invQuat = new THREE.Quaternion();
            const tmpLocal = new THREE.Vector3();
            let maxPinnedDriftM = 0;
            let maxBraidSwingM = 0;

            for (let frame = 0; frame < 90; frame++) {
              const yawRad = Math.sin((frame + 1) * 0.24) * 0.68;
              sim.setManualHeadAngles(yawRad, 0);
              sim.step(1 / 60, physCfg, out.hairGeometry, cfg.geometry);

              const defPos = sim.getDeformedStrandPositions();
              const { pivot, translation, quaternion } = sim.getHeadTransform();
              invQuat.copy(quaternion).invert();

              for (let s = 0; s < S; s++) {
                if (active && active[s] === 0) continue;
                if ((cloud.strandGroupIds[s] ?? 0) !== 0) continue;
                const pinS = pinEnds[s];
                const sBase = s * P * 3;
                for (let p = 0; p < P; p++) {
                  const idx = sBase + p * 3;
                  tmpLocal
                    .set(
                      defPos[idx] - pivot[0] - translation.x,
                      defPos[idx + 1] - pivot[1] - translation.y,
                      defPos[idx + 2] - pivot[2] - translation.z
                    )
                    .applyQuaternion(invQuat);
                  const driftM =
                    Math.hypot(
                      tmpLocal.x + pivot[0] - cloud.positions[idx],
                      tmpLocal.y + pivot[1] - cloud.positions[idx + 1],
                      tmpLocal.z + pivot[2] - cloud.positions[idx + 2]
                    ) * invScaleM;
                  if (p <= pinS) {
                    if (driftM > maxPinnedDriftM) maxPinnedDriftM = driftM;
                  } else if (driftM > maxBraidSwingM) {
                    maxBraidSwingM = driftM;
                  }
                }
              }
            }

            ok(
              maxPinnedDriftM < 0.00005,
              `Pinned swept scalp, behind-ear, and lower nape on Rear Braid must stay < 0.05 mm drift under 60Hz yaw (got ${(maxPinnedDriftM * 1000).toFixed(4)} mm)`
            );
            ok(
              maxBraidSwingM > 0.025,
              `Free S-woven braid below occipital scrunchie must swing > 25 mm under 60Hz yaw (got ${(maxBraidSwingM * 1000).toFixed(2)} mm)`
            );
          }
        } finally {
          out.hairGeometry.dispose();
        }
      }

      // Untied draped back locks must never synthesize tiedGatherHubs
      const untiedPipeline = new Mesh2HairPipeline();
      let untiedCfg = createDefaultPipelineConfig();
      untiedCfg = applyPresetToConfig(untiedCfg, 'sculpted');
      untiedPipeline.setSource(untiedBust.group);
      const untiedOut = untiedPipeline.run(untiedCfg);
      try {
        const untiedVol = untiedPipeline.getVolume()!;
        equal(
          untiedVol.tiedGatherHubs?.length ?? 0,
          0,
          'Untied draped hair must have zero tiedGatherHubs'
        );
      } finally {
        untiedOut.hairGeometry.dispose();
      }
    } finally {
      sim.dispose();
      braidBust.dispose();
      untiedBust.dispose();
    }
  }
);

test(
  'Two-Phase Biological Scalp Growth -> Post-Groom 3D Accessory Measurement & Fitting: Same groom Before vs After comparison on Twin Tails and Rear Braid',
  { timeout: 55000 },
  () => {
    const twinBust = buildCuffedTwinTailsWithLowerNapeBust();
    const braidBust = buildHighOccipitalScrunchieBraidBust();
    try {
      const cases = [
        {
          label: 'Cuffed Twin Tails',
          root: twinBust.group,
          expectedAccessories: 2,
        },
        {
          label: 'High-Occipital Scrunchie Rear Braid',
          root: braidBust.group,
          expectedAccessories: 2,
        },
      ];

      for (const tc of cases) {
        const pipeline = new Mesh2HairPipeline();
        let cfg = createDefaultPipelineConfig();
        cfg = applyPresetToConfig(cfg, 'sculpted');
        cfg.trace.generationMethod = 'macroLocks';
        cfg.trace.strandCount = 2400;
        cfg.trace.fitAccessories = true;

        pipeline.setSource(tc.root);
        const fittedOut = pipeline.run(cfg);
        const cloud = fittedOut.strands;

        try {
          ok(
            cloud.unfittedPositions && cloud.fittedPositions,
            `${tc.label} must expose both unfittedPositions (Before) and fittedPositions (After) on the same groom`
          );
          equal(cloud.accessoriesFitted, true);
          equal(
            cloud.measuredAccessories?.length,
            tc.expectedAccessories,
            `${tc.label} must measure ${tc.expectedAccessories} 3D hair accessories`
          );

          const unfitted = cloud.unfittedPositions!;
          const fitted = cloud.fittedPositions!;
          const S = cloud.strandCount;
          const P = cloud.pointsPerStrand;
          equal(unfitted.length, S * P * 3);
          equal(fitted.length, S * P * 3);

          // 1. Exact same dermal scalp roots (p = 0) before and after fitting
          let maxRootDelta = 0;
          let maxMidShaftDelta = 0;
          for (let s = 0; s < S; s++) {
            const rBase = s * P * 3;
            const rDelta = Math.hypot(
              fitted[rBase] - unfitted[rBase],
              fitted[rBase + 1] - unfitted[rBase + 1],
              fitted[rBase + 2] - unfitted[rBase + 2]
            );
            if (rDelta > maxRootDelta) maxRootDelta = rDelta;

            for (let p = 1; p < P; p++) {
              const o = rBase + p * 3;
              const d = Math.hypot(
                fitted[o] - unfitted[o],
                fitted[o + 1] - unfitted[o + 1],
                fitted[o + 2] - unfitted[o + 2]
              );
              if (d > maxMidShaftDelta) maxMidShaftDelta = d;
            }
          }
          equal(
            maxRootDelta,
            0,
            `${tc.label}: dermal scalp roots (p=0) must remain 100% untouched during post-groom accessory fitting`
          );
          ok(
            maxMidShaftDelta > 0.004,
            `${tc.label}: post-groom accessory fitting must physically seat strands into measured accessories (maxMidShaftDelta=${maxMidShaftDelta.toFixed(5)})`
          );

          // 2. Verify each measured accessory has real 3D geometry & compresses wider unfitted bundle cleanly inside outer shell
          for (const acc of cloud.measuredAccessories!) {
            ok(
              acc.capturedStrandCount >= 40,
              `${tc.label} accessory #${acc.id} must capture collected hair bundle (got ${acc.capturedStrandCount})`
            );
            ok(
              acc.meanLumenRadius > 0 &&
                acc.meanOuterRadius > acc.meanLumenRadius,
              `${tc.label} accessory #${acc.id} must measure inner lumen < outer shell (${acc.meanLumenRadius.toFixed(4)} vs ${acc.meanOuterRadius.toFixed(4)})`
            );

            const [cx, cy, cz] = acc.center;
            const [ax, ay, az] = acc.axis;
            const [ux, uy, uz] = acc.uAxis;
            const [vx, vy, vz] = acc.vAxis;
            let unfittedMaxR = 0;
            let fittedMaxR = 0;
            let outsideShellCount = 0;

            for (let s = 0; s < S; s++) {
              if (cloud.strandActive && cloud.strandActive[s] === 0) continue;
              const sBase = s * P * 3;
              for (let p = 1; p < P - 2; p++) {
                const o = sBase + p * 3;
                const fdx = fitted[o] - cx;
                const fdy = fitted[o + 1] - cy;
                const fdz = fitted[o + 2] - cz;
                const fAx = fdx * ax + fdy * ay + fdz * az;
                if (
                  fAx < acc.minAxial + acc.axialWidth * 0.22 ||
                  fAx > acc.maxAxial - acc.axialWidth * 0.22
                ) {
                  continue;
                }
                const fu = fdx * ux + fdy * uy + fdz * uz;
                const fv = fdx * vx + fdy * vy + fdz * vz;
                const fr = Math.hypot(fu, fv);
                if (fr > acc.meanOuterRadius * 1.45) continue;

                // Skip short <1.4 cm scalp underlayer hairs sitting on adjacent temple skin that do not pass through the sleeve
                let remArc = 0;
                for (let q = p + 1; q < P; q++) {
                  const q0 = sBase + (q - 1) * 3;
                  const q1 = sBase + q * 3;
                  remArc += Math.hypot(
                    unfitted[q1] - unfitted[q0],
                    unfitted[q1 + 1] - unfitted[q0 + 1],
                    unfitted[q1 + 2] - unfitted[q0 + 2]
                  );
                }
                if (remArc < acc.axialWidth * 0.75) continue;

                const udx = unfitted[o] - cx;
                const udy = unfitted[o + 1] - cy;
                const udz = unfitted[o + 2] - cz;
                const uu = udx * ux + udy * uy + udz * uz;
                const uv = udx * vx + udy * vy + udz * vz;
                const ur = Math.hypot(uu, uv);
                if (
                  Math.hypot(udx, udy, udz) >
                  Math.hypot(acc.meanOuterRadius * 1.65, acc.axialWidth * 1.1)
                ) {
                  continue;
                }
                const disp = Math.hypot(fdx - udx, fdy - udy, fdz - udz);
                if (disp <= 1e-5 && ur > acc.meanLumenRadius) {
                  continue;
                }

                const theta = Math.atan2(fv, fu);
                const normA =
                  ((theta < 0 ? theta + Math.PI * 2 : theta) / (Math.PI * 2)) *
                  acc.outerProfile.length;
                const secIdx =
                  Math.floor(normA) % Math.max(1, acc.outerProfile.length);
                const localShellR =
                  acc.outerProfile[secIdx] ?? acc.meanOuterRadius;

                if (ur > unfittedMaxR) unfittedMaxR = ur;
                if (fr > fittedMaxR) fittedMaxR = fr;
                if (fr > Math.max(localShellR, acc.meanOuterRadius) * 1.02) {
                  outsideShellCount++;
                }
              }
            }

            ok(
              unfittedMaxR > fittedMaxR,
              `${tc.label} accessory #${acc.id}: unfitted biological bundle radius (${unfittedMaxR.toFixed(4)}) must exceed fitted bore radius (${fittedMaxR.toFixed(4)})`
            );
            equal(
              outsideShellCount,
              0,
              `${tc.label} accessory #${acc.id}: fitted bundle core must stay strictly inside measured accessory shell`
            );
          }

          // 3. Same-groom Before vs After 3D geometry builder (used by Studio Compare mode)
          const ba = pipeline.buildBeforeAfterAccessoryFitGeometries(
            cfg.geometry,
            false
          );
          ok(ba !== null && ba.hasMeasuredAccessories);
          equal(ba!.accessoryCount, tc.expectedAccessories);
          try {
            const bPos = ba!.beforeHairGeometry.getAttribute('position');
            const aPos = ba!.afterHairGeometry.getAttribute('position');
            equal(
              bPos.count,
              aPos.count,
              `${tc.label}: Before and After hair geometries must have identical vertex topology`
            );
            let diffVerts = 0;
            for (let i = 0; i < bPos.count; i++) {
              if (
                Math.hypot(
                  aPos.getX(i) - bPos.getX(i),
                  aPos.getY(i) - bPos.getY(i),
                  aPos.getZ(i) - bPos.getZ(i)
                ) > 1e-4
              ) {
                diffVerts++;
              }
            }
            ok(
              diffVerts > 100,
              `${tc.label}: Before vs After hair ribbon geometries must differ across accessory-fitted vertices (diffVerts=${diffVerts})`
            );

            const bMannIdx = ba!.beforeMannequinGeometry.getIndex();
            const aMannIdx = ba!.afterMannequinGeometry.getIndex();
            const bTriCount = bMannIdx
              ? bMannIdx.count / 3
              : ba!.beforeMannequinGeometry.getAttribute('position').count / 3;
            const aTriCount = aMannIdx
              ? aMannIdx.count / 3
              : ba!.afterMannequinGeometry.getAttribute('position').count / 3;
            ok(
              bTriCount > 100 && aTriCount > bTriCount,
              `${tc.label}: Before mannequin (accessories hidden, ${bTriCount} tris) must keep full skull under-cap while omitting accessory triangles present in After mannequin (${aTriCount} tris)`
            );
          } finally {
            ba!.beforeHairGeometry.dispose();
            ba!.afterHairGeometry.dispose();
            ba!.beforeMannequinGeometry.dispose();
            ba!.afterMannequinGeometry.dispose();
          }

          // 4. Toggling fitAccessories = false exposes the exact unfitted biological groom
          const unfittedCfg = {
            ...cfg,
            trace: { ...cfg.trace, fitAccessories: false },
          };
          const unfittedOut = pipeline.run(unfittedCfg);
          try {
            equal(unfittedOut.strands.accessoriesFitted, false);
            let maxUnfittedToggleDiff = 0;
            for (let i = 0; i < unfitted.length; i++) {
              const d = Math.abs(unfittedOut.strands.positions[i] - unfitted[i]);
              if (d > maxUnfittedToggleDiff) maxUnfittedToggleDiff = d;
            }
            equal(
              maxUnfittedToggleDiff,
              0,
              `${tc.label}: fitAccessories=false must output exact unfitted biological groom`
            );
          } finally {
            unfittedOut.hairGeometry.dispose();
          }
        } finally {
          fittedOut.hairGeometry.dispose();
        }
      }
    } finally {
      twinBust.dispose();
      braidBust.dispose();
    }
  }
);
