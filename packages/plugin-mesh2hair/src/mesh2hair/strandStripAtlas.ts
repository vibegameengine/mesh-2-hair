import { encodeRgbaToPng, type HairCardsAtlasSet } from './hairCardsExporter';

export interface StrandStripAtlasOptions {
  columns?: number;
  width?: number;
  height?: number;
}

export interface StrandStripAtlasPack {
  width: number;
  height: number;
  columns: number;
  alphaRgba: Uint8Array;
  depthRgba: Uint8Array;
  flowRgba: Uint8Array;
  alphaPng: Uint8Array;
  depthPng: Uint8Array;
  flowPng: Uint8Array;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function sampleBilinearRgba(
  src: Uint8Array,
  srcW: number,
  x0: number,
  y0: number,
  tileW: number,
  tileH: number,
  u: number,
  v: number,
  out: Float32Array,
): void {
  const fx = clamp01(u) * Math.max(0, tileW - 1);
  const fy = clamp01(v) * Math.max(0, tileH - 1);
  const ix0 = Math.floor(fx);
  const iy0 = Math.floor(fy);
  const ix1 = Math.min(tileW - 1, ix0 + 1);
  const iy1 = Math.min(tileH - 1, iy0 + 1);
  const tx = fx - ix0;
  const ty = fy - iy0;
  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;
  const i00 = ((y0 + iy0) * srcW + (x0 + ix0)) * 4;
  const i10 = ((y0 + iy0) * srcW + (x0 + ix1)) * 4;
  const i01 = ((y0 + iy1) * srcW + (x0 + ix0)) * 4;
  const i11 = ((y0 + iy1) * srcW + (x0 + ix1)) * 4;
  for (let c = 0; c < 4; c += 1) {
    out[c] = (src[i00 + c] * w00 + src[i10 + c] * w10 + src[i01 + c] * w01 + src[i11 + c] * w11) / 255;
  }
}

interface CandidateTile {
  cx: number;
  cy: number;
  score: number;
}

function pickBestMultiFiberTiles(atlas: HairCardsAtlasSet, count: number): CandidateTile[] {
  const cols = Math.max(1, atlas.tileCols);
  const rows = Math.max(1, atlas.tileRows);
  const tileW = Math.floor(atlas.width / cols);
  const tileH = Math.floor(atlas.height / rows);
  const insetX = Math.max(1, Math.floor(tileW * 0.04));
  const insetY = Math.max(1, Math.floor(tileH * 0.06));
  const innerW = Math.max(1, tileW - insetX * 2);
  const innerH = Math.max(1, tileH - insetY * 2);
  const candidates: CandidateTile[] = [];
  const allTiles: CandidateTile[] = [];

  for (let ry = 0; ry < rows; ry += 1) {
    for (let cx = 0; cx < cols; cx += 1) {
      const x0 = cx * tileW + insetX;
      const y0 = ry * tileH + insetY;
      let sumAll = 0;
      let sumRoot = 0;
      let sumMid = 0;
      let sumTip = 0;
      let rootN = 0;
      let midN = 0;
      let tipN = 0;
      let horizGrad = 0;
      let vertGrad = 0;
      const q1 = Math.max(1, Math.floor(innerH * 0.25));
      const q3 = Math.max(q1 + 1, Math.floor(innerH * 0.72));

      for (let dy = 0; dy < innerH; dy += 1) {
        const rowOff = (y0 + dy) * atlas.width;
        const nextRowOff = (y0 + Math.min(innerH - 1, dy + 1)) * atlas.width;
        for (let dx = 0; dx < innerW; dx += 1) {
          const a = atlas.alphaRgba[(rowOff + x0 + dx) * 4] / 255;
          sumAll += a;
          if (dy < q1) {
            sumRoot += a;
            rootN += 1;
          } else if (dy < q3) {
            sumMid += a;
            midN += 1;
          } else {
            sumTip += a;
            tipN += 1;
          }
          if (dx + 1 < innerW) {
            const aRight = atlas.alphaRgba[(rowOff + x0 + dx + 1) * 4] / 255;
            horizGrad += Math.abs(aRight - a);
          }
          if (dy + 1 < innerH) {
            const aDown = atlas.alphaRgba[(nextRowOff + x0 + dx) * 4] / 255;
            vertGrad += Math.abs(aDown - a);
          }
        }
      }
      const nAll = innerW * innerH;
      const meanAll = sumAll / nAll;
      const meanRoot = rootN > 0 ? sumRoot / rootN : 0;
      const meanMid = midN > 0 ? sumMid / midN : 0;
      const meanTip = tipN > 0 ? sumTip / tipN : 0;
      const hRate = horizGrad / nAll;
      const vRate = vertGrad / nAll;
      const parallelRatio = hRate / (vRate + 0.012);
      const taper = meanRoot - meanTip;
      const score = parallelRatio * 1.1 + taper * 1.8 + (meanMid > 0.35 && meanMid < 0.80 ? 0.35 : 0);
      const entry: CandidateTile = { cx, cy: ry, score };
      allTiles.push(entry);
      if (meanAll > 0.24 && meanAll < 0.78 && meanRoot > 0.35 && taper > 0.08 && parallelRatio > 2.2) {
        candidates.push(entry);
      }
    }
  }

  const pool = candidates.length >= count ? candidates : allTiles;
  pool.sort((a, b) => b.score - a.score);
  const picked: CandidateTile[] = [];
  for (let i = 0; i < count; i += 1) {
    picked.push(pool[i % pool.length]);
  }
  return picked;
}

export function bakeStrandStripAtlasPack(
  atlas: HairCardsAtlasSet,
  options: StrandStripAtlasOptions = {},
): StrandStripAtlasPack {
  const columns = Math.max(1, Math.min(16, Math.round(options.columns ?? 8)));
  const width = Math.max(64, Math.round(options.width ?? 1024));
  const height = Math.max(64, Math.round(options.height ?? 1024));
  const colW = Math.floor(width / columns);
  const srcCols = Math.max(1, atlas.tileCols);
  const srcRows = Math.max(1, atlas.tileRows);
  const tileW = Math.floor(atlas.width / srcCols);
  const tileH = Math.floor(atlas.height / srcRows);
  const insetX = Math.max(1, Math.floor(tileW * 0.03));
  const insetTop = Math.max(2, Math.floor(tileH * 0.07));
  const insetBot = Math.max(1, Math.floor(tileH * 0.02));
  const cropW = Math.max(2, tileW - insetX * 2);
  const cropH = Math.max(2, tileH - insetTop - insetBot);

  const picked = pickBestMultiFiberTiles(atlas, columns);
  const totalPx = width * height;
  const alphaRgba = new Uint8Array(totalPx * 4);
  const depthRgba = new Uint8Array(totalPx * 4);
  const flowRgba = new Uint8Array(totalPx * 4);
  const tmpA = new Float32Array(4);
  const tmpD = new Float32Array(4);
  const tmpF = new Float32Array(4);

  for (let c = 0; c < columns; c += 1) {
    const tile = picked[c];
    const srcX0 = tile.cx * tileW + insetX;
    const srcY0 = tile.cy * tileH + insetTop;
    const dstX0 = c * colW;
    const dstColW = c === columns - 1 ? width - dstX0 : colW;

    for (let y = 0; y < height; y += 1) {
      const v = height > 1 ? y / (height - 1) : 0;
      const rootBoost = clamp01((0.14 - v) / 0.14) * 0.72;
      const endTrim = 1 - Math.pow(clamp01((v - 0.90) / 0.10), 1.6);

      for (let lx = 0; lx < dstColW; lx += 1) {
        const u = dstColW > 1 ? lx / (dstColW - 1) : 0.5;
        const xCentered = Math.abs(u * 2 - 1);
        const edgeMask = clamp01(1 - Math.pow(xCentered, 4.0));
        sampleBilinearRgba(atlas.alphaRgba, atlas.width, srcX0, srcY0, cropW, cropH, u, v, tmpA);
        sampleBilinearRgba(atlas.depthRgba, atlas.width, srcX0, srcY0, cropW, cropH, u, v, tmpD);
        sampleBilinearRgba(atlas.flowRgba, atlas.width, srcX0, srcY0, cropW, cropH, u, v, tmpF);

        const rawA = tmpA[0];
        const sharpened = rawA <= 0.02 ? 0 : clamp01((rawA - 0.06) / 0.76);
        const finalA = clamp01(Math.max(sharpened, rootBoost * edgeMask) * endTrim * (0.15 + 0.85 * edgeMask));
        const aByte = Math.round(finalA * 255);
        const dVal = clamp01(Math.max(tmpD[0], rootBoost * 0.55));
        const dByte = Math.round(dVal * 255);

        const idx = (y * width + dstX0 + lx) * 4;
        alphaRgba[idx] = aByte;
        alphaRgba[idx + 1] = aByte;
        alphaRgba[idx + 2] = aByte;
        alphaRgba[idx + 3] = 255;

        depthRgba[idx] = dByte;
        depthRgba[idx + 1] = dByte;
        depthRgba[idx + 2] = dByte;
        depthRgba[idx + 3] = 255;

        flowRgba[idx] = Math.round(clamp01(tmpF[0]) * 255);
        flowRgba[idx + 1] = Math.round(clamp01(tmpF[1]) * 255);
        flowRgba[idx + 2] = 128;
        flowRgba[idx + 3] = 255;
      }
    }
  }

  return {
    width,
    height,
    columns,
    alphaRgba,
    depthRgba,
    flowRgba,
    alphaPng: encodeRgbaToPng(alphaRgba, width, height),
    depthPng: encodeRgbaToPng(depthRgba, width, height),
    flowPng: encodeRgbaToPng(flowRgba, width, height),
  };
}
