import { equal, ok } from 'node:assert/strict';
import { test } from 'node:test';
import { encodeRgbaToPng, type HairCardsAtlasSet } from '../src/mesh2hair/hairCardsExporter';
import { bakeStrandStripAtlasPack } from '../src/mesh2hair/strandStripAtlas';

function makeSyntheticAtlas(): HairCardsAtlasSet {
  const width = 256;
  const height = 256;
  const tileCols = 4;
  const tileRows = 4;
  const total = width * height * 4;
  const alphaRgba = new Uint8Array(total);
  const depthRgba = new Uint8Array(total);
  const flowRgba = new Uint8Array(total);
  const colorAlphaRgba = new Uint8Array(total);
  const tw = width / tileCols;
  const th = height / tileRows;

  for (let y = 0; y < height; y += 1) {
    const ty = (y % th) / th;
    for (let x = 0; x < width; x += 1) {
      const tx = (x % tw) / tw;
      const fiberWave = Math.sin(tx * Math.PI * 10);
      const lenCutoff = 0.65 + 0.3 * Math.abs(Math.sin(tx * Math.PI * 5));
      const a = ty < lenCutoff && fiberWave > -0.25 ? Math.round(255 * Math.min(1, (lenCutoff - ty) * 4)) : 0;
      const d = a > 0 ? Math.round(120 + 120 * Math.max(0, fiberWave)) : 0;
      const idx = (y * width + x) * 4;
      alphaRgba[idx] = a;
      alphaRgba[idx + 1] = a;
      alphaRgba[idx + 2] = a;
      alphaRgba[idx + 3] = 255;
      depthRgba[idx] = d;
      depthRgba[idx + 1] = d;
      depthRgba[idx + 2] = d;
      depthRgba[idx + 3] = 255;
      flowRgba[idx] = 128;
      flowRgba[idx + 1] = 255;
      flowRgba[idx + 2] = 128;
      flowRgba[idx + 3] = 255;
      colorAlphaRgba[idx] = 90;
      colorAlphaRgba[idx + 1] = 60;
      colorAlphaRgba[idx + 2] = 40;
      colorAlphaRgba[idx + 3] = a;
    }
  }

  return {
    width,
    height,
    tileCols,
    tileRows,
    usedTiles: 16,
    colorAlphaRgba,
    alphaRgba,
    flowRgba,
    depthRgba,
    colorAlphaPng: encodeRgbaToPng(colorAlphaRgba, width, height),
    alphaPng: encodeRgbaToPng(alphaRgba, width, height),
    flowPng: encodeRgbaToPng(flowRgba, width, height),
    depthPng: encodeRgbaToPng(depthRgba, width, height),
  };
}

test('bakeStrandStripAtlasPack packs 8-column multi-fiber alpha, depth, and flow PNG strips with denser roots than tips', () => {
  const atlas = makeSyntheticAtlas();
  const pack = bakeStrandStripAtlasPack(atlas, { columns: 8, width: 512, height: 512 });

  equal(pack.columns, 8);
  equal(pack.width, 512);
  equal(pack.height, 512);
  ok(pack.alphaPng.byteLength > 200);
  ok(pack.depthPng.byteLength > 200);
  ok(pack.flowPng.byteLength > 200);

  let rootSum = 0;
  let tipSum = 0;
  for (let x = 0; x < pack.width; x += 1) {
    rootSum += pack.alphaRgba[(16 * pack.width + x) * 4];
    tipSum += pack.alphaRgba[((pack.height - 16) * pack.width + x) * 4];
  }
  ok(rootSum / pack.width > tipSum / pack.width + 60);
});
