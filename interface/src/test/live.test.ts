import { describe, expect, it } from 'vitest';
import { commandRequest, normalizeLiveBoard } from '@/lib/live';

describe('live control client', () => {
  it('normalizes the board the live server returns', () => {
    const board = normalizeLiveBoard({ preset: 'crunch', pedals: [{ name: 'od', type: 'Overdrive', bypass: false, params: [
      { name: 'drive', value: 0.5, default: 0.5, min: 0, max: 1, unit: '', log: false },
      { name: 'mode', value: 'a', default: 'a', min: null, max: null, unit: '', log: false, choices: ['a', 'b'] },
    ] }] });
    expect(board.preset).toBe('crunch');
    expect(board.pedals[0]?.params[0]).toMatchObject({ name: 'drive', value: 0.5, min: 0, max: 1 });
    expect(board.pedals[0]?.params[1]?.choices).toEqual(['a', 'b']);
  });
  it('tolerates junk', () => {
    expect(normalizeLiveBoard(null)).toEqual({ preset: '', pedals: [] });
  });
  it('maps commands to REST calls', () => {
    expect(commandRequest({ type: 'param', pedal: 'od', param: 'drive', value: 0.7 })).toEqual({ path: '/live/param', body: { pedal: 'od', param: 'drive', value: 0.7 } });
    expect(commandRequest({ type: 'bypass', pedal: 'od', bypass: true })).toEqual({ path: '/live/bypass', body: { pedal: 'od', bypass: true } });
  });
});

import { levelOf, pushColumn } from '@/components/live-spectrogram';

describe('spectrogram drawing', () => {
  it('maps dB to 0..255 between the floor and the ceiling', () => {
    expect(levelOf(-100, -100, -10)).toBe(0);
    expect(levelOf(-10, -100, -10)).toBe(255);
    expect(levelOf(-55, -100, -10)).toBe(128);
    expect(levelOf(-200, -100, -10)).toBe(0);
    expect(levelOf(5, -100, -10)).toBe(255);
  });
  it('scrolls left and draws the newest column on the right, highest band at the top', () => {
    const w = 4, h = 3;
    const img = { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) } as ImageData;
    pushColumn(img, [-100, -100, -10], -100, -10);                    // band 2 (highest) is loud
    const px = (x: number, y: number) => img.data[(y * w + x) * 4]!;
    expect(px(w - 1, 0)).toBeGreaterThan(200);                         // top row = highest band = bright
    expect(px(w - 1, 2)).toBeLessThan(60);                             // bottom row = lowest band = dark
    pushColumn(img, [-100, -100, -100], -100, -10);
    expect(px(w - 2, 0)).toBeGreaterThan(200);                         // the loud column moved one step left
    expect(px(w - 1, 0)).toBeLessThan(60);
  });
});
