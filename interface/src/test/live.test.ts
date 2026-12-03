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
