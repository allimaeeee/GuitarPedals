import { describe, expect, it } from 'vitest';
import { API_URL, boardForRender, normalizePedals, normalizeBoard, renderForm, sliderToValue, uniqueName, validateChanges, validateSource, valueToSlider, type PedalDefinition } from '@/lib/pedalboard';

const definitions: PedalDefinition[] = [{ type: 'Overdrive', summary: 'Drive', parameters: [{ name: 'drive', default: 0.5, min: 0, max: 1, unit: '', log: false }] }];
const pedals = [{ type: 'Overdrive', name: 'od', params: { drive: 0.5 }, bypass: false }];

describe('Pedalboard API contract', () => {
  it('uses the existing API without a local backend', () => { expect(API_URL).toBe('https://pedalboard.onrender.com'); });
  it('only sends changed parameters and preserves signal order', () => {
    expect(boardForRender([...pedals, { type: 'Overdrive', name: 'od2', params: { drive: 0.9 }, bypass: true }], definitions).pedals).toEqual([
      { type: 'Overdrive', name: 'od', params: {}, bypass: false }, { type: 'Overdrive', name: 'od2', params: { drive: 0.9 }, bypass: true },
    ]);
  });
  it('sends the requested demo automation at 4 seconds and a 2-second tail, with no file', () => {
    const events = validateChanges([{ time: 4, action: ['param', 'od', 'drive', 0.9] }], pedals, definitions, 8);
    const form = renderForm(null, pedals, definitions, events);
    expect(form.get('events')).toBe('[{"time":4,"action":["param","od","drive",0.9]}]');
    expect(form.get('tail_sec')).toBe('2');
    expect(form.has('file')).toBe(false);
  });
  it('includes an uploaded recording in multipart data', () => {
    expect(renderForm(new File(['audio'], 'riff.wav'), pedals, definitions, []).get('file')).toBeInstanceOf(File);
  });
  it('accepts recordings up to 60 seconds and rejects longer recordings', () => {
    expect(() => validateSource(60)).not.toThrow();
    expect(() => validateSource(60.01)).toThrow();
    expect(() => validateSource(Infinity)).toThrow();
  });
  it('limits change times to the source duration', () => {
    expect(() => validateChanges([{ time: 8, action: ['param', 'od', 'drive', 0.9] }], pedals, definitions, 8)).not.toThrow();
    expect(() => validateChanges([{ time: 8.01, action: ['param', 'od', 'drive', 0.9] }], pedals, definitions, 8)).toThrow();
    expect(() => validateChanges([{ time: -1, action: ['param', 'od', 'drive', 0.9] }], pedals, definitions, 8)).toThrow();
  });
  it('supports bypass events', () => { expect(validateChanges([{ time: 2, action: ['bypass', 'od', true] }], pedals, definitions, 8)[0]?.action).toEqual(['bypass', 'od', true]); });
  it('assigns unique short pedal names', () => { expect(uniqueName('Overdrive', [])).toBe('od'); expect(uniqueName('Overdrive', pedals)).toBe('od2'); expect(uniqueName('Amp', [])).toBe('amp'); });
  it('uses logarithmic interpolation when requested', () => {
    const param = { name: 'frequency', default: 100, min: 20, max: 20000, unit: 'Hz', log: true };
    expect(sliderToValue(500, param)).toBeCloseTo(632.455, 2);
    expect(valueToSlider(sliderToValue(500, param), param)).toBeCloseTo(500, 1);
  });
  it('reads metadata from both parameter arrays and maps', () => {
    expect(normalizePedals({ Overdrive: { params: { drive: { default: 0.5, min: 0, max: 1 } } } })[0]?.parameters[0]?.default).toBe(0.5);
    expect(normalizePedals([{ type: 'Overdrive', parameters: [{ name: 'drive', default: 0.5 }] }])[0]?.parameters[0]?.name).toBe('drive');
  });
  it('preserves imported names so saved events still refer to the same pedal', () => { expect(normalizeBoard({ pedals })[0]?.name).toBe('od'); });
});