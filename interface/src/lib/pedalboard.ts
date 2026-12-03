export const API_URL = 'https://pedalboard.onrender.com';

export type Value = number | string | boolean;
export type Parameter = { name: string; default: Value; min: number; max: number; unit: string; log: boolean; choices?: Value[] };
export type PedalDefinition = { type: string; summary: string; parameters: Parameter[] };
export type Pedal = { type: string; name: string; params: Record<string, Value>; bypass: boolean };
export type Change = { time: number; action: ['param', string, string, Value] | ['bypass', string, boolean] };
export type Presets = Record<string, { pedals: Pedal[] }>;
export const record = (value: unknown): Record<string, unknown> => value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {};
const valueOf = (value: unknown): Value => typeof value === 'number' || typeof value === 'boolean' || typeof value === 'string' ? value : 0;

export function normalizePedals(data: unknown): PedalDefinition[] {
  const root = record(data);
  const source = root['pedals'] ?? data;
  const entries: [string, unknown][] = Array.isArray(source) ? source.map((item) => [String(record(item)['type'] ?? record(item)['name'] ?? item), item]) : Object.entries(record(source));
  return entries.map(([type, raw]) => {
    const item = record(raw);
    const params = item['parameters'] ?? item['params'] ?? {};
    const pairs: [string, unknown][] = Array.isArray(params) ? params.map(p => [String(record(p)['name']), p]) : Object.entries(record(params));
    return { type, summary: String(item['summary'] ?? item['description'] ?? 'Guitar effect'), parameters: pairs.map(([name, rawParam]) => {
      const p = record(rawParam);
      const choices = Array.isArray(p['choices']) ? p['choices'].map(valueOf) : undefined;
      return { name, default: valueOf(p['default'] ?? choices?.[0]), min: Number(p['min'] ?? 0), max: Number(p['max'] ?? 1), unit: String(p['unit'] ?? ''), log: p['log'] === true, ...(choices ? { choices } : {}) };
    }) };
  });
}

export function uniqueName(type: string, pedals: Pedal[]): string {
  const aliases: Record<string, string> = { overdrive: 'od', distortion: 'dist', amplifier: 'amp', ampsim: 'amp', amp: 'amp', compressor: 'comp', reverb: 'rev', delay: 'delay', chorus: 'ch' };
  const base = aliases[type.toLowerCase().replace(/\s/g, '')] ?? (type.toLowerCase().replace(/[^a-z0-9]/g, '').slice(0, 6) || 'fx');
  let name = base;
  let count = 2;
  while (pedals.some(p => p.name === name)) name = `${base}${count++}`;
  return name;
}

export function normalizeBoard(data: unknown): Pedal[] {
  const list = record(data)['pedals'];
  if (!Array.isArray(list)) throw new Error('Settings must include a pedals array.');
  const result: Pedal[] = [];
  for (const raw of list) {
    const p = record(raw);
    if (typeof p['type'] !== 'string') throw new Error('Each pedal needs a type.');
    const name = typeof p['name'] === 'string' && p['name'].length > 0 ? p['name'] : uniqueName(p['type'], result);
    if (result.some(pedal => pedal.name === name)) throw new Error('Pedal names must be unique.');
    result.push({ type: p['type'], name, params: Object.fromEntries(Object.entries(record(p['params'])).map(([k, v]) => [k, valueOf(v)])), bypass: p['bypass'] === true });
  }
  return result;
}

export function boardForRender(pedals: Pedal[], definitions: PedalDefinition[]) {
  return { pedals: pedals.map(p => ({ ...p, params: Object.fromEntries(Object.entries(p.params).filter(([name, value]) => {
    const parameter = definitions.find(d => d.type === p.type)?.parameters.find(param => param.name === name);
    return parameter && parameter.default !== value;
  })) })) };
}

export function sliderToValue(position: number, parameter: Parameter): number {
  const fraction = Math.max(0, Math.min(1000, position)) / 1000;
  const value = parameter.log && parameter.min > 0 ? parameter.min * Math.pow(parameter.max / parameter.min, fraction) : parameter.min + (parameter.max - parameter.min) * fraction;
  return Number(value.toPrecision(5));
}
export function valueToSlider(value: number, parameter: Parameter): number {
  if (parameter.min === parameter.max) return 0;
  return 1000 * (parameter.log && parameter.min > 0 ? Math.log(Math.max(parameter.min, value) / parameter.min) / Math.log(parameter.max / parameter.min) : (value - parameter.min) / (parameter.max - parameter.min));
}
export function validateSource(duration: number): void {
  if (!Number.isFinite(duration) || duration <= 0 || duration > 60) throw new Error('Choose an audio recording up to 60 seconds long.');
}
export function validateChanges(events: unknown, pedals: Pedal[], definitions: PedalDefinition[], duration: number): Change[] {
  if (!Array.isArray(events)) throw new Error('Settings must include an events array.');
  return events.map((raw): Change => {
    const e = record(raw);
    const a = e['action'];
    if (typeof e['time'] !== 'number' || !Number.isFinite(e['time']) || e['time'] < 0 || e['time'] > duration) throw new Error(`Change times must be between 0 and ${duration.toFixed(2)} seconds.`);
    if (!Array.isArray(a) || typeof a[1] !== 'string') throw new Error('Invalid timeline change.');
    const pedal = pedals.find(p => p.name === a[1]);
    if (!pedal) throw new Error('A change refers to a missing pedal.');
    if (a[0] === 'bypass' && typeof a[2] === 'boolean') return { time: e['time'], action: ['bypass', a[1], a[2]] };
    const param = definitions.find(d => d.type === pedal.type)?.parameters.find(p => p.name === a[2]);
    if (a[0] !== 'param' || !param) throw new Error('A change refers to an unknown parameter.');
    const value = valueOf(a[3]);
    if (param.choices ? !param.choices.includes(value) : typeof value !== 'number' || !Number.isFinite(value) || value < param.min || value > param.max) throw new Error(`Invalid value for ${param.name}.`);
    return { time: e['time'], action: ['param', a[1], param.name, value] };
  }).sort((a, b) => a.time - b.time);
}

export function renderForm(file: File | null, pedals: Pedal[], definitions: PedalDefinition[], events: Change[]): FormData {
  const form = new FormData();
  if (file) form.append('file', file);
  form.append('board', JSON.stringify(boardForRender(pedals, definitions)));
  form.append('events', JSON.stringify([...events].sort((a, b) => a.time - b.time)));
  form.append('tail_sec', '2');
  return form;
}

export async function apiResponse(response: Response): Promise<Response> {
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as Record<string, unknown>;
    throw new Error(typeof body['detail'] === 'string' ? body['detail'] : `The server returned an error (${response.status}). Please try again.`);
  }
  return response;
}
export function formatTime(seconds: number): string {
  const safe = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  return `${Math.floor(safe / 60)}:${Math.floor(safe % 60).toString().padStart(2, '0')}`;
}