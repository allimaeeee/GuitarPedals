// Talks to the local control server (python -m pedalboard2.live_server). Only knob changes travel over this link;
// the guitar audio stays on the player's own computer, so latency is the sound-card block size.
import { apiResponse, record, type Parameter, type Value } from '@/lib/pedalboard';

export const LIVE_URL: string = (import.meta.env['VITE_LIVE_URL'] as string | undefined)?.replace(/\/$/, '') ?? 'http://localhost:8001';

export type LiveParam = Parameter & { value: Value };
export type LivePedal = { name: string; type: string; bypass: boolean; params: LiveParam[] };
export type LiveBoard = { preset: string; pedals: LivePedal[] };
export type LiveStatus = { audio: boolean; sr: number; block: number; budget_ms: number; mean_load_pct: number; max_load_pct: number; over_budget: number; xruns: number; errors: number; last_error: string | null };
export type LiveCommand = { type: 'param'; pedal: string; param: string; value: Value } | { type: 'bypass'; pedal: string; bypass: boolean };

const num = (v: unknown, fallback = 0) => typeof v === 'number' && Number.isFinite(v) ? v : fallback;
const val = (v: unknown): Value => typeof v === 'number' || typeof v === 'boolean' || typeof v === 'string' ? v : 0;

function normalizeLiveParam(rp: unknown): LiveParam {
  const q = record(rp);
  const choices = Array.isArray(q['choices']) ? q['choices'].map(val) : undefined;
  return { name: String(q['name']), value: val(q['value']), default: val(q['default']), min: num(q['min']), max: num(q['max'], 1), unit: String(q['unit'] ?? ''), log: q['log'] === true, ...(choices ? { choices } : {}) };
}

export function normalizeLiveBoard(data: unknown): LiveBoard {
  const root = record(data);
  const list = Array.isArray(root['pedals']) ? root['pedals'] : [];
  return {
    preset: String(root['preset'] ?? ''),
    pedals: list.map(raw => {
      const p = record(raw);
      const params = Array.isArray(p['params']) ? p['params'] : [];
      return { name: String(p['name']), type: String(p['type']), bypass: p['bypass'] === true, params: params.map(normalizeLiveParam) };
    }),
  };
}

export type LivePedalType = { type: string; summary: string; params: LiveParam[] };
/** Every pedal that can be added (GET /live/pedals). */
export function normalizeCatalogue(data: unknown): LivePedalType[] {
  const list = record(data)['pedals'];
  return (Array.isArray(list) ? list : []).map(raw => {
    const p = record(raw);
    return { type: String(p['type']), summary: String(p['summary'] ?? ''), params: (Array.isArray(p['params']) ? p['params'] : []).map(normalizeLiveParam) };
  });
}

export function commandRequest(c: LiveCommand): { path: string; body: Record<string, unknown> } {
  return c.type === 'param' ? { path: '/live/param', body: { pedal: c.pedal, param: c.param, value: c.value } } : { path: '/live/bypass', body: { pedal: c.pedal, bypass: c.bypass } };
}

export async function liveGet<T = unknown>(path: string, timeoutMs = 2500): Promise<T> {
  return await (await apiResponse(await fetch(LIVE_URL + path, { signal: AbortSignal.timeout(timeoutMs) }))).json() as T;
}
export async function livePost<T = unknown>(path: string, body: unknown): Promise<T> {
  return await (await apiResponse(await fetch(LIVE_URL + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(8000) }))).json() as T;
}

/** WebSocket when it is open (smooth knob dragging), plain POST otherwise. */
export class LiveLink {
  private socket: WebSocket | null = null;
  private closed = false;
  onError: (message: string) => void = () => {};

  constructor(private readonly url: string = LIVE_URL) {}

  open() {
    if (this.closed || this.socket) return;
    try {
      const s = new WebSocket(this.url.replace(/^http/, 'ws') + '/live/ws');
      s.onmessage = e => { try { const r = record(JSON.parse(String(e.data))); if (r['ok'] === false) this.onError(String(r['error'] ?? 'The server rejected that change.')); } catch { /* ignore */ } };
      s.onclose = () => { if (this.socket === s) this.socket = null; };
      this.socket = s;
    } catch { this.socket = null; }
  }

  send(c: LiveCommand) {
    if (this.socket?.readyState === WebSocket.OPEN) { this.socket.send(JSON.stringify(c)); return; }
    this.open();
    const { path, body } = commandRequest(c);
    livePost(path, body).catch(e => this.onError(e instanceof Error ? e.message : 'Could not reach the live server.'));
  }

  close() { this.closed = true; this.socket?.close(); this.socket = null; }
}
