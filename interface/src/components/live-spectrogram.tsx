import { useEffect, useRef, useState } from 'react';
import { LIVE_URL } from '@/lib/live';

type Info = { bands: number; freqs: number[]; floor_db: number; ceil_db: number };
const COLUMNS = 240;                                   // 240 columns x 50 ms = the last 12 seconds

/** 256-step palette: dark plum -> hot pink -> pale pink, like the rest of the interface. */
const PALETTE = (() => {
  const stops: [number, number, number][] = [[42, 15, 31], [150, 40, 100], [255, 95, 162], [255, 240, 246]];
  const out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (stops.length - 1);
    const k = Math.min(Math.floor(t), stops.length - 2);
    const f = t - k;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = stops[k]![c]! + (stops[k + 1]![c]! - stops[k]![c]!) * f;
  }
  return out;
})();

export const levelOf = (db: number, floor: number, ceil: number) => Math.round(255 * Math.max(0, Math.min(1, (db - floor) / (ceil - floor))));

/** Scrolls the image one column left and draws ``db`` (low frequency first) as the newest right-hand column. */
export function pushColumn(img: ImageData, db: number[], floor: number, ceil: number) {
  const w = img.width, h = img.height, d = img.data;
  for (let y = 0; y < h; y++) d.copyWithin(y * w * 4, y * w * 4 + 4, (y + 1) * w * 4);
  for (let band = 0; band < h; band++) {
    const y = h - 1 - band;                            // the top row is the highest frequency
    const p = (y * w + (w - 1)) * 4, l = levelOf(db[band] ?? floor, floor, ceil) * 3;
    d[p] = PALETTE[l]!; d[p + 1] = PALETTE[l + 1]!; d[p + 2] = PALETTE[l + 2]!; d[p + 3] = 255;
  }
}

function Panel({ title, canvas, info }: { title: string; canvas: (el: HTMLCanvasElement | null) => void; info: Info | null }) {
  const ticks = info ? [100, 1000, 10000].map(f => {
    const i = info.freqs.findIndex(x => x >= f);
    return i < 0 ? null : { label: f >= 1000 ? `${f / 1000}k` : `${f}`, top: `${((info.bands - 1 - i + 0.5) / info.bands) * 100}%` };
  }).filter((t): t is { label: string; top: string } => t !== null) : [];
  return <div className="spectro-panel">
    <div className="spectro-title">{title}</div>
    <div className="spectro-wrap"><canvas ref={canvas} width={COLUMNS} height={info?.bands ?? 64} className="spectro-canvas" aria-label={title} />
      {ticks.map(t => <span key={t.label} className="spectro-tick" style={{ top: t.top }}>{t.label}</span>)}</div>
  </div>;
}

/** Two live spectrograms: the guitar going in and what comes out after the pedals (same dB scale). */
export function LiveSpectrogram({ active }: { active: boolean }) {
  const [info, setInfo] = useState<Info | null>(null);
  const [problem, setProblem] = useState('');
  const canvases = useRef<{ in: HTMLCanvasElement | null; out: HTMLCanvasElement | null }>({ in: null, out: null });
  const images = useRef<{ in: ImageData | null; out: ImageData | null }>({ in: null, out: null });

  useEffect(() => {
    if (!active) return;
    let stopped = false;
    let socket: WebSocket | null = null;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let meta: Info | null = null;
    const draw = (which: 'in' | 'out', db: number[]) => {
      const c = canvases.current[which];
      const ctx = c?.getContext('2d');
      if (!c || !ctx || !meta) return;
      const img = images.current[which] ?? ctx.createImageData(c.width, c.height);
      images.current[which] = img;
      pushColumn(img, db, meta.floor_db, meta.ceil_db);
      ctx.putImageData(img, 0, 0);
    };
    const connect = () => {
      if (stopped) return;
      socket = new WebSocket(LIVE_URL.replace(/^http/, 'ws') + '/live/spectrum');
      socket.onmessage = e => {
        let m: Record<string, unknown>;
        try { m = JSON.parse(String(e.data)) as Record<string, unknown>; } catch { return; }
        if (m['type'] === 'info') { meta = m as unknown as Info; images.current = { in: null, out: null }; setInfo(meta); setProblem(''); }
        else if (m['type'] === 'frame') { draw('in', m['in'] as number[]); draw('out', m['out'] as number[]); }
        else if (m['type'] === 'error') { stopped = true; setProblem(String(m['error'])); }
      };
      socket.onclose = () => { if (!stopped) retry = setTimeout(connect, 1500); };
    };
    connect();
    return () => { stopped = true; if (retry) clearTimeout(retry); socket?.close(); };
  }, [active]);

  if (problem) return <p className="live-lcd">Spectrograms are not available yet: {problem}</p>;
  return <div className="spectro" aria-label="Live spectrograms">
    <Panel title="GUITAR IN" canvas={el => { canvases.current.in = el; }} info={info} />
    <Panel title="AFTER PEDALS" canvas={el => { canvases.current.out = el; }} info={info} />
  </div>;
}
