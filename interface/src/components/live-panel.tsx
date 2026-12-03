import { useEffect, useRef, useState } from 'react';
import { Radio } from 'lucide-react';
import { Switch } from '@/components/ui/switch';
import { sliderToValue, valueToSlider, type Value } from '@/lib/pedalboard';
import { LIVE_URL, LiveLink, liveGet, livePost, normalizeLiveBoard, type LiveBoard, type LiveParam, type LiveStatus } from '@/lib/live';

const SEND_EVERY_MS = 25;

/** Play live: knobs for the pedals running on this computer's sound card (python -m pedalboard2.live_server). */
export function LivePanel() {
  const [online, setOnline] = useState(false);
  const [board, setBoard] = useState<LiveBoard | null>(null);
  const [presets, setPresets] = useState<string[]>([]);
  const [status, setStatus] = useState<LiveStatus | null>(null);
  const [error, setError] = useState('');
  const link = useRef<LiveLink | null>(null);
  const pending = useRef(new Map<string, { value: Value; pedal: string; param: string }>());
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    const l = new LiveLink();
    l.onError = setError;
    link.current = l;
    let stopped = false;
    let loaded = false;
    const poll = async () => {
      try {
        await liveGet('/live/health');
        if (stopped) return;
        if (!loaded) {
          const [b, p] = await Promise.all([liveGet('/live/board'), liveGet<{ presets: string[] }>('/live/presets')]);
          if (stopped) return;
          setBoard(normalizeLiveBoard(b)); setPresets(p.presets); loaded = true; l.open();
        }
        setStatus(await liveGet<LiveStatus>('/live/status'));
        setOnline(true);
      } catch { if (!stopped) { setOnline(false); loaded = false; } }
    };
    void poll();
    const id = setInterval(() => void poll(), 2000);
    return () => { stopped = true; clearInterval(id); if (timer.current) clearTimeout(timer.current); l.close(); };
  }, []);

  function flush() {
    timer.current = null;
    for (const { pedal, param, value } of pending.current.values()) link.current?.send({ type: 'param', pedal, param, value });
    pending.current.clear();
  }
  function setParam(pedal: string, p: LiveParam, value: Value) {
    setBoard(b => b && { ...b, pedals: b.pedals.map(x => x.name !== pedal ? x : { ...x, params: x.params.map(q => q.name === p.name ? { ...q, value } : q) }) });
    pending.current.set(`${pedal}.${p.name}`, { pedal, param: p.name, value });
    if (!timer.current) timer.current = setTimeout(flush, SEND_EVERY_MS);
  }
  function setBypass(pedal: string, bypass: boolean) {
    setBoard(b => b && { ...b, pedals: b.pedals.map(x => x.name === pedal ? { ...x, bypass } : x) });
    link.current?.send({ type: 'bypass', pedal, bypass });
  }
  async function choosePreset(name: string) {
    setError('');
    try { setBoard(normalizeLiveBoard(await livePost('/live/preset', { name }))); } catch (e) { setError(e instanceof Error ? e.message : 'Could not load that preset.'); }
  }

  return <section className="border-t border-border pb-3" aria-label="Play live">
    <div className="section-heading">
      <div className="section-label"><span className="section-number">05</span>Play live<span className={`ml-2 inline-flex items-center gap-1 font-mono text-[10px] font-normal ${online ? 'text-primary' : 'text-muted-foreground'}`}><Radio className="size-3" />{online ? (status?.audio ? 'LIVE · LOCAL AUDIO' : 'CONNECTED · NO AUDIO DEVICE') : 'NOT CONNECTED'}</span></div>
      {online && <div className="flex items-center gap-3"><label className="text-[11px] text-muted-foreground" htmlFor="live-preset">Preset</label><select id="live-preset" className="control-select" value={board?.preset ?? ''} onChange={e => void choosePreset(e.target.value)}>{!presets.includes(board?.preset ?? '') && <option value="">custom</option>}{presets.map(n => <option key={n} value={n}>{n}</option>)}</select></div>}
    </div>
    {!online && <div className="rounded-md border border-border px-4 py-3 text-sm text-muted-foreground">
      <p>Plug your guitar into your audio interface, put on headphones, and run this on your computer:</p>
      <pre className="mt-2 overflow-x-auto font-mono text-[11px] text-foreground">python -m pedalboard2.live_server --input 1 --output 2 --block 128</pre>
      <p className="mt-2 text-[11px]">Looking for {LIVE_URL}. The sound is processed on your computer, not on a server, so there is no network delay.</p>
    </div>}
    {error && <div role="alert" className="mt-3 rounded-md border border-destructive/40 bg-destructive/10 px-4 py-2 text-sm text-destructive">{error}</div>}
    {online && board && <>
      {status && <p className="mb-3 font-mono text-[10px] text-muted-foreground">{status.sr} Hz · {status.block} samples ({(1000 * status.block / status.sr).toFixed(1)} ms) · load {status.mean_load_pct.toFixed(0)}% (peak {status.max_load_pct.toFixed(0)}%) · {status.over_budget} late · {status.errors} errors</p>}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {board.pedals.map((pedal, i) => <article key={pedal.name} className="pedal-card" data-tone={i % 4} data-bypassed={pedal.bypass}>
          <div className="flex items-center justify-between gap-2"><h3 className="text-sm font-bold">{pedal.type} <span className="font-mono text-[10px] font-normal text-muted-foreground">{pedal.name}</span></h3><Switch checked={!pedal.bypass} aria-label={`${pedal.name} on`} onCheckedChange={on => setBypass(pedal.name, !on)} /></div>
          {pedal.params.map(p => <div className="parameter" key={p.name}>
            <div className="parameter-label"><label htmlFor={`live-${pedal.name}-${p.name}`}>{p.name.replace(/_/g, ' ')}</label><span className="parameter-value">{typeof p.value === 'number' ? Number(p.value.toFixed(3)) : String(p.value)} {p.unit}</span></div>
            {p.choices
              ? <select id={`live-${pedal.name}-${p.name}`} className="control-select" value={p.choices.findIndex(c => c === p.value)} onChange={e => { const next = p.choices?.[Number(e.target.value)]; if (next !== undefined) setParam(pedal.name, p, next); }}>{p.choices.map((c, k) => <option key={k} value={k}>{String(c)}</option>)}</select>
              : <input id={`live-${pedal.name}-${p.name}`} className="parameter-range" type="range" min={0} max={1000} step={1} value={valueToSlider(Number(p.value), p)} onChange={e => setParam(pedal.name, p, sliderToValue(Number(e.target.value), p))} />}
          </div>)}
        </article>)}
      </div>
    </>}
  </section>;
}
