import { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Plus, Radio, Trash2, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { BackButton, Brand } from '@/components/home-screen';
import { LiveSpectrogram } from '@/components/live-spectrogram';
import { Switch } from '@/components/ui/switch';
import { sliderToValue, valueToSlider, type Value } from '@/lib/pedalboard';
import { LIVE_URL, LiveLink, liveGet, livePost, normalizeCatalogue, normalizeLiveBoard, type LiveBoard, type LivePedalType, type LiveParam, type LiveStatus } from '@/lib/live';

const SEND_EVERY_MS = 25;

/** Play live: knobs for the pedals running on this computer's sound card (python -m pedalboard2.live_server). */
export function LivePanel({ number = '05' }: { number?: string }) {
  const [online, setOnline] = useState(false);
  const [board, setBoard] = useState<LiveBoard | null>(null);
  const [presets, setPresets] = useState<string[]>([]);
  const [status, setStatus] = useState<LiveStatus | null>(null);
  const [error, setError] = useState('');
  const [catalogue, setCatalogue] = useState<LivePedalType[]>([]);
  const [addOpen, setAddOpen] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [picks, setPicks] = useState<string[]>([]);
  const chosen = board ? board.pedals.filter(p => selected.includes(p.name)).map(p => p.name) : [];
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
          const [b, p, c] = await Promise.all([liveGet('/live/board'), liveGet<{ presets: string[] }>('/live/presets'), liveGet('/live/pedals', 8000)]);
          if (stopped) return;
          setBoard(normalizeLiveBoard(b)); setPresets(p.presets); setCatalogue(normalizeCatalogue(c)); loaded = true; l.open();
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
  function toggleChosen(name: string) { setSelected(cur => cur.includes(name) ? cur.filter(n => n !== name) : [...cur, name]); }
  function setBypassChosen(bypass: boolean) {
    setBoard(b => b && { ...b, pedals: b.pedals.map(x => chosen.includes(x.name) ? { ...x, bypass } : x) });
    for (const pedal of chosen) link.current?.send({ type: 'bypass', pedal, bypass });
  }
  async function removeChosen() {
    setError('');
    try {
      let latest = board;
      for (const pedal of chosen) latest = normalizeLiveBoard(await livePost('/live/remove', { pedal }));
      if (latest) setBoard(latest);
      setSelected([]);
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not remove those pedals.'); }
  }
  /** Moves the whole selection one place earlier (-1) or later (+1), keeping the pedals' order among themselves. */
  async function moveChosen(dir: -1 | 1) {
    if (!board || !chosen.length) return;
    const next = [...board.pedals];
    const isChosen = (name?: string) => name !== undefined && chosen.includes(name);
    if (dir < 0) {
      for (let i = 1; i < next.length; i++) { const a = next[i - 1], b = next[i]; if (a && b && isChosen(b.name) && !isChosen(a.name)) { next[i - 1] = b; next[i] = a; } }
    } else {
      for (let i = next.length - 2; i >= 0; i--) { const a = next[i], b = next[i + 1]; if (a && b && isChosen(a.name) && !isChosen(b.name)) { next[i] = b; next[i + 1] = a; } }
    }
    setBoard({ ...board, preset: '', pedals: next });
    try { await livePost('/live/order', { order: next.map(x => x.name) }); } catch (e) { setError(e instanceof Error ? e.message : 'Could not reorder.'); }
  }
  async function edit(path: string, body: unknown) {
    setError('');
    try { setBoard(normalizeLiveBoard(await livePost(path, body))); return true; } catch (e) { setError(e instanceof Error ? e.message : 'That change failed.'); return false; }
  }
  function openAdd() { setPicks([]); setAddOpen(true); }
  function togglePick(type: string) { setPicks(cur => cur.includes(type) ? cur.filter(t => t !== type) : [...cur, type]); }
  /** Adds the ticked pedals to the end of the chain, in the order they were ticked. */
  async function addPicked() {
    setAddOpen(false);
    for (const type of picks) { if (!await edit('/live/add', { type })) break; }
    setPicks([]);
  }
  async function move(index: number, to: number) {
    if (!board || to < 0 || to >= board.pedals.length) return;
    const next = [...board.pedals]; const [p] = next.splice(index, 1); if (!p) return; next.splice(to, 0, p);
    setBoard({ ...board, preset: '', pedals: next });
    try { await livePost('/live/order', { order: next.map(x => x.name) }); } catch (e) { setError(e instanceof Error ? e.message : 'Could not reorder.'); }
  }
  async function choosePreset(name: string) {
    setError('');
    try { setBoard(normalizeLiveBoard(await livePost('/live/preset', { name }))); } catch (e) { setError(e instanceof Error ? e.message : 'Could not load that preset.'); }
  }

  return <section className="border-t border-border pb-3" aria-label="Play live">
    <div className="section-heading">
      <div className="section-label"><span className="section-number">{number}</span>Play live<span className={`ml-2 inline-flex items-center gap-1 font-mono text-[10px] font-normal ${online ? 'text-primary' : 'text-muted-foreground'}`}><Radio className="size-3" />{online ? (status?.audio ? 'LIVE · LOCAL AUDIO' : 'CONNECTED · NO AUDIO DEVICE') : 'NOT CONNECTED'}</span></div>
      {online && <div className="flex items-center gap-3"><label className="text-[11px] text-muted-foreground" htmlFor="live-preset">Preset</label><select id="live-preset" className="control-select" value={board?.preset ?? ''} onChange={e => void choosePreset(e.target.value)}>{!presets.includes(board?.preset ?? '') && <option value="">custom</option>}{presets.map(n => <option key={n} value={n}>{n}</option>)}</select><Button variant="outline" size="sm" onClick={openAdd}><Plus />Add pedals</Button></div>}
    </div>
    {!online && <div className="rounded-md border border-border px-4 py-3 text-sm text-muted-foreground">
      <p>Plug your guitar into your audio interface, put on headphones, and run this on your computer:</p>
      <pre className="mt-2 overflow-x-auto font-mono text-[11px] text-foreground">python -m pedalboard2.live_server --input 1 --output 2 --block 128</pre>
      <p className="mt-2 text-[11px]">Looking for {LIVE_URL}. The sound is processed on your computer, not on a server, so there is no network delay.</p>
    </div>}
    {error && <div role="alert" className="mt-3 rounded-md border border-destructive/40 bg-destructive/10 px-4 py-2 text-sm text-destructive">{error}</div>}
    {online && board && <>
      {status && <p className="live-lcd">{status.sr} Hz · {status.block} samples ({(1000 * status.block / status.sr).toFixed(1)} ms) · load {status.mean_load_pct.toFixed(0)}% (peak {status.max_load_pct.toFixed(0)}%) · {status.over_budget} late · {status.errors} errors</p>}
      <LiveSpectrogram active={online} />
      {board.pedals.length > 0 && <div className="select-bar" role="toolbar" aria-label="Selected pedals">
        <label className="select-all"><input type="checkbox" checked={chosen.length === board.pedals.length} onChange={e => setSelected(e.target.checked ? board.pedals.map(p => p.name) : [])} />{chosen.length ? `${chosen.length} selected` : 'Select pedals'}</label>
        {chosen.length > 0 && <>
          <Button variant="outline" size="sm" onClick={() => setBypassChosen(false)}>Turn on</Button>
          <Button variant="outline" size="sm" onClick={() => setBypassChosen(true)}>Bypass</Button>
          <Button variant="outline" size="sm" aria-label="Move selected earlier" onClick={() => void moveChosen(-1)}><ChevronLeft />Earlier</Button>
          <Button variant="outline" size="sm" aria-label="Move selected later" onClick={() => void moveChosen(1)}>Later<ChevronRight /></Button>
          <Button variant="outline" size="sm" onClick={() => void removeChosen()}><Trash2 />Remove</Button>
          <Button variant="ghost" size="sm" onClick={() => setSelected([])}>Clear</Button>
        </>}
        <span className="ml-auto text-[10px] text-muted-foreground">Ctrl/Cmd-click a pedal to select it too</span>
      </div>}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {board.pedals.map((pedal, i) => <article key={pedal.name} className="pedal-card" data-tone={i % 4} data-bypassed={pedal.bypass} data-selected={chosen.includes(pedal.name)} onClick={e => { if (e.metaKey || e.ctrlKey) toggleChosen(pedal.name); }}>
          <div className="flex items-center justify-between gap-2"><input type="checkbox" className="pedal-check" aria-label={`Select ${pedal.name}`} checked={chosen.includes(pedal.name)} onChange={() => toggleChosen(pedal.name)} /><h3 className="mr-auto text-sm font-bold">{pedal.type} <span className="font-mono text-[10px] font-normal text-muted-foreground">{pedal.name}</span></h3><Switch checked={!pedal.bypass} aria-label={`${pedal.name} on`} onCheckedChange={on => setBypass(pedal.name, !on)} /></div>
          <div className="mt-1 flex items-center gap-1"><Button variant="ghost" size="icon" className="size-6" aria-label={`Move ${pedal.name} earlier`} disabled={i === 0} onClick={() => void move(i, i - 1)}><ChevronLeft className="size-3.5" /></Button><Button variant="ghost" size="icon" className="size-6" aria-label={`Move ${pedal.name} later`} disabled={i === board.pedals.length - 1} onClick={() => void move(i, i + 1)}><ChevronRight className="size-3.5" /></Button><Button variant="ghost" size="icon" className="ml-auto size-6" aria-label={`Remove ${pedal.name}`} onClick={() => void edit('/live/remove', { pedal: pedal.name })}><X className="size-3.5" /></Button></div>
          <div className="fader-row">{pedal.params.filter(p => !p.choices).map(p => <div className="fader" key={p.name}>
            <span className="parameter-value">{Number(Number(p.value).toFixed(2))}</span>
            <input id={`live-${pedal.name}-${p.name}`} aria-label={`${pedal.name} ${p.name}`} type="range" min={0} max={1000} step={1} value={valueToSlider(Number(p.value), p)} onChange={e => setParam(pedal.name, p, sliderToValue(Number(e.target.value), p))} />
            <label className="fader-name" htmlFor={`live-${pedal.name}-${p.name}`} title={p.unit ? `${p.name} (${p.unit})` : p.name}>{p.name.replace(/_/g, ' ')}</label>
          </div>)}</div>
          {pedal.params.some(p => p.choices) && <div className="choice-row">{pedal.params.filter(p => p.choices).map(p => <div key={p.name}>
            <label className="fader-name" htmlFor={`live-${pedal.name}-${p.name}`}>{p.name.replace(/_/g, ' ')}</label>
            <select id={`live-${pedal.name}-${p.name}`} className="control-select" value={p.choices?.findIndex(c => c === p.value) ?? 0} onChange={e => { const next = p.choices?.[Number(e.target.value)]; if (next !== undefined) setParam(pedal.name, p, next); }}>{p.choices?.map((c, k) => <option key={k} value={k}>{String(c)}</option>)}</select>
          </div>)}</div>}
        </article>)}
      </div>
      {!board.pedals.length && <p className="text-sm text-muted-foreground">No pedals: your guitar goes straight through. Add one above.</p>}
    </>}
    <Dialog open={addOpen} onOpenChange={setAddOpen}><DialogContent><DialogHeader><DialogTitle>Add pedals</DialogTitle><DialogDescription>Tick one or more. They go at the end of the chain in the order you tick them; use the arrows to move them.</DialogDescription></DialogHeader>
      <div className="max-h-96 space-y-2 overflow-y-auto">{catalogue.map(def => { const on = picks.includes(def.type); return <button key={def.type} type="button" role="checkbox" aria-checked={on} data-picked={on} className="pick-row" onClick={() => togglePick(def.type)}><span className="pick-box" aria-hidden>{on ? picks.indexOf(def.type) + 1 : ''}</span><span><span className="block font-semibold">{def.type}</span><span className="block whitespace-normal text-[11px] font-normal text-muted-foreground">{def.summary}</span></span></button>; })}</div>
      <div className="flex items-center justify-end gap-2"><Button variant="ghost" onClick={() => setPicks([])} disabled={!picks.length}>Clear</Button><Button onClick={() => void addPicked()} disabled={!picks.length}>{picks.length ? `Add ${picks.length} pedal${picks.length > 1 ? 's' : ''}` : 'Add'}</Button></div>
    </DialogContent></Dialog>
  </section>;
}

/** The whole "Live recording" page. */
export function LiveScreen({ onHome }: { onHome: () => void }) {
  return <main className="workspace">
    <header className="app-header"><Brand subtitle="Live recording" /><BackButton onClick={onHome} /></header>
    <LivePanel number="01" />
  </main>;
}
