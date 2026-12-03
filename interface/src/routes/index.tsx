import { createFileRoute } from '@tanstack/react-router';
import { useEffect, useId, useRef, useState } from 'react';
import { ArrowDownToLine, ArrowRight, AudioLines, Cable, Check, ChevronLeft, ChevronRight, Download, FileAudio, FolderOpen, GripVertical, Guitar, LoaderCircle, Pencil, Plus, Power, Save, SlidersHorizontal, Trash2, Upload, X, Zap } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog';
import { AudioDeck } from '@/components/audio-deck';
import { LivePanel } from '@/components/live-panel';
import { API_URL, apiResponse, boardForRender, formatTime, normalizeBoard, normalizePedals, record, renderForm, sliderToValue, uniqueName, validateChanges, validateSource, valueToSlider, type Change, type Parameter, type Pedal, type PedalDefinition, type Presets, type Value } from '@/lib/pedalboard';

export const Route = createFileRoute('/')({
  head: () => ({ meta: [
    { title: 'Pedalboard — Guitar Effects Studio' },
    { name: 'description', content: 'Create your guitar pedal chain, automate effect changes on a timeline, and render and compare your original and processed audio.' },
    { property: 'og:title', content: 'Pedalboard — Guitar Effects Studio' },
    { property: 'og:description', content: 'A hands-on guitar effects studio with pedal automation and synchronized audio comparison.' },
    { property: 'og:type', content: 'website' },
    { name: 'twitter:card', content: 'summary_large_image' },
  ] }),
  component: Pedalboard,
});

function ParameterControl({ parameter, value, onChange, exact = false }: { parameter: Parameter; value: Value; onChange: (value: Value) => void; exact?: boolean }) {
  const controlId = useId();
  return <div className="parameter">
    <div className="parameter-label"><label htmlFor={controlId}>{parameter.name.replace(/_/g, ' ')}</label><span className="parameter-value">{typeof value === 'number' ? Number(value.toFixed(3)) : String(value)} {parameter.unit}</span></div>
    {parameter.choices ? <select aria-label={parameter.name} className="control-select" value={parameter.choices.findIndex(v => v === value)} onChange={e => { const next = parameter.choices?.[Number(e.target.value)]; if (next !== undefined) onChange(next); }}>
      {parameter.choices.map((choice, i) => <option key={i} value={i}>{String(choice)}</option>)}
    </select> : <>
      <input id={controlId} aria-label={parameter.name} className="parameter-range" type="range" min={0} max={1000} step={1} value={valueToSlider(Number(value), parameter)} onChange={e => onChange(sliderToValue(Number(e.target.value), parameter))} />
      {exact && <input className="control-select mt-3 w-full" aria-label="New value" type="number" min={parameter.min} max={parameter.max} step="any" value={Number(value)} onChange={e => onChange(Number(e.target.value))} />}
    </>}
  </div>;
}

type Source = { url: string; file: File | null; name: string; duration: number; demo: boolean };
type Result = { url: string; seconds: string | null; originalUrl: string; sourceName: string };
type Draft = { index: number | null; pedal: string; parameter: string; time: number; value: Value };

function Pedalboard() {
  const [status, setStatus] = useState<'connecting' | 'waking' | 'online'>('connecting');
  const [definitions, setDefinitions] = useState<PedalDefinition[]>([]);
  const [presets, setPresets] = useState<Presets>({});
  const [preset, setPreset] = useState('');
  const [pedals, setPedals] = useState<Pedal[]>([]);
  const [events, setEvents] = useState<Change[]>([]);
  const [source, setSource] = useState<Source | null>(null);
  const [sourceBusy, setSourceBusy] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [rendering, setRendering] = useState(false);
  const [error, setError] = useState('');
  const [dragged, setDragged] = useState<number | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [sync, setSync] = useState(false);
  const [audible, setAudible] = useState<'original' | 'processed'>('processed');
  const [saved, setSaved] = useState(false);
  const [addOpen, setAddOpen] = useState(false);
  const sourceAudio = useRef<HTMLAudioElement>(null);
  const originalAudio = useRef<HTMLAudioElement>(null);
  const processedAudio = useRef<HTMLAudioElement>(null);
  const sourceInput = useRef<HTMLInputElement>(null);
  const settingsInput = useRef<HTMLInputElement>(null);
  const urls = useRef(new Set<string>());
  const mounted = useRef(true);
  const duration = source?.duration ?? 0;

  useEffect(() => {
    mounted.current = true;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let libraryLoaded = false;
    const controller = new AbortController();
    const connect = async () => {
      try {
        await apiResponse(await fetch(`${API_URL}/health`, { signal: AbortSignal.any([controller.signal, AbortSignal.timeout(3000)]) }));
        if (stopped) return;
        setStatus('online');
        if (!libraryLoaded) {
          const responses = await Promise.all(['/pedals', '/presets'].map(path => fetch(API_URL + path, { signal: AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]) }).then(apiResponse).then(r => r.json())));
          if (stopped) return;
          const catalog = normalizePedals(responses[0]);
          if (!catalog.length) throw new Error('The server returned an empty pedal library.');
          const rawPresets = record(responses[1]);
          const presetMap = record(rawPresets['presets'] ?? rawPresets);
          const loaded: Presets = {};
          for (const [name, board] of Object.entries(presetMap)) loaded[name] = { pedals: normalizeBoard(board) };
          setDefinitions(catalog);
          setPresets(loaded);
          const initial = loaded['crunch'] ? 'crunch' : Object.keys(loaded)[0];
          if (initial && loaded[initial]) { setPreset(initial); setPedals(loaded[initial].pedals); }
          libraryLoaded = true;
        }
      } catch (e) {
        if (!stopped) {
          setStatus('waking');
          if (e instanceof Error && e.name !== 'TimeoutError' && e.name !== 'AbortError' && e.message !== 'Failed to fetch') setError(e.message);
        }
      } finally {
        if (!stopped && !libraryLoaded) timer = setTimeout(() => void connect(), 5000);
      }
    };
    void connect();
    return () => { stopped = true; mounted.current = false; controller.abort(); if (timer) clearTimeout(timer); for (const url of urls.current) URL.revokeObjectURL(url); urls.current.clear(); };
  }, []);

  function ownUrl(blob: Blob) { const url = URL.createObjectURL(blob); urls.current.add(url); return url; }
  function releaseUrl(url: string) { URL.revokeObjectURL(url); urls.current.delete(url); }
  const message = (e: unknown) => e instanceof Error ? e.message : 'Something went wrong. Please try again.';

  async function selectSource(file: File | null) {
    if (sourceBusy || rendering) return;
    setSourceBusy(true); setError('');
    let url: string | undefined;
    try {
      if (file && !/\.(wav|flac|ogg)$/i.test(file.name)) throw new Error('Please choose a WAV, FLAC, or OGG audio file.');
      const blob = file ?? await (await apiResponse(await fetch(`${API_URL}/demo-audio?bars=8`, { signal: AbortSignal.timeout(90000) }))).blob();
      if (!mounted.current) return;
      url = ownUrl(blob);
      const length = await new Promise<number>((resolve, reject) => {
        const audio = new Audio();
        const timer = setTimeout(() => { audio.removeAttribute('src'); reject(new Error('Could not read this recording. Try another audio file.')); }, 15000);
        audio.onloadedmetadata = () => { clearTimeout(timer); resolve(audio.duration); audio.removeAttribute('src'); };
        audio.onerror = () => { clearTimeout(timer); reject(new Error('This audio file could not be opened. Please choose a valid WAV, FLAC, or OGG file.')); };
        audio.src = url ?? '';
      });
      validateSource(length);
      if (!mounted.current) return;
      if (source && source.url !== result?.originalUrl) releaseUrl(source.url);
      setSource({ url, file, name: file?.name ?? 'Demo guitar riff', duration: length, demo: !file });
      setEvents(previous => previous.filter(e => e.time <= length));
    } catch (e) { if (url) releaseUrl(url); if (mounted.current) setError(message(e)); }
    finally { if (mounted.current) setSourceBusy(false); }
  }

  function choosePreset(name: string) {
    const board = presets[name];
    if (!board) return;
    setPreset(name); setPedals(board.pedals.map(p => ({ ...p, params: { ...p.params } }))); setEvents([]);
  }
  function addPedal(type: string) {
    setPedals(previous => [...previous, { type, name: uniqueName(type, previous), params: {}, bypass: false }]);
    setPreset(''); setAddOpen(false);
  }
  function patchPedal(index: number, patch: Partial<Pedal>) { setPedals(previous => previous.map((p, i) => i === index ? { ...p, ...patch } : p)); setPreset(''); }
  function removePedal(index: number) {
    const pedal = pedals[index];
    if (!pedal) return;
    setEvents(previous => previous.filter(e => e.action[1] !== pedal.name));
    setPedals(previous => previous.filter((_, i) => i !== index)); setPreset('');
  }
  function reorder(from: number, to: number) {
    if (to < 0 || to >= pedals.length || from === to) return;
    setPedals(previous => { const next = [...previous]; const [p] = next.splice(from, 1); if (p) next.splice(to, 0, p); return next; }); setPreset('');
  }

  function openChange(index: number | null = null) {
    const event = index !== null ? events[index] : undefined;
    const pedal = event ? pedals.find(p => p.name === event.action[1]) : pedals[0];
    if (!pedal) return;
    const param = definitions.find(d => d.type === pedal.type)?.parameters[0];
    setError('');
    setDraft({ index, pedal: pedal.name, parameter: event ? (event.action[0] === 'param' ? event.action[2] : '__bypass') : param?.name ?? '__bypass', time: event?.time ?? Math.min(4, duration), value: event ? (event.action[0] === 'param' ? event.action[3] : event.action[2]) : param?.default ?? true });
  }
  const draftPedal = pedals.find(p => p.name === draft?.pedal);
  const draftDefinition = definitions.find(d => d.type === draftPedal?.type);
  const draftParameter = draftDefinition?.parameters.find(p => p.name === draft?.parameter);
  function saveChange() {
    if (!draft) return;
    try {
      const change: Change = { time: draft.time, action: draft.parameter === '__bypass' ? ['bypass', draft.pedal, Boolean(draft.value)] : ['param', draft.pedal, draft.parameter, draft.value] };
      const next = draft.index === null ? [...events, change] : events.map((e, i) => i === draft.index ? change : e);
      setEvents(validateChanges(next, pedals, definitions, duration)); setDraft(null); setError('');
    } catch (e) { setError(message(e)); }
  }

  async function render() {
    if (!source || rendering) return;
    setRendering(true); setError('');
    try {
      validateSource(source.duration);
      const validEvents = validateChanges(events, pedals, definitions, source.duration);
      const response = await apiResponse(await fetch(`${API_URL}/render`, { method: 'POST', body: renderForm(source.file, pedals, definitions, validEvents), signal: AbortSignal.timeout(180000) }));
      const blob = await response.blob();
      if (!mounted.current) return;
      if (!blob.size) throw new Error('The server returned an empty recording. Please try again.');
      const url = ownUrl(blob);
      if (result) { releaseUrl(result.url); if (result.originalUrl !== source.url) releaseUrl(result.originalUrl); }
      originalAudio.current?.pause(); processedAudio.current?.pause();
      setResult({ url, seconds: response.headers.get('X-Render-Seconds'), originalUrl: source.url, sourceName: source.name });
    } catch (e) { if (mounted.current) setError(e instanceof Error && e.name === 'TimeoutError' ? 'Rendering took too long. Your last result is still available; please try again.' : message(e)); }
    finally { if (mounted.current) setRendering(false); }
  }

  function download(blob: Blob, filename: string) {
    const url = ownUrl(blob); const a = document.createElement('a'); a.href = url; a.download = filename; a.click(); setTimeout(() => releaseUrl(url), 1000);
  }
  function saveSettings() {
    download(new Blob([JSON.stringify({ version: 1, board: boardForRender(pedals, definitions), events }, null, 2)], { type: 'application/json' }), 'pedalboard-settings.json');
    setSaved(true); setTimeout(() => setSaved(false), 2000);
  }
  async function loadSettings(file: File) {
    try {
      const settings = record(JSON.parse(await file.text()));
      const board = normalizeBoard(settings['board'] ?? settings);
      for (const pedal of board) {
        const def = definitions.find(d => d.type === pedal.type);
        if (!def) throw new Error(`Unknown pedal type: ${pedal.type}.`);
        for (const [name, value] of Object.entries(pedal.params)) {
          const param = def.parameters.find(p => p.name === name);
          if (!param || (param.choices ? !param.choices.includes(value) : typeof value !== 'number' || value < param.min || value > param.max)) throw new Error(`Invalid setting: ${pedal.type} / ${name}.`);
        }
      }
      const changes = validateChanges(settings['events'] ?? [], board, definitions, duration || 60);
      setPedals(board); setEvents(changes); setPreset(''); setError('');
    } catch (e) { setError(`Could not load settings. ${message(e)}`); }
  }

  function syncPlay(which: 'original' | 'processed') {
    if (!sync) return;
    const current = which === 'original' ? originalAudio.current : processedAudio.current;
    const other = which === 'original' ? processedAudio.current : originalAudio.current;
    if (current && other && other.paused) { other.currentTime = Math.min(current.currentTime, other.duration || current.currentTime); void other.play().catch(() => setError('Playback could not start. Press play again.')); }
  }
  function syncPause() { if (sync) { if (originalAudio.current && !originalAudio.current.paused) originalAudio.current.pause(); if (processedAudio.current && !processedAudio.current.paused) processedAudio.current.pause(); } }
  function syncSeek(time: number) { if (sync) { if (originalAudio.current) originalAudio.current.currentTime = Math.min(time, originalAudio.current.duration || time); if (processedAudio.current) processedAudio.current.currentTime = Math.min(time, processedAudio.current.duration || time); } }
  function changeAudible(next: 'original' | 'processed') {
    const current = audible === 'original' ? originalAudio.current : processedAudio.current;
    const other = next === 'original' ? originalAudio.current : processedAudio.current;
    if (sync && current && other) { other.currentTime = Math.min(current.currentTime, other.duration || current.currentTime); if (!current.paused) void other.play().catch(() => {}); }
    setAudible(next);
  }

  return <main className="workspace">
    <header className="app-header">
      <div className="flex items-center gap-3.5"><div className="brand-mark"><SlidersHorizontal className="size-5" /></div><h1 className="text-[27px] font-extrabold">Pedalboard<span className="text-primary">.</span></h1><span className="ml-3 hidden border-l border-border pl-5 font-mono text-[10px] uppercase text-muted-foreground md:block">Guitar effects studio</span></div>
      <div className="flex items-center gap-3"><span className={`status-dot ${status}`} /><span aria-live="polite" className="max-w-64 text-[11px] text-muted-foreground">{status === 'online' ? 'Server connected' : status === 'waking' ? 'Waking the server (about 30–60 s on the free plan)...' : 'Connecting to server...'}</span></div>
    </header>

    <div className="section-heading"><div className="section-label"><span className="section-number">01</span>Source audio</div><span className="font-mono text-[10px] text-muted-foreground">WAV / FLAC / OGG · MAX 60 SEC</span></div>
    <input ref={sourceInput} type="file" className="hidden" accept=".wav,.flac,.ogg,audio/wav,audio/flac,audio/ogg" onChange={e => { const file = e.target.files?.[0]; if (file) void selectSource(file); e.target.value = ''; }} />
    <div className="source-zone" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); const file = e.dataTransfer.files[0]; if (file) void selectSource(file); }}>
      <div className="flex min-w-0 items-center gap-4"><div className="flex size-10 shrink-0 items-center justify-center rounded-md border border-border text-muted-foreground">{source ? <FileAudio className="size-5 text-primary" /> : <Upload className="size-5" />}</div><div className="min-w-0"><p className="truncate text-sm font-semibold">{source?.name ?? 'Drop your guitar recording here'}</p><p className="mt-1 text-[11px] text-muted-foreground">{source ? `${formatTime(source.duration)} · ${source.demo ? '8-bar demo' : 'Uploaded recording'}` : 'Or start with a little inspiration.'}</p></div></div>
      <div className="flex flex-wrap items-center gap-3"><Button variant="outline" disabled={sourceBusy || rendering} onClick={() => sourceInput.current?.click()}><FolderOpen />Upload audio</Button><span className="text-[10px] text-muted-foreground">or</span><Button variant="secondary" disabled={sourceBusy || rendering} onClick={() => void selectSource(null)}>{sourceBusy ? <LoaderCircle className="animate-spin" /> : <Guitar />}Use demo guitar riff</Button></div>
    </div>
    {source && <div className="mt-3"><AudioDeck label="Source" url={source.url} audioRef={sourceAudio} subtitle={`${source.duration.toFixed(2)} seconds`} onError={() => setError('The source audio could not be played.')} /></div>}

    <div className="section-heading"><div className="section-label"><span className="section-number">02</span>Pedal chain<span className="rounded border border-border px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">{pedals.length}</span></div><div className="flex flex-wrap items-center gap-3"><label className="text-[11px] text-muted-foreground" htmlFor="preset">Starting preset</label><select id="preset" className="control-select w-36 capitalize" value={preset} disabled={!definitions.length || rendering} onChange={e => choosePreset(e.target.value)}><option value="">{definitions.length ? 'Custom chain' : 'Loading presets...'}</option>{Object.keys(presets).map(name => <option key={name} value={name}>{name.replace(/_/g, ' ')}</option>)}</select><Button variant="outline" disabled={!definitions.length || rendering} onClick={() => setAddOpen(true)}><Plus />Add pedal</Button></div></div>
    <div className="signal-board"><span className="signal-end">INPUT</span>
      {pedals.map((pedal, index) => {
        const def = definitions.find(d => d.type === pedal.type);
        return <article key={pedal.name} className="pedal-card" data-tone={index % 4} data-bypassed={pedal.bypass} draggable={!rendering} onDragStart={e => { setDragged(index); e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', String(index)); }} onDragEnd={() => setDragged(null)} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); if (dragged !== null && !rendering) reorder(dragged, index); setDragged(null); }}>
          <div className="flex items-center justify-between"><span className="flex items-center gap-1.5 font-mono text-[9px] opacity-65"><GripVertical className="size-3.5 cursor-grab" />{String(index + 1).padStart(2, '0')} / {pedal.name}</span><Button variant="ghost" size="icon" className="size-5" title={`Remove ${pedal.name}`} aria-label={`Remove ${pedal.name}`} disabled={rendering} onClick={() => removePedal(index)}><X className="size-3" /></Button></div>
          <h3 className="pedal-title">{pedal.type.replace(/([a-z])([A-Z])/g, '$1 $2')}</h3><p className="pedal-summary">{def?.summary}</p>
          <fieldset disabled={rendering} className="mb-2">{def?.parameters.map(param => <ParameterControl key={param.name} parameter={{ ...param, name: param.name }} value={pedal.params[param.name] ?? param.default} onChange={value => patchPedal(index, { params: { ...pedal.params, [param.name]: value } })} />)}</fieldset>
          <div className="pedal-footer"><div className="flex gap-0.5"><Button size="icon" variant="ghost" className="size-6" title="Move pedal left" aria-label={`Move ${pedal.name} left`} disabled={index === 0 || rendering} onClick={() => reorder(index, index - 1)}><ChevronLeft /></Button><Button size="icon" variant="ghost" className="size-6" title="Move pedal right" aria-label={`Move ${pedal.name} right`} disabled={index === pedals.length - 1 || rendering} onClick={() => reorder(index, index + 1)}><ChevronRight /></Button></div><Button className="h-auto flex-col gap-1.5 p-1" variant="ghost" title={pedal.bypass ? 'Activate pedal' : 'Bypass pedal'} aria-label={`Bypass ${pedal.name}`} aria-pressed={pedal.bypass} disabled={rendering} onClick={() => patchPedal(index, { bypass: !pedal.bypass })}><span className={`pedal-led ${pedal.bypass ? '' : 'active'}`} /><span className="footswitch" /><span className="font-mono text-[8px]">{pedal.bypass ? 'BYPASSED' : 'ACTIVE'}</span></Button><Power className="size-3.5 opacity-50" /></div>
        </article>;
      })}
      {!pedals.length && <div className="empty-pedals"><div className="flex items-center gap-5"><Guitar className="size-7" /><span className="h-px w-12 bg-border" /><div className="flex h-24 w-20 items-center justify-center rounded-md border-2 border-dashed border-input"><SlidersHorizontal className="size-7" /></div><span className="h-px w-12 bg-border" /><AudioLines className="size-7" /></div><p className="mt-3 text-sm">{definitions.length ? 'A clean slate. Add your first pedal.' : 'Waiting for the pedal library'}</p><span className="font-mono text-[10px]">{definitions.length ? 'GUITAR → EFFECTS → YOUR SOUND' : 'CONNECTING TO YOUR EFFECTS SERVER'}</span></div>}
      <span className="signal-end">OUTPUT</span>
    </div>

    <section className="timeline"><div className="section-heading"><div className="section-label"><span className="section-number">03</span>Timeline<span className="ml-1 font-mono text-[10px] font-normal text-muted-foreground">{events.length} {events.length === 1 ? 'CHANGE' : 'CHANGES'}</span></div><Button variant="outline" disabled={!source || !pedals.length || rendering} onClick={() => openChange()}><Plus />Add change</Button></div>
      <div className="time-axis">{Array.from({ length: 9 }, (_, i) => <span key={i} className="tick" style={{ left: `${i * 12.5}%` }}>{((duration || 8) * i / 8).toFixed(1)}s</span>)}{events.map((event, i) => <Button key={i} className="event-marker" style={{ left: `${event.time / (duration || 60) * 100}%` }} title={`${event.time}s · ${event.action[1]}`} aria-label={`Edit change at ${event.time} seconds`} disabled={!source || rendering} onClick={() => openChange(i)} />)}</div>
      {events.length ? events.map((event, index) => <div className="event-row" key={index}><span className="event-time">{event.time.toFixed(2)}s</span><span className="rounded border border-border px-2 py-1 font-mono text-[10px]">{event.action[1]}</span><span className="min-w-0 flex-1">{event.action[0] === 'param' ? <>{event.action[2]} <ArrowRight className="mx-2 inline size-3 text-muted-foreground" /><span className="font-mono text-primary">{String(event.action[3])}</span></> : `Bypass → ${event.action[2] ? 'on' : 'off'}`}</span><Button variant="ghost" size="icon" className="size-7" aria-label={`Edit change ${index + 1}`} title="Edit change" disabled={!source || rendering} onClick={() => openChange(index)}><Pencil className="size-3.5" /></Button><Button variant="ghost" size="icon" className="size-7" aria-label={`Delete change ${index + 1}`} title="Delete change" disabled={rendering} onClick={() => setEvents(events.filter((_, i) => i !== index))}><Trash2 className="size-3.5" /></Button></div>) : <p className="py-1 text-center text-[11px] text-muted-foreground">No changes yet. Your pedals stay steady from start to finish.</p>}
    </section>

    {error && <div role="alert" className="mt-4 flex items-center justify-between gap-4 rounded-md border border-destructive/40 bg-destructive/10 px-4 py-3 text-sm text-destructive"><span>{error}</span><Button size="icon" variant="ghost" className="size-6 shrink-0" aria-label="Dismiss error" onClick={() => setError('')}><X /></Button></div>}
    <div className="render-strip"><div className="flex flex-wrap items-center gap-2"><Button variant="ghost" className="text-muted-foreground" onClick={saveSettings} disabled={!definitions.length || rendering}>{saved ? <Check /> : <Save />}{saved ? 'Settings saved' : 'Save settings'}</Button><Button variant="ghost" className="text-muted-foreground" onClick={() => settingsInput.current?.click()} disabled={!definitions.length || rendering}><FolderOpen />Load settings</Button><input type="file" accept=".json,application/json" className="hidden" ref={settingsInput} onChange={e => { const file = e.target.files?.[0]; if (file) void loadSettings(file); e.target.value = ''; }} /></div><div className="flex items-center justify-between gap-5"><span className="font-mono text-[10px] text-muted-foreground">{rendering ? 'PROCESSING YOUR SOUND...' : '+ 2 SEC EFFECT TAIL'}</span><Button size="lg" className="h-11 min-w-44 font-bold" disabled={rendering || !source || !definitions.length || status !== 'online' || sourceBusy} onClick={() => void render()}>{rendering ? <LoaderCircle className="animate-spin" /> : <Zap />}{rendering ? 'Rendering...' : 'Render audio'}{!rendering && <ArrowRight />}</Button></div></div>

    <section className="border-t border-border pb-3"><div className="section-heading"><div className="section-label"><span className="section-number">04</span>Hear the difference{result?.seconds && <span className="ml-2 font-mono text-[10px] font-normal text-primary">RENDERED IN {Number(result.seconds).toFixed(2)}s</span>}</div><label className="flex items-center gap-2.5 text-[11px] text-muted-foreground"><Switch checked={sync} disabled={!result} onCheckedChange={checked => {
        setSync(checked);
        if (checked) { const current = audible === 'original' ? originalAudio.current : processedAudio.current; const other = audible === 'original' ? processedAudio.current : originalAudio.current; if (current && other) { other.currentTime = current.currentTime; if (!current.paused) void other.play().catch(() => {}); } }
      }} />Play both in sync</label></div>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2"><AudioDeck label="Original" url={result?.originalUrl ?? source?.url ?? null} audioRef={originalAudio} subtitle={result?.sourceName ?? source?.name ?? 'Your unprocessed recording'} muted={sync && audible !== 'original'} onPlay={() => syncPlay('original')} onPause={syncPause} onSeek={syncSeek} onError={() => setError('The original audio could not be played.')} /><AudioDeck label="Processed" url={result?.url ?? null} audioRef={processedAudio} subtitle={result ? 'Your rendered pedal chain' : 'Waiting for your first render'} muted={sync && audible !== 'processed'} onPlay={() => syncPlay('processed')} onPause={syncPause} onSeek={syncSeek} onError={() => setError('The processed audio could not be played.')} /></div>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3"><div className="flex items-center gap-2">{sync && <><span className="mr-1 font-mono text-[10px] text-muted-foreground">LISTEN TO</span><Button variant={audible === 'original' ? 'secondary' : 'ghost'} size="sm" aria-pressed={audible === 'original'} onClick={() => changeAudible('original')}>A · Original</Button><Button variant={audible === 'processed' ? 'secondary' : 'ghost'} size="sm" aria-pressed={audible === 'processed'} onClick={() => changeAudible('processed')}>B · Processed</Button></>}</div>{result && <Button asChild variant="link" size="sm"><a href={result.url} download="pedalboard-processed.wav"><ArrowDownToLine />Download WAV</a></Button>}</div>
    </section>
    <LivePanel />
    <footer className="mt-4 flex items-center justify-between border-t border-border pt-4 font-mono text-[9px] text-muted-foreground"><span className="flex items-center gap-2"><Cable className="size-3" />SIGNAL IN. SOMETHING NEW OUT.</span><span>OFFLINE RENDERING · WAV OUTPUT</span></footer>

    <Dialog open={addOpen} onOpenChange={setAddOpen}><DialogContent><DialogHeader><DialogTitle>Add a pedal</DialogTitle><DialogDescription>Pedal library</DialogDescription></DialogHeader><div className="max-h-96 space-y-2 overflow-y-auto">{definitions.map(def => <Button key={def.type} variant="outline" className="h-auto w-full justify-between whitespace-normal py-3 text-left" onClick={() => addPedal(def.type)}><span><span className="block font-semibold">{def.type}</span><span className="mt-1 block text-xs font-normal text-muted-foreground">{def.summary}</span></span><Plus /></Button>)}</div></DialogContent></Dialog>
    <Dialog open={draft !== null} onOpenChange={open => { if (!open) setDraft(null); }}><DialogContent><DialogHeader><DialogTitle>{draft?.index === null ? 'Add change' : 'Edit change'}</DialogTitle><DialogDescription>Timeline automation</DialogDescription></DialogHeader>{draft && <div className="space-y-4"><label className="block text-xs text-muted-foreground">Pedal<select className="control-select mt-2 w-full" value={draft.pedal} onChange={e => { const pedal = pedals.find(p => p.name === e.target.value); const param = definitions.find(d => d.type === pedal?.type)?.parameters[0]; setDraft({ ...draft, pedal: e.target.value, parameter: param?.name ?? '__bypass', value: param?.default ?? true }); }}>{pedals.map(p => <option key={p.name} value={p.name}>{p.type} · {p.name}</option>)}</select></label><div className="grid grid-cols-2 gap-4"><label className="block text-xs text-muted-foreground">Parameter<select className="control-select mt-2 w-full" value={draft.parameter} onChange={e => { const param = draftDefinition?.parameters.find(p => p.name === e.target.value); setDraft({ ...draft, parameter: e.target.value, value: param?.default ?? true }); }}>{draftDefinition?.parameters.map(p => <option key={p.name} value={p.name}>{p.name}</option>)}<option value="__bypass">Bypass</option></select></label><label className="block text-xs text-muted-foreground">Time (seconds)<input className="control-select mt-2 w-full" aria-label="Time (seconds)" type="number" min={0} max={duration} step="0.01" value={draft.time} onChange={e => setDraft({ ...draft, time: Number(e.target.value) })} /></label></div>{draftParameter ? <ParameterControl parameter={draftParameter} value={draft.value} onChange={value => setDraft({ ...draft, value })} exact /> : <label className="flex items-center justify-between text-sm">Bypass pedal<Switch checked={Boolean(draft.value)} onCheckedChange={value => setDraft({ ...draft, value })} /></label>}{error && <p className="text-sm text-destructive" role="alert">{error}</p>}<div className="flex justify-end gap-2 pt-2"><Button variant="ghost" onClick={() => setDraft(null)}>Cancel</Button><Button onClick={saveChange}><Check />{draft.index === null ? 'Add change' : 'Save change'}</Button></div></div>}</DialogContent></Dialog>
  </main>;
}