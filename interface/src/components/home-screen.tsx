import { useEffect, useState } from 'react';
import { ArrowRight, AudioLines, Guitar, SlidersHorizontal, Upload } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { LIVE_URL, liveGet } from '@/lib/live';

export type Mode = 'home' | 'upload' | 'live';

export function Brand({ subtitle = 'Guitar effects studio' }: { subtitle?: string }) {
  return <div className="flex items-center gap-3.5"><div className="brand-mark"><SlidersHorizontal className="size-5" /></div><h1 className="text-[27px] font-extrabold">Pedalboard<span className="text-primary">.</span></h1><span className="ml-3 hidden border-l border-border pl-5 font-mono text-[10px] uppercase text-muted-foreground md:block">{subtitle}</span></div>;
}

/** Is the local live-control server running?  (python -m pedalboard2.live_server) */
function useLiveServer() {
  const [up, setUp] = useState<boolean | null>(null);
  useEffect(() => {
    let stopped = false;
    const poll = () => liveGet('/live/health', 1500).then(() => !stopped && setUp(true), () => !stopped && setUp(false));
    void poll();
    const id = setInterval(() => void poll(), 3000);
    return () => { stopped = true; clearInterval(id); };
  }, []);
  return up;
}

export function HomeScreen({ onChoose }: { onChoose: (mode: Mode) => void }) {
  const liveUp = useLiveServer();
  return <main className="workspace">
    <header className="app-header"><Brand /></header>
    <section className="home" aria-label="Choose how to start">
      <div className="section-heading"><div className="section-label">What would you like to do?</div><span className="font-mono text-[10px] text-muted-foreground">PICK ONE · YOU CAN SWITCH ANY TIME</span></div>
      <div className="home-grid">
        <button type="button" className="mode-card" data-tone="0" onClick={() => onChoose('upload')}>
          <span className="platter" aria-hidden />
          <span className="mode-icon"><Upload className="size-6" /></span>
          <span className="mode-title">Upload a recording</span>
          <span className="mode-text">Drop in a guitar take (WAV, FLAC or OGG, up to 60 seconds), build a pedal chain, change knobs over time, then hear the original next to the processed version.</span>
          <span className="mode-foot"><span className="lcd-chip"><AudioLines className="size-3" />WORKS ANYWHERE</span><span className="mode-go">Start <ArrowRight className="size-4" /></span></span>
        </button>
        <button type="button" className="mode-card" data-tone="1" onClick={() => onChoose('live')}>
          <span className="platter" aria-hidden />
          <span className="mode-icon"><Guitar className="size-6" /></span>
          <span className="mode-title">Live recording</span>
          <span className="mode-text">Plug your guitar into your audio interface and play through the pedals in real time. The sound is processed on this computer, so there is no delay from the internet.</span>
          <span className="mode-foot"><span className="lcd-chip"><span className={`status-dot ${liveUp ? 'online' : ''}`} />{liveUp === null ? 'LOOKING FOR LIVE SERVER' : liveUp ? 'LIVE SERVER READY' : 'LIVE SERVER NOT RUNNING'}</span><span className="mode-go">Start <ArrowRight className="size-4" /></span></span>
        </button>
      </div>
      {liveUp === false && <p className="mt-4 font-mono text-[11px] text-muted-foreground">To play live, run <code className="text-foreground">python -m pedalboard2.live_server --input 1 --output 2 --block 128</code> on this computer (see the README), then pick Live recording. Looking for {LIVE_URL}.</p>}
    </section>
  </main>;
}

export function BackButton({ onClick }: { onClick: () => void }) {
  return <Button variant="outline" size="sm" onClick={onClick}>← Home</Button>;
}
