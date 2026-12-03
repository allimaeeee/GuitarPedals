import { useState, type RefObject } from 'react';
import { Play, Pause, AudioLines, Volume2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { formatTime } from '@/lib/pedalboard';

type Props = {
  label: string;
  url: string | null;
  audioRef: RefObject<HTMLAudioElement | null>;
  subtitle?: string;
  muted?: boolean;
  onPlay?: () => void;
  onPause?: () => void;
  onSeek?: (time: number) => void;
  onMetadata?: (duration: number) => void;
  onError?: () => void;
};

export function AudioDeck({ label, url, audioRef, subtitle, muted = false, onPlay, onPause, onSeek, onMetadata, onError }: Props) {
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(1);
  return <div className="audio-deck">
    <div className="mb-3 flex items-center justify-between gap-3">
      <span className="flex items-center gap-2 text-xs font-semibold"><AudioLines className="size-3.5 text-muted-foreground" />{label}</span>
      <span className="truncate text-[10px] text-muted-foreground">{subtitle ?? (url ? 'Ready to play' : 'No audio yet')}</span>
    </div>
    <div className="flex items-center gap-3">
      <Button variant="secondary" size="icon" aria-label={`${playing ? 'Pause' : 'Play'} ${label}`} disabled={!url} onClick={() => {
        const audio = audioRef.current;
        if (!audio) return;
        if (audio.paused) void audio.play().catch(() => onError?.()); else audio.pause();
      }}>{playing ? <Pause /> : <Play />}</Button>
      <input aria-label={`Seek ${label}`} className="audio-progress min-w-0 flex-1" type="range" min={0} max={duration || 1} step={0.01} value={Math.min(time, duration || 1)} disabled={!url} onChange={e => {
        const next = Number(e.target.value);
        if (audioRef.current) audioRef.current.currentTime = next;
        setTime(next);
        onSeek?.(next);
      }} />
      <span className="shrink-0 font-mono text-[10px] text-muted-foreground">{formatTime(time)} / {formatTime(duration)}</span>
    </div>
    {url && <audio ref={audioRef} src={url} muted={muted} preload="metadata"
      onLoadedMetadata={e => { setDuration(e.currentTarget.duration); setTime(0); setPlaying(false); onMetadata?.(e.currentTarget.duration); }}
      onTimeUpdate={e => setTime(e.currentTarget.currentTime)}
      onPlay={() => { setPlaying(true); onPlay?.(); }}
      onPause={() => { setPlaying(false); onPause?.(); }}
      onEnded={() => setPlaying(false)}
      onError={onError}
    />}
    {url && <div className="mt-2 flex items-center justify-end gap-2"><Volume2 className="size-3 text-muted-foreground" /><input className="audio-progress max-w-16" type="range" aria-label={`${label} volume`} min={0} max={1} step={0.01} value={volume} onChange={e => { setVolume(Number(e.target.value)); if (audioRef.current) audioRef.current.volume = Number(e.target.value); }} /></div>}
  </div>;
}