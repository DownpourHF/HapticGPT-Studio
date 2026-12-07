import {Diagnostic} from './i18n/diagnostics'
import {useI18n} from './i18n'
import { useEffect, useMemo, useRef, useState } from 'react'
import { AudioLines, CircleHelp, MoveHorizontal, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react'
import { api, EventPoint, Metrics, number, Preview } from './api'

export function useResource<T>(url?: string) {
  const [state, set] = useState<{ url?: string; data?: T; error?: string }>({})
  useEffect(() => {
    if (!url) return
    const controller = new AbortController()
    api<T>(url, 'GET', undefined, controller.signal).then(data => set({url, data})).catch((error: Error) => {
      if (!controller.signal.aborted) set({url, error: error.message})
    })
    return () => controller.abort()
  }, [url])
  return state.url === url ? state : {}
}

export function Spark({ preview }: {preview?: Preview}) {
  const {t, display,known} = useI18n()
  const width = 240
  const height = 50
  const count = preview?.min.length ?? 0
  const path = preview?.min.map((value, i) => {
    const x = (i + .5) * width / count
    return `M${x.toFixed(2)},${(25 - value * 24).toFixed(2)}v${((value - preview.max[i]) * 24).toFixed(2)}`
  }).join('')
  return <svg className="spark" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-label={t('peakEnvelopeThumbnail')} role="img">
    <path d="M0 25H240" className="gridline" /><path d={path} className="signal-stroke" />
  </svg>
}

type Range = [number, number]
const x0 = 45
const x1 = 978
const y0 = 19
const y1 = 176
const yc = (y1 + y0) / 2

export function WaveChart({preview, compare, duration, events = [], range, position, select, selection, label = 'Waveform', timelineDuration, tone='haptic'}:
  {preview?: Preview; compare?: Preview; duration: number; events?: EventPoint[]; range?: Range; position?: number;
    select?: (a: number, b: number) => void; selection?: Range; label?: string; timelineDuration?: number; tone?:'haptic'|'audio'}) {
  const {t, display,known} = useI18n()
  const [drag, setDrag] = useState<Range>()
  const active = useRef<number | null>(null)
  const [start, end] = range ?? [0, timelineDuration ?? duration]
  const span = Math.max(.001, end - start)
  const x = (time: number) => x0 + (time - start) / span * (x1 - x0)
  const ticks = Array.from({length: 7}, (_, i) => start + i * span / 6)
  const shown = drag ?? selection
  const clipped = events.filter(event => event.peak_s >= start && event.peak_s <= end)
  const [wavePath,referencePath]=useMemo(()=>[preview,compare].map(data=>data?.min.map((minimum,i)=>{
    const time=(data.time_s[i]+(data.end_s[i]??data.time_s[i]))*.5
    const point=x0+(time-start)/span*(x1-x0)
    return time>=start&&time<=end ? `M${point.toFixed(2)},${(yc-minimum*(y1-yc)).toFixed(2)}v${((minimum-data.max[i])*(y1-yc)).toFixed(2)}` : ''
  }).join('')),[preview,compare,start,end,span])
  function timeAt(event: React.PointerEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect()
    const coordinate = (event.clientX - rect.left) / rect.width * 1000
    return Math.max(start, Math.min(end, start + (coordinate - x0) * span / (x1 - x0)))
  }
  return <svg className={`wave-chart wave-${tone} ${select ? 'interactive' : ''}`} viewBox="0 0 1000 209" preserveAspectRatio="none"
    aria-label={label} role="img"
    onPointerDown={select && (event => {
      event.currentTarget.setPointerCapture(event.pointerId)
      active.current = timeAt(event)
      setDrag([active.current, active.current])
    })}
    onPointerMove={select && (event => {
      if (active.current !== null) setDrag([active.current, timeAt(event)])
    })}
    onPointerCancel={() => { active.current = null; setDrag(undefined) }}
    onPointerUp={select && (event => {
      const first = active.current
      active.current = null
      setDrag(undefined)
      if (first === null) return
      const last = timeAt(event)
      select(Math.min(first, last), Math.max(first, last))
    })}>
    {[1, .5, 0, -.5, -1].map((level, i) => <g key={level}>
      <path d={`M${x0} ${y0 + (y1 - y0) * i / 4}H${x1}`} className={level === 0 ? 'axisline' : 'gridline'} />
      <text x="36" y={y0 + (y1 - y0) * i / 4 + 4} textAnchor="end">{level.toFixed(1)}</text>
    </g>)}
    {ticks.map(tick => <g key={tick}><path d={`M${x(tick)} ${y0}V${y1}`} className="gridline"/>
      <text x={x(tick)} y="197" textAnchor="middle">{tick.toFixed(span < 1 ? 2 : 1)}s</text></g>)}
    {shown && <rect x={Math.max(x0, Math.min(x(shown[0]), x(shown[1])))} y={y0}
      width={Math.max(0, Math.min(x1, Math.max(x(shown[0]), x(shown[1]))) - Math.max(x0, Math.min(x(shown[0]), x(shown[1]))))}
      height={y1-y0} className="selection-fill" />}
    <path d={referencePath} className="reference-stroke" />
    <path d={wavePath} className="signal-stroke" aria-label={t('minAndMaxSamples')} />
    {clipped.map((event, i) => <g key={event.peak_s}><path d={`M${x(event.peak_s)} ${y0}V${y1}`} className="event-line"/>
      <text x={x(event.peak_s)} y="13" textAnchor="middle" className="event-label">{i + 1}</text></g>)}
    {position !== undefined && position >= start && position <= end && <path d={`M${x(position)} ${y0}V${y1}`} className="cursor-line"/>}
  </svg>
}

export function WavePanel({ url, name, metrics, compareUrl, selection, onSelection, position, alignedDuration }:
  {url?: string; name?: string; metrics?: Metrics; compareUrl?: string; selection?: Range; onSelection?: (a: number, b: number) => void;
    position?: number; alignedDuration?:number }) {
  const {t, display,known} = useI18n()
  const [zoom, setZoom] = useState(1)
  const [offset, setOffset] = useState(0)
  const [cursor, setCursor] = useState<number>()
  const duration = metrics?.duration_s ?? 0
  const span = duration / zoom
  const start = offset * (duration - span)
  const params = duration && zoom > 1 ? `?start=${start}&end=${start+span}` : ''
  const { data: preview, error } = useResource<Preview>(url && url + '/waveform' + params)
  const { data: compare } = useResource<Preview>(compareUrl && compareUrl + '/waveform')
  const compareDuration = compare?.end_s.at(-1) ?? 0
  const axisDuration = Math.max(duration || preview?.end_s.at(-1) || 0, compareDuration, alignedDuration ?? 0)
  function select(a: number, b: number) {
    setCursor(a)
    if (b-a >= .005) onSelection?.(a,b)
  }
  return <section className="panel waveform-panel" aria-label={t('waveformViewer')}>
    <div className="panel-head"><div className="head-label"><AudioLines size={17}/><div><h3>{display('waveform')}</h3><span>{name ?? t('canonicalVibration')}</span></div></div>
      <div className="toolbar">
        <button className="icon-btn" type="button" aria-label={t('zoomOut')} disabled={zoom === 1 || !duration} onClick={() => setZoom(Math.max(1, zoom/2))}><ZoomOut size={16}/></button>
        <button className="icon-btn" type="button" aria-label={t('zoomIn')} disabled={zoom === 16 || !duration} onClick={() => setZoom(Math.min(16, zoom*2))}><ZoomIn size={16}/></button>
        <button className="icon-btn" type="button" aria-label={t('resetWaveformZoom')} disabled={zoom === 1 || !duration} onClick={() => {setZoom(1); setOffset(0)}}><RotateCcw size={15}/></button>
      </div>
    </div>
    {error ? <div className="empty small"><Diagnostic message={error}/></div> : !url ? <div className="empty plot-empty"><AudioLines size={30}/><strong>{t('noWaveformSelected')}</strong><span>{t('designAnEffectOrOpenALibrary')}</span></div> :
      <div className="wave-body"><WaveChart preview={preview} compare={compare} duration={axisDuration || 1} events={metrics?.events}
        range={zoom > 1 ? [start, start+span] : undefined} select={select}
        selection={selection ?? (cursor===undefined?undefined:[cursor,cursor])} position={position}/>
        {!preview && <div className="plot-loading" role="status">{t('loadingWaveform')}</div>}
      </div>}
    <div className="panel-foot"><span>{duration ? `${number(duration)} s · 8 kHz · ${t('relativeScale')}` : t('timeSRelativeFullScale')}</span>
      {zoom > 1 ? <label className="pan"><MoveHorizontal size={15}/><input aria-label={t('panWaveform')} type="range" min="0" max="1" step=".001" value={offset} onChange={event => setOffset(+event.target.value)}/><span>{zoom}×</span></label> :
        <span className="wave-legend"><i/> {t('current')}{compare && <><i className="compare-mark"/> {t('reference')}</>}</span>}</div>
  </section>
}

type Spectrum = { frequency_hz: number[]; power_fraction: number[]; fft_bin_spacing_hz: number }
type Spectrogram = { hz: number[]; time_s: number[]; dbfs: number[][] }

function SpectrogramPlot({ url }: {url: string}) {
  const {t, display,known} = useI18n()
  const {data, error} = useResource<Spectrogram>(url + '/spectrogram')
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (!data || !canvas.current) return
    const ctx = canvas.current.getContext('2d')
    if (!ctx) return
    const width = canvas.current.width = data.time_s.length
    const height = canvas.current.height = data.hz.length
    for (let x = 0; x < width; x++) for (let y = 0; y < height; y++) {
      const level = Math.min(1, Math.max(0, (data.dbfs[x][y] + 80) / 80))
      ctx.fillStyle = `rgb(${Math.round(13+115*level)}, ${Math.round(24+226*level)}, ${Math.round(30+183*level)})`
      ctx.fillRect(x, height-1-y, 1, 1)
    }
  }, [data])
  return <>{error ? <Diagnostic message={error}/> : <canvas ref={canvas} className="spectrogram" aria-label={t('computedShortTimeFourierTransform')}/>}
    <div className="plot-caption">0–{number(data?.hz.at(-1),0)} {t('hz')} {number(data?.time_s.at(-1))} {t('s80To0Dbfs')}</div></>
}

export function FrequencyPlot({ url, metrics }: {url: string; metrics?: Metrics}) {
  const {t, display,known} = useI18n()
  const [tab, setTab] = useState<'Spectrum' | 'Envelope' | 'Spectrogram'>('Spectrum')
  const { data, error } = useResource<Spectrum>(tab === 'Spectrum' ? url + '/spectrum' : undefined)
  const freqMax = Math.max(800, Math.min(4000, Math.ceil((metrics?.dominant_hz ?? 0)/400)*400))
  const peak = Math.max(.000001, ...(data?.power_fraction ?? []))
  const spectrumPoints = data?.frequency_hz.map((hz, i) => ({hz, power: data.power_fraction[i]})).filter(row => row.hz <= freqMax) ?? []
  const envelope = metrics?.envelope_rms ?? []
  return <section className="inspect-section">
    <div className="tabs compact" role="tablist" aria-label={t('signalPlots')}>{(['Spectrum', 'Envelope', 'Spectrogram'] as const).map(value =>
      <button type="button" role="tab" aria-selected={value === tab} key={value} onClick={() => setTab(value)}>{known(value)}</button>)}</div>
    {error && <div className="warning"><Diagnostic message={error}/></div>}
    {tab === 'Spectrogram' ? <SpectrogramPlot url={url}/> : <>
      <svg className="frequency-chart" viewBox="0 0 300 103" preserveAspectRatio="none" role="img" aria-label={known(tab) + ' · ' + t('preview')}>
        {[12, 36, 60, 84].map(y => <path key={y} d={`M6,${y}H294`} className="gridline"/>)}
        {tab === 'Spectrum' ? <>
          <path d={spectrumPoints.map((row, i) => `${i ? 'L' : 'M'}${6+row.hz/freqMax*288},${84-Math.sqrt(row.power/peak)*70}`).join('')} className="signal-stroke"/>
          {metrics?.dominant_hz != null && <path d={`M${6+metrics.dominant_hz/freqMax*288},8V84`} className="event-line"/>}
          <text x="6" y="100">{t('0Hz')}</text><text x="150" y="100" textAnchor="middle">{freqMax/2} Hz</text><text x="294" y="100" textAnchor="end">{freqMax} Hz</text>
        </> : <>
          <path d={envelope.map((v, i) => `${i ? 'L' : 'M'}${6+i/Math.max(1,envelope.length-1)*288},${84-v*70}`).join('')} className="signal-stroke"/>
          <text x="6" y="100">{t('0S')}</text><text x="294" y="100" textAnchor="end">{number(metrics?.duration_s)} s</text>
        </>}
      </svg>
      <div className="plot-caption">{tab === 'Spectrum' ? <><CircleHelp size={13}/> {t('fftPowerFractionSquareRootDisplay')}</> : t('rmsEnvelopeRelativeFullScale')}</div>
    </>}
  </section>
}
