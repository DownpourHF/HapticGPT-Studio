import {Diagnostic} from './i18n/diagnostics'
import {useI18n} from './i18n'
import { useState } from 'react'
import { Activity, AudioLines, Check, ChevronDown, ChevronRight, CircleAlert, Clock3, Cpu,
  Download, Fingerprint, GitCompareArrows, LoaderCircle, Radio, Save, SlidersHorizontal, Sparkles, Workflow } from 'lucide-react'

import { api, Candidate, Job, Metrics, nice, number, Preview, SignalRef, settled, Turn, Version, Worker } from './api'
import { FrequencyPlot, Spark, useResource } from './plots'

export function StatusPill({ status, label }: {status?: string; label?: string}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const tone = ['fail', 'failed', 'error', 'interrupted'].includes(status ?? '') ? 'error' :
    ['completed', 'pass', 'ready', 'idle'].includes(status ?? '') ? 'success' :
    ['partial', 'unknown', 'unavailable', 'cancellation_requested'].includes(status ?? '') ? 'notice' : ''
  return <span className={`status-pill ${tone}`}>{(label && known(label)) || known(nice(status)) || t('unknown')}</span>
}

export function Progress({ turn, job, cancel }: {turn?: Turn; job?: Job; cancel?: () => void}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const value = job ?? turn
  if (!value) return null
  const done = settled(value.status)
  const state = value.cancellation_requested && !done ? 'cancellation_requested' : value.stage && !done ? value.stage : value.status
  const reason = job?.failure?.reason ?? turn?.error?.detail ?? turn?.termination_reason
  return <section className={`task-strip ${done ? '' : 'task-active'}`} aria-label={t('taskStatus')} aria-live="polite">
    <div className="task-main"><span className="task-symbol">{done ? value.status === 'completed' ? <Check size={17}/> :
      <CircleAlert size={17}/> : <LoaderCircle size={17} className="spin"/>}</span>
      <div><strong>{state === 'cancellation_requested' ? t('cancellationRequested') :
        job && state==='loading' ? t('loadingModelStage') : known(nice(state))}</strong>
        <div className="task-meta">{turn?.requested_model && !done && state?.startsWith('online_planning') ?
          `${turn.requested_model}${turn.requested_reasoning_effort ? ' · ' + turn.requested_reasoning_effort : ''}` :
          state === 'planning_recovery' ? `${turn?.requested_model ?? 'Planner'} · bounded recovery attempt ${turn?.planner_attempt}` :
          turn?.current_tool && !done ? nice(turn.current_tool) : job?.task === 'audio' ? t('sound2hapAudioRequest') :
          job ? t('hapticgenTextRequest') : t('designAgent')}{job?.backend && ` · ${job.backend.toUpperCase()} ${job.precision ?? ''}`}
          {!!job?.fallbacks?.length && t('cpuFallback')}</div></div></div>
    <div className="task-details">
      {job?.target_candidates != null && <span>{job.candidate_count ?? 0}/{job.target_candidates} {t('candidates')}{job.target_met ? t('targetMet') : ''}</span>}
      {!!job?.valid_candidates?.some(c=>c.generation_source==='cached')&&<span>{t('runtimeCachedResult')}</span>}
      {!!job?.failed_attempts && <span>{job.failed_attempts} {t('failed')}</span>}
      {turn?.completed_generation_candidates != null && <span>{turn.completed_generation_candidates} {t('generated')}</span>}
      {turn?.completed_tool_calls != null && !done && <span>{turn.completed_tool_calls} {t('toolCallsFinished')}</span>}
      {value.elapsed_s != null && <span><Clock3 size={13}/>{number(value.elapsed_s, 1)} s</span>}
      {!done && cancel && <button className="button small-btn" disabled={value.cancellation_requested} type="button" onClick={cancel}>{t('cancel')}</button>}
    </div>{reason && <div className="task-reason"><Diagnostic message={reason}/></div>}
  </section>
}

export function CandidateCards({ rows, focus, compare, onFocus, onCompare }: {
  rows: SignalRef[]; focus?: SignalRef; compare?: SignalRef; onFocus: (value: SignalRef) => void; onCompare: (value: SignalRef) => void
}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const [sort, setSort] = useState('order')
  if (!rows.length) return null
  const domains = [...new Set(rows.flatMap(r => r.candidate?.reward?.task ? [r.candidate.reward.task] : []))]
  const candidates = [...rows]
  if (sort === 'duration') candidates.sort((a,b) => (a.candidate?.properties?.duration_s ?? Infinity) - (b.candidate?.properties?.duration_s ?? Infinity))
  if (sort === 'reward' && domains.length === 1) candidates.sort((a,b) => (b.candidate?.reward?.score ?? -Infinity) - (a.candidate?.reward?.score ?? -Infinity))
  if (sort === 'constraints') candidates.sort((a,b) => rank(b.candidate) - rank(a.candidate))
  return <section className="candidate-section">
    <div className="section-head"><div><h3>{display('candidateComparison')} <span className="inline-count">{rows.length}</span></h3></div>
      <label className="inline-label">{t('sort')} <select aria-label={t('sortCandidates')} value={sort} onChange={event => setSort(event.target.value)}>
        <option value="order">{t('runOrder')}</option><option value="constraints">{t('constraints')}</option><option value="duration">{t('duration')}</option>
        {domains.length === 1 && <option value="reward">{domains[0] === 'text' ? t('text') : t('audio')} {t('reward')}</option>}
      </select></label>
    </div>
    <div className="candidate-grid">{candidates.map(item => <CandidateCard key={item.url} item={item}
      active={focus?.url === item.url} compared={compare?.url === item.url} onFocus={() => onFocus(item)} onCompare={() => onCompare(item)}/>)}</div>
  </section>
}

function rank(item?: Candidate) {
  const status = item?.constraints?.hard_constraints
  return status === 'pass' ? 2 : status === 'fail' ? 0 : 1
}

function CandidateCard({ item, active, compared, onFocus, onCompare }:
  {item:SignalRef; active:boolean; compared:boolean; onFocus:()=>void; onCompare:()=>void}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const c = item.candidate
  const original = c?.waveform_preview ?? c?.analysis?.waveform_preview
  const { data: preview } = useResource<Preview>(!original ? item.url + '/waveform?bins=72' : undefined)
  const { data: properties } = useResource<Metrics>(!c?.properties?.duration_s ? item.url + '/analysis' : undefined)
  const p = c?.properties?.duration_s ? c.properties : properties
  return <article className={`candidate ${active ? 'selected' : ''}`}>
    <button className="candidate-focus" aria-pressed={active} onClick={onFocus} type="button">
      <span className="candidate-top"><strong>{signalTitle(item)}</strong><StatusPill status={c?.constraints?.hard_constraints}/></span>
      <span className="candidate-source">{sourceLabel(item.source ?? '')}{c?.generator_id && ` · ${c.generator_id}`}</span>
      <Spark preview={original ?? preview}/>
      <span className="candidate-metrics">{number(p?.duration_s)} s <span>·</span> {number(p?.dominant_hz, 1)} Hz <span>·</span> {t('peak')} {number(p?.peak_relative, 3)}</span>
      <span className="candidate-metrics">{p?.events && `${t('events')} ${p.events.length} · `}{c?.reward ?
        `${known(nice(c.reward.task))} · ${t('audiencePrediction',{score:number(c.reward.score,3),rank:c.reward.rank})}` : t('rewardAlt')}
        {c?.seed != null && ` · ${t('seed')} ${c.seed}`}</span>
      {c?.semantic_score != null && <span className="candidate-metrics">{t('semanticMatch')} {number(c.semantic_score, 3)}</span>}
    </button>
    <button className={`subtle-btn compare-button ${compared ? 'active' : ''}`} type="button"
      aria-pressed={compared} onClick={onCompare}><GitCompareArrows size={14}/>{compared ? t('reference') : t('aBCompare')}</button>
  </article>
}

export function ToolTimeline({ turn, open = false }: {turn: Turn; open?: boolean}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const plan = turn.design_plan ?? []
  const calls = turn.tool_calls ?? []
  const intent = turn.parsed_intent ?? turn.intent
  if (!calls.length && !plan.length && !intent) return null
  return <details className="disclosure timeline-disclosure" open={open || undefined}>
    <summary><Workflow size={16}/> <span>{t('designPlanToolTrace')}</span><span className="summary-meta">{calls.length} {t('calls')}</span><ChevronDown size={16}/></summary>
    <div className="disclosure-body">
      {intent && <dl className="intent-grid">{Object.entries({
        Effect: intent.target_effect, Strategy: intent.strategy, Duration: typeof intent.duration_s === 'number' ? `${intent.duration_s} s` : undefined,
        Events: intent.events, Frequency: intent.frequency_hz,
      }).filter(([,v]) => v != null && v !== '').map(([key,v]) => <div key={key}><dt>{known(key)}</dt><dd>{String(v)}</dd></div>)}</dl>}
      <ol className="trace">{plan.map(step => <li key={step.step_id}><b>{nice(step.tool)}</b><span>{step.purpose}</span></li>)}</ol>
      {Array.isArray(intent?.phases) && !!intent.phases.length && <div className="phase-labels">{intent.phases.map((step, index) =>
        <span key={index}>{String(step.effect)} · {number(step.offset_s)} s</span>)}</div>}
      {calls.length > 0 && <details className="nested"><summary>{t('recordedCalls')}</summary><ol className="trace">
        {calls.map((call, i) => <li key={i}><b>{nice(call.tool)}</b><span>{known(nice(call.status))}{call.elapsed_s != null && ` · ${number(call.elapsed_s,3)} s`}
          {typeof call.result?.recipe_id === 'string' && ` · Recipe ${call.result.recipe_id.slice(0,12)}`}</span></li>)}
      </ol></details>}
      <details className="nested"><summary>{t('downloadStructuredTurnRecord')}</summary><a className="subtle-btn" download={`turn-${turn.turn_id}.json`}
        href={'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(turn))}><Download size={14}/> {t('json')}</a></details>
    </div>
  </details>
}

export function CorrectionPanel({turn,compact=false}: {turn?: Turn;compact?:boolean}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  if (!turn?.corrections?.length) return null
  const winner = turn.candidates?.find(candidate => candidate.signal_id === turn.selected_signal)
  const counts = turn.candidates?.map(candidate => candidate.properties?.events?.length).filter(value => value != null)
  const bestOriginalReward = Math.max(...(turn.candidates ?? []).filter(candidate =>
    candidate.source === 'HapticGen' || candidate.source === 'Cache').flatMap(candidate => candidate.reward ? [candidate.reward.score] : []))
  const first = turn.corrections[0]
  const recheck = turn.corrections.filter(row=>row.after?.constraints).at(-1)
  const events = first.before?.properties?.events
  const constraint = (turn.parsed_intent ?? turn.intent)?.events
  const steps = [
    {label:t('correctionConstraint'), value:typeof constraint==='number'?t('events')+' '+constraint:undefined},
    {label:t('correctionInitial'), value:events&&t('correctedEventCount',{count:events.length})},
    {label:t('correctionDetected'), value:first.trigger?.length?first.trigger.map(check=>known(nice(check.kind))).join(' · '):undefined},
    {label:t('correctionAction'), value:turn.corrections.map(row=>row.action?.purpose??known(nice(row.action?.tool))).filter(Boolean).join(' · ')},
    {label:t('correctionRecheck'), value:recheck&&known(nice(recheck.after?.constraints?.hard_constraints))},
    {label:t('correctionFinal'), value:winner&&sourceLabel(winner.source)},
  ]
  return <div className="correction"><span className="correction-icon"><Sparkles size={18}/></span><div>
    <strong>{t('automaticConstraintCorrection')}</strong>
    <ol className="correction-steps">{steps.filter(row=>row.value).map(row=><li key={row.label}><b>{row.label}</b><span>{row.value}</span></li>)}</ol>
    <p>{winner?.source ?? t('corrected')} {display('candidate')} {known(nice(winner?.constraints?.hard_constraints))} {display('hardConstraints')} {counts?.length ? " · "+t('estimatedEvents',{events:counts.join(' / ')}) : ''}</p>
    {!compact&&winner?.reward?.task === 'text' && Number.isFinite(bestOriginalReward) &&
      <p>{display('textRewardEstimateSelected')} {number(winner.reward.score,3)} {display('highestOriginal')} {number(bestOriginalReward,3)}.</p>}
    {!compact&&<p>{display('candidateSelectionPrioritizesHardConstraintsBeforeModel')}</p>}
  </div></div>
}

type Description = { sensory_description: {en: string; zh: string}; possible_associations: {association: string; evidence_asset_id: string}[];
  retrieved_evidence: {asset_id: string; name: string; score: number}[] }

export function Inspector({ signal, metrics, compare, compareMetrics, language, onSave, onEdit, onClose }:
  {signal?:SignalRef; metrics?:Metrics; compare?:SignalRef; compareMetrics?:Metrics; language:'en'|'zh'|'bilingual';
    onSave?:()=>void; onEdit?:()=>void; onClose:()=>void}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const [tab, setTab] = useState<'Inspect'|'History'>('Inspect')
  const [understand, setUnderstand] = useState(false)
  const { data: description, error } = useResource<Description>(understand && signal ? signal.url + '/describe' : undefined)
  const { data: meta } = useResource<{canonical_sha256:string; provenance:{processing_history?:Record<string,unknown>[]}}>(
    signal && tab === 'History' ? signal.url + '/metadata' : undefined)
  const c = signal?.candidate
  return <aside className="inspector" aria-label={t('signalInspector')}>
    <div className="inspector-title"><Activity size={17}/><h2>{display('signalInspector')}</h2>
      <button className="icon-btn" type="button" aria-label={t('collapseInspector')} onClick={onClose}><ChevronRight size={17}/></button></div>
    <div className="inspector-content">{!signal ? <div className="empty inspector-empty"><SlidersHorizontal size={27}/><strong>{t('noSignalSelected')}</strong>
      <span>{t('signalMeasurementsFrequencyAndConstraintsAppearHere')}</span></div> : <>
      <div className="inspect-name"><span className="signal-marker"><AudioLines size={17}/></span><div><h3>{signalTitle(signal)}</h3><span>{signal.source ? sourceLabel(signal.source) : t('canonicalVibration')}</span></div></div>
      <div className="tabs inspector-tabs" role="tablist" aria-label={t('inspectorPanels')}>{(['Inspect','History'] as const).map(value =>
        <button type="button" role="tab" aria-selected={value === tab} key={value} onClick={() => setTab(value)}>{known(value)}</button>)}</div>
      {tab === 'Inspect' ? <>
        <dl className="metric-grid">
          <div><dt>{t('duration')}</dt><dd>{number(metrics?.duration_s)} <small>s</small></dd></div>
          <div><dt>{t('dominantFrequency')}</dt><dd>{number(metrics?.dominant_hz,1)} <small>Hz</small></dd></div>
          <div><dt>{t('peak')}</dt><dd>{number(metrics?.peak_relative,3)} <small>FS</small></dd></div>
          <div><dt>RMS</dt><dd>{number(metrics?.rms_relative,3)} <small>FS</small></dd></div>
        </dl>
        <FrequencyPlot key={signal.url} url={signal.url} metrics={metrics}/>
        <section className="inspect-section"><h4>{display('evaluation')}</h4>
          <div className="data-row"><span>{t('hardConstraintsAlt')}</span><StatusPill status={c?.constraints?.hard_constraints}/></div>
          <div className="data-row"><span>{c?.reward ? nice(c.reward.task) : t('model')} {t('reward')}</span><b>{number(c?.reward?.score,3)}</b></div>
          <div className="data-row"><span>{t('semanticMatch')} <small>{t('heuristic')}</small></span><b>{number(c?.semantic_score,3)}</b></div>
          {c?.constraints?.checks.map((check,index) => <div key={index} className="data-row"><span>{nice(check.kind)}
            {check.measured != null && ` · ${typeof check.measured === 'number' ? number(check.measured,3) : typeof check.measured === 'object' ? JSON.stringify(check.measured) : check.measured}`}</span><StatusPill status={check.status}/></div>)}
        </section>
        {compare && <section className="inspect-section"><h4>A/B · {signalTitle(compare)}</h4>
          <div className="data-row"><span>{t('durationAlt')}</span><b>{number(metrics && compareMetrics && metrics.duration_s-compareMetrics.duration_s)} s</b></div>
          <div className="data-row"><span>{t('peakAlt')}</span><b>{number(metrics && compareMetrics && metrics.peak_relative-compareMetrics.peak_relative,3)} FS</b></div>
          <div className="data-row"><span>{t('rms')}</span><b>{number(metrics && compareMetrics && metrics.rms_relative-compareMetrics.rms_relative,3)} FS</b></div>
          <div className="data-row"><span>{t('dominant')}</span><b>{number(metrics?.dominant_hz != null && compareMetrics?.dominant_hz != null ? metrics.dominant_hz-compareMetrics.dominant_hz : undefined,1)} Hz</b></div>
        </section>}
        <details className="disclosure inspect-details" onToggle={event => setUnderstand(event.currentTarget.open)}>
          <summary><Sparkles size={15}/><span>{t('understandSignal')}</span><ChevronDown size={15}/></summary>
          <div className="disclosure-body"><dl className="inline-metrics"><dt>{t('spectralCentroid')}</dt><dd>{number(metrics?.centroid_hz,1)} Hz</dd>
            <dt>{t('envelopeEvents')}</dt><dd>{metrics?.events.length ?? '—'}</dd><dt>{t('quietFraction')}</dt><dd>{number(metrics?.quiet_fraction,3)}</dd>
            <dt>{t('intensityTrend')}</dt><dd>{nice(metrics?.envelope_trend)}</dd></dl>
            <h4>{display('frequencyBandEnergy')}</h4>
            {metrics?.band_energy_fraction.map((value,i) => <div className="band" key={i}><span>{metrics.band_edges_hz[i]}–{metrics.band_edges_hz[i+1]} Hz</span>
              <meter min={0} max={1} value={value}/><b>{number(value,3)}</b></div>)}
            {error && <Diagnostic message={error}/>}
            {description && <><h4>{display('measuredDescription')}</h4>{(language !== 'zh' || !description.sensory_description.zh) && <p lang="en">{description.sensory_description.en}</p>}{(language !== 'en' || !description.sensory_description.en) && <p lang="zh-CN">{description.sensory_description.zh}</p>}
              {description.possible_associations.length > 0 && <><h4>{display('inferredAssociations')}</h4><p>{description.possible_associations.map(a => a.association).join(' · ')}</p></>}
              <h4>{display('similarLibraryAssets')}</h4>{description.retrieved_evidence.map(a => <div className="data-row" key={a.asset_id}><span>{a.name}</span><b>{number(a.score,3)}</b></div>)}</>}
          </div>
        </details>
      </> : <section className="inspect-section provenance"><h4><Fingerprint size={16}/> {display('canonicalSha256')}</h4>
        <code>{meta?.canonical_sha256 ?? c?.canonical_sha256 ?? t('loading')}</code>
        <h4>{display('processingHistory')}</h4>
        {meta?.provenance.processing_history?.map((row, i) => <details className="nested" key={i}><summary>{i+1}. {nice(String(row.type ?? row.operation))}</summary>
          <pre>{JSON.stringify(row.parameters, null, 2)}</pre></details>)}
        {signal.version?.recipe && <a className="subtle-btn" download="dsp-recipe.json"
          href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(signal.version.recipe,null,2))}><Download size={14}/> {t('dspRecipe')}</a>}
      </section>}
    </>}</div>
    {signal && <div className="inspector-actions">
      {onEdit && <button className="button small-btn" onClick={onEdit} type="button"><SlidersHorizontal size={15}/> {t('edit')}</button>}
      {onSave && <button className="button small-btn" onClick={onSave} type="button"><Save size={15}/> {t('save')}</button>}
      {!(signal.url.startsWith('/api/demos/C/') || signal.url.startsWith('/api/demos/D/') || signal.source==='HapticCap Local') &&
        <a className="button small-btn" href={signal.url + '/export'} download><Download size={15}/> WAV</a>}
    </div>}
  </aside>
}

export function DeviceControls({session, signal, report}: {session:string; signal?:string; report:(text:string)=>void}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const [gain, setGain] = useState(.2)
  const {data} = useResource<{label:string; connected:boolean}>('/api/device')
  const {data: cap} = useResource<{adapter: string | null; output_units: string | null}>('/api/device/capabilities')
  async function send(action: 'play'|'stop') {
    try {
      const state = await api<{label:string}>('/api/device/' + action, 'POST', action === 'play' ? { session, signal, gain } : undefined)
      report(state.label)
    } catch (error) {report((error as Error).message)}
  }
  return <section className="settings-card"><h3><Radio size={18}/> {display('deviceOutput')}</h3><div className="data-row"><span>{t('device')}</span><b>{data?.label ? known(data.label) : t('checking')}</b></div>
    <div className="data-row"><span>{t('adapterCalibratedOutput')}</span><b>{cap?.adapter ?? '—'} / {cap?.output_units ?? '—'}</b></div>
    <label className="field">{t('deviceGain')} {number(gain,2)}<input type="range" min="0" max=".5" step=".05" value={gain} onChange={e => setGain(+e.target.value)}/></label>
    <div className="toolbar"><button className="button" disabled={!signal} type="button" onClick={() => void send('play')}>{t('playHaptic')}</button>
      <button className="button" type="button" onClick={() => void send('stop')}>{t('stop')}</button></div>
  </section>
}

export function Hardware({workers, rss}: {workers:Record<string,Worker>|undefined;rss?:Record<string,number>}) {
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  return <div className="worker-list">{Object.entries(workers ?? {}).map(([name,value]) => <div className="data-row" key={name}>
    <span><Cpu size={15}/> {name==='reward'?t('runtimeRewardWorker'):name.startsWith('text_')?
      'HapticGen · '+name.slice(5).replace('_',' ').toUpperCase():name==='audio_cpu_fp32'?'Sound2Hap · CPU FP32':name}</span>
    <small>{t('runtimeLoads',{count:value.starts})}</small>
    {value.ready && <small>PID {value.ready.pid} · {number(value.ready.preload_s,1)} {t('sLoad')}
      {rss?.[value.ready.pid]!==undefined&&` · RSS ${number(rss[value.ready.pid]/1024**2,0)} MiB`}</small>}
    <StatusPill status={value.state} label={({idle:'Ready',busy:'Generating',stopped:'Not Loaded',not_loaded:'Not Loaded'} as Record<string,string>)[value.state]}/>
  </div>)}</div>
}
