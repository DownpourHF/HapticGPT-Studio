import {useEffect, useRef, useState, type ReactNode} from 'react'
import {ArrowLeft, ChevronLeft, ChevronRight, Maximize, Minimize, Square} from 'lucide-react'
import {number, settled, type Candidate, type Job, type Metrics, type Preview, type Session, type SessionList, type SignalRef} from './api'
import {CorrectionPanel, ToolTimeline} from './components'
import {currentClip, handle, type DesktopDevice, type Meta} from './device'
import {LanguageSelector, useI18n} from './i18n'
import {WaveChart, useResource} from './plots'
import {Together} from './together'

export const chapters = [
  ['Generation and Reward','Open the scored HapticGen candidates.','USB HapticGen','text','audienceGeneration'],
  ['Agent Design','Show both turns and the strength edit.','USB Agent','agent','audienceAgent'],
  ['Automatic Correction','Inspect Two Short Taps and its event-count check.','','correction','audienceCorrection'],
  ['Audio and Touch','Play the saved Sound2Hap source and selected candidate together.','USB Sound2Hap','audio','audienceAudio'],
  ['Experience Lab','Choose spatial motion or a charge-and-release effect.','','experience','audienceExperience'],
] as const

function SignalStage({sources,device,gain,audioUrl,sequential,compact=false}:{sources:SignalRef[];device:DesktopDevice;gain:number;audioUrl?:string;
  sequential?:[SignalRef,SignalRef];compact?:boolean}){
  const {t,signalTitle} = useI18n()
  const [selected,setSelected] = useState('')
  const [audioTime,setAudioTime] = useState<number>()
  const audio = useRef<HTMLAudioElement>(null)
  const signal = sources.find(row=>row.url===selected) ?? sources[0]
  const {data:metrics} = useResource<Metrics>(signal && signal.url+'/analysis')
  const {data:preview} = useResource<Preview>(!compact&&signal ? signal.url+'/waveform' : undefined)
  const {data:meta} = useResource<Meta>(signal && signal.url+'/metadata')
  const {data:audioPreview} = useResource<Preview>(audioUrl && audioUrl+'/preview')
  if(!signal)return <p className="panel audience-empty">{t('audienceUnavailable')}</p>
  const duration=Math.max(metrics?.duration_s??0,preview?.duration_s??0,audioPreview?.duration_s??0)
  const active=currentClip(device.playback)
  const position=active && meta && active.source_canonical_sha256===meta.canonical_sha256
    ? device.playback.clip_position_s : audioTime
  const recipe={left_gain:1,right_gain:1,remove_dc:device.dc,master_gain:gain,sample_format:device.status.sample_format}
  const body={source:handle(signal,meta),recipe}
  return <section className="panel audience-signal">
    {sources.length>1&&<div className="toolbar wrap audience-candidates">{sources.map(source=><button key={source.url}
      type="button" className="button" aria-pressed={source.url===signal.url} onClick={()=>setSelected(source.url)}>
      <b>{signalTitle(source)}</b>
      {source.candidate?.reward&&<span>{t('audiencePrediction',{score:number(source.candidate.reward.score,3),rank:source.candidate.reward.rank})}</span>}
    </button>)}</div>}
    {audioUrl&&<>
      <h2>{t('sourceAudio')}</h2>
      <WaveChart tone="audio" preview={audioPreview} duration={duration||1} position={audioTime} label={t('sourceAudioWaveform')}/>
      <audio ref={audio} src={audioUrl} controls preload="metadata" aria-label={t('sourceAudioPlayback')}
        onTimeUpdate={e=>setAudioTime(e.currentTarget.paused?undefined:e.currentTarget.currentTime)}
        onPause={()=>setAudioTime(undefined)} onEnded={()=>setAudioTime(undefined)}/>
    </>}
    <h2>{signalTitle(signal)}</h2>
    <div className="toolbar wrap audience-play">
      <button className="button primary" disabled={!device.status.connected||!meta} type="button"
        onClick={()=>void device.play(body)}>{t('playSelectedSignal')}</button>
      {sequential&&<button className="button" disabled={!device.status.connected} type="button"
        onClick={()=>void device.play({source:handle(sequential[0]),second:handle(sequential[1]),recipe,gap:.35})}>{t('playAThenB')}</button>}
      {audioUrl&&meta&&<Together key={signal.url} device={device} body={body} url={audioUrl} audioRef={audio}/>}
    </div>
    {!compact&&<WaveChart preview={preview} events={metrics?.events} duration={duration||1} position={position} label={t('waveform')}/>}
    <dl className="audience-metrics">
      <div><dt>{t('duration')}</dt><dd>{number(metrics?.duration_s)} s</dd></div>
      <div><dt>{t('peak')}</dt><dd>{number(metrics?.peak_relative,3)}</dd></div>
      <div><dt>RMS</dt><dd>{number(metrics?.rms_relative,3)}</dd></div>
      <div><dt>{t('dominantAlt')}</dt><dd>{number(metrics?.dominant_hz,0)} Hz</dd></div>
    </dl>
    <small className="audience-digest" title={meta?.canonical_sha256}>SHA-256 {meta?.canonical_sha256.slice(0,16)??'…'}</small>
  </section>
}

function SavedComparison({before,after}:{before?:SignalRef;after?:SignalRef}){
  const {t} = useI18n()
  const {data:a}=useResource<Preview>(before && before.url+'/waveform')
  const {data:b}=useResource<Preview>(after && after.url+'/waveform')
  if(!before||!after)return null
  const duration=Math.max(a?.duration_s??a?.end_s.at(-1)??0,b?.duration_s??b?.end_s.at(-1)??0)
  return <div className="audience-compare">
    <section className="panel"><h2>{t('audienceBefore')}</h2><WaveChart preview={a} duration={duration||1} label={t('audienceBefore')}/></section>
    <section className="panel"><h2>{t('audienceAfter')}</h2><WaveChart preview={b} duration={duration||1} label={t('audienceAfter')}/></section>
  </div>
}

function SavedChapter({index,sessions,device,gain}:{index:number;sessions:SessionList[];device:DesktopDevice;gain:number}){
  const {t,known} = useI18n()
  const [,,project,target]=chapters[index]
  const sid=sessions.find(row=>row.name===project)?.session_id
  const scope=target==='correction'?'/api/demos/C':sid?'/api/sessions/'+sid:undefined
  const {data:record,error}=useResource<Session>(scope)
  const jobId=record?.jobs?.filter(row=>row.task===target).at(-1)?.job_id
  const jobScope=jobId&&scope+'/jobs/'+jobId
  const {data:job,error:jobError}=useResource<Job>(jobScope)
  const turn=record?.turns.find(row=>row.turn_id===record.featured_turn)
  const versionRef=(candidate:Candidate,titleKey:SignalRef['titleKey']):SignalRef=>({
    url:scope+'/signals/'+candidate.signal_id,title:'',titleKey,candidate,
  })
  const sources=(job?.valid_candidates??[]).map((candidate,i):SignalRef=>({
    url:jobScope+'/candidates/'+candidate.ordinal,title:'',titleKey:'candidateIndex',titleIndex:i+1,candidate,
  }))
  const selected=record?.selected_version?.canonical_sha256
  const ordered=[...sources].sort((a,b)=>Number(b.candidate?.canonical_sha256===selected)-Number(a.candidate?.canonical_sha256===selected)
    || (a.candidate?.reward?.rank??Infinity)-(b.candidate?.reward?.rank??Infinity))
  if(target==='text'||target==='audio'){
    const audioUrl=job?.request&&'attachment' in job.request?scope+'/audio/'+job.request.attachment:undefined
    if(job&&settled(job.status)&&ordered.length)return <SignalStage sources={ordered} device={device} gain={gain} audioUrl={audioUrl}/>
  }
  if(target==='agent'&&record?.versions.length){
    const last=record.selected_version??record.versions.at(-1)!
    const previous=record.versions.find(row=>row.version_id===record.lineage[record.cursor-1])
    return <>
      <div className="audience-requests">{record.turns.map(row=><p key={row.turn_id}>{row.user_message}</p>)}</div>
      <SavedComparison before={previous&&versionRef(previous,'audienceBefore')} after={versionRef(last,'audienceAfter')}/>
      <SignalStage sources={[versionRef(last,'currentVersion')]} device={device} gain={gain} compact={!!previous}/>
    </>
  }
  if(target==='correction'&&turn&&record){
    const available=turn.candidates?.filter(c=>c.signal_id&&record.available_signals?.includes(c.signal_id))??[]
    const before=available.find(c=>c.signal_id!==turn.selected_signal&&c.source!=='DSP')
    const after=available.find(c=>c.signal_id===turn.selected_signal)
    const refs=[before&&versionRef(before,'audienceBefore'),after&&versionRef(after,'audienceAfter')]
    return <><div className="audience-requests single-request"><p>{turn.user_message}</p></div><CorrectionPanel turn={turn} compact/>
      <SavedComparison before={refs[0]} after={refs[1]}/>
      <SignalStage sources={[refs[1],refs[0]].filter((row):row is SignalRef=>!!row)} device={device} gain={gain} compact={!!refs[0]&&!!refs[1]}
        sequential={refs[0]&&refs[1]?[refs[0],refs[1]]:undefined}/>
      <ToolTimeline turn={turn}/></>
  }
  const loading=(scope&&!record&&!error)||(jobId&&!job&&!jobError)
  return <p className="panel audience-empty" role="status">{loading?t('loadingProject'):known(error??jobError??t('audienceUnavailable'))}</p>
}

export function Audience({initial,sessions,close,details,device,gain,lab}:{initial:number;sessions:SessionList[];
  close:()=>void;details:(index:number)=>void;device:DesktopDevice;gain:number;lab:ReactNode}){
  const {t,known,display} = useI18n()
  const [chapter,setChapter]=useState(initial)
  const [fullscreen,setFullscreen]=useState(!!document.fullscreenElement)
  const [fullscreenError,setFullscreenError]=useState(false)
  const scroll=useRef<HTMLElement>(null)
  const heading=useRef<HTMLHeadingElement>(null)
  useEffect(()=>{
    const sync=()=>setFullscreen(!!document.fullscreenElement)
    document.addEventListener('fullscreenchange',sync)
    return()=>document.removeEventListener('fullscreenchange',sync)
  },[])
  useEffect(()=>{scroll.current?.scrollTo(0,0);heading.current?.focus({preventScroll:true})},[chapter])
  const [title,,,,summary]=chapters[chapter]
  function toggleFullscreen(){
    setFullscreenError(false)
    const result=document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()
    void result.catch(()=>setFullscreenError(true))
  }
  return <section className="audience" aria-label={t('audienceView')}>
    <header className="audience-bar">
      <div className="toolbar wrap"><strong>HapticGPT</strong><span>{t('audienceView')}</span>
        <span className="audience-device">{device.status.simulated?t('simulationMode'):known(device.status.label)}</span></div>
      <div className="toolbar wrap">
        <LanguageSelector location="audience"/>
        <button type="button" className="button" onClick={toggleFullscreen}>{fullscreen?<Minimize size={17}/>:<Maximize size={17}/>}
          {fullscreen?t('audienceExitFullscreen'):t('fullScreen')}</button>
        <button type="button" className="button" onClick={close}><ArrowLeft size={17}/>{t('audienceReturn')}</button>
        <button type="button" className="button stop-button" onClick={()=>void device.stop()}><Square size={16}/>{t('stopOutput')}</button>
      </div>
    </header>
    <main ref={scroll} className="audience-main">
      {fullscreenError&&<p className="alert" role="alert">{t('audienceFullscreenError')}</p>}
      <header className="audience-intro">
        <span className="source-tag">{chapter===4?t('experienceScenes'):t('savedDemo')}</span>
        <h1 tabIndex={-1} ref={heading}>{known(title,true)}</h1>
        <p>{display(summary)}</p>
      </header>
      {chapter===4?lab:<SavedChapter key={chapter} index={chapter} sessions={sessions} device={device} gain={gain}/>}
    </main>
    <nav className="audience-nav" aria-label={t('presentationNavigation')}>
      <button type="button" className="button" disabled={chapter===0} onClick={()=>setChapter(chapter-1)}><ChevronLeft size={17}/>{t('previous')}</button>
      <ol>{chapters.map(([name],i)=><li key={name}><button type="button" className="button" aria-label={known(name)}
        aria-current={chapter===i?'step':undefined} onClick={()=>setChapter(i)}>{i+1}</button></li>)}</ol>
      <button type="button" className="button" disabled={chapter===chapters.length-1} onClick={()=>setChapter(chapter+1)}>{t('next')}<ChevronRight size={17}/></button>
      <button type="button" className="button audience-details" onClick={()=>details(chapter)}>{t('audienceDetails')}</button>
    </nav>
  </section>
}
