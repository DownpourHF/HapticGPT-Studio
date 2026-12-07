import {Diagnostic} from './i18n/diagnostics'
import {useI18n} from './i18n'
import {useEffect,useRef,useState} from 'react'
import {Activity,ArrowDownToLine,AudioLines,Cable,Gauge,GitCompareArrows,HeartPulse,Zap} from 'lucide-react'
import {cue} from './cues'
import {Together} from './together'
import {Job,SessionList,api,downloadDeviceRender,Metrics,number,Preview,Session,SignalRef} from './api'
import {Controller,currentClip,DesktopDevice,DevicePanel,handle,Identity,Meta,Range} from './device'
import {FrequencyPlot,useResource,WaveChart,WavePanel} from './plots'
import {WavPicker} from './modes'
import './experience.css'

type Mode='both'|'left'|'right'|'left-to-right'|'right-to-left'|'alternating'|'custom'|'independent'
type Phase={id:string;title:string;description:string;icon:typeof Activity;options:[string,string,Mode?][]}
type DevicePreview={record:Identity;preview:{rms:[number,number][];duration_s:number}}
const scenes:Phase[]=[
  {id:'racing',title:'Racing Engine',icon:Gauge,description:'Ignition, acceleration and the return to idle.',
    options:[['engine-start','Engine Start'],['engine-idle','Idle'],['engine-accel','Acceleration'],['engine-high','High RPM'],['engine-decel','Deceleration'],['engine-shift','Gear shift']]},
  {id:'impact',title:'Impact',icon:Activity,description:'A light hit, a heavy strike and a landing with a rumbling tail.',
    options:[['light-impact','Light Impact'],['heavy-impact','Heavy Impact'],['double-impact','Double Impact'],['dragon','Impact + Rumble'],['soft-decay-impact','Soft decay']]},
  {id:'charge',title:'Energy Charge',icon:Zap,description:'A rising vibration culminating in a short release.',
    options:[['charge','Original Charge'],['charge-strong','Higher Intensity'],['charge-long','Extended Charge'],['charge','Left to Right','left-to-right']]},
  {id:'spatial',title:'Spatial Haptics',icon:AudioLines,description:'One waveform routed across two commanded channels.',
    options:[['spatial','Left to Right','left-to-right'],['spatial','Right to Left','right-to-left'],['spatial','Alternating','alternating'],['spatial','Both','both']]},
  {id:'heartbeat',title:'Heartbeat',icon:HeartPulse,description:'Paired pulses separated by a quiet interval.',
    options:[['heartbeat','Heartbeat']]}
]
const modes:Record<Mode,string>={both:'Both',left:'Left',right:'Right','left-to-right':'Left to Right',
  'right-to-left':'Right to Left',alternating:'Alternating',custom:'Custom Pan Curve',independent:'Independent Left / Right'}
const preset=(key:string,title:string):SignalRef=>({url:'/api/experience/'+key+'/signal',title,source:'DSP Generated'})
const savedRef=(key:string,token:string,title:string,candidate?:SignalRef['candidate']):SignalRef=>
  ({url:`/api/demos/${key}/signals/${token}`,title,source:`Saved Demo · ${candidate?.source??'recorded waveform'}`,candidate})

function DeviceEnvelopes({data,position}:{data?:DevicePreview;position:number}){
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const rows=data?.preview.rms??[]
  const points=(side:number)=>rows.map((row,i)=>`${i*800/Math.max(rows.length-1,1)},${102-Math.min(row[side]/.5,1)*92}`).join(' ')
  return <figure className="device-envelope">
    <figcaption><span><i className="side-l"/>{t('ch3Left')}</span><span><i className="side-r"/>{t('ch4Right')}</span><span>{t('ch1Ch2Silent')}</span></figcaption>
    <svg viewBox="0 0 800 110" preserveAspectRatio="none" role="img" aria-label={t('renderedLeftAndRightRmsEnvelopes')}>
      <path d="M0 102H800 M0 52H800 M0 8H800" className="gridline"/>
      <polyline points={points(0)} stroke="#62e8c5" fill="none" strokeWidth="2.5"/>
      <polyline points={points(1)} stroke="#71b7ff" fill="none" strokeWidth="2"/>
      {data&&position>0&&<line x1={position*800/data.preview.duration_s} x2={position*800/data.preview.duration_s} y1="0" y2="110" stroke="#f4ffff"/>}
    </svg>
  </figure>
}

function SceneVisual({scene,metrics,playing,position,values}:{scene:Phase;metrics?:Metrics;playing:boolean;position:number;values:[number,number]}){
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const phase=metrics?.phases.find(item=>item.start_s<=position&&position<item.end_s)
  const level=playing?metrics?.envelope_rms[Math.floor(position/(metrics?.envelope_step_s||1))]??0:0
  const hz=phase?.dominant_hz??metrics?.dominant_hz
  const gauge=Math.min((hz??0)/260,1)
  const lastHit=metrics?.events.filter(event=>event.start_s<=position).at(-1)
  const hitAge=lastHit&&playing?position-lastHit.start_s:undefined
  const release=metrics?.events.at(-1)
  const charging=scene.id==='charge'
  const chargeBins=(metrics?.envelope_rms??[]).filter((_,i)=>i*(metrics?.envelope_step_s??0)<(release?.start_s??Infinity))
  const chargeMax=Math.max(...chargeBins,0)
  const chargeLevel=chargeMax?Math.min(level/chargeMax,1):0
  return <div className={`scene-visual scene-${scene.id}`}>
    {scene.id==='racing'?<svg viewBox="0 0 500 200" role="img" aria-label={t('engineSignalFrequencyGauge')}>
      <path d="M84 174a166 166 0 0 1 332 0" stroke="#28434c" strokeWidth="14" fill="none" pathLength="100"/>
      <path d="M84 174a166 166 0 0 1 332 0" stroke="#65ecc9" strokeWidth="8" fill="none" pathLength="100" strokeDasharray={`${Math.min((hz??0)/260*100,100)} 100`}/>
      {Array.from({length:13},(_,i)=><line key={i} x1="250" x2="250" y1="18" y2={i%3===0?36:28} stroke="#9cb6be" transform={`rotate(${i*15-90} 250 174)`}/>)}
      <path d="M250 174V57" className="gauge-needle" transform={`rotate(${gauge*180-90} 250 174)`}/>
      <text x="250" y="130" textAnchor="middle" className="stage-readout">{number(hz,0)} Hz</text>
      <text x="250" y="160" textAnchor="middle" className="stage-caption">{playing?t('signalFrequency'):t('recipeFrequency')}</text>
    </svg>:scene.id==='spatial'?<Controller values={values}/>:<svg viewBox="0 0 500 200" role="img" aria-label={t('signalAnimation',{scene:known(scene.title)})}>
      {charging?<g>
        <rect x="94" y="75" width="312" height="42" rx="9" className="charge-track"/>
        <rect x="94" y="75" width={312*chargeLevel} height="42" rx="9" fill="currentColor"/>
        {[1,2,3].map(i=><path key={i} d={`M${94+i*78} 76v40`} className="gridline"/>)}
        <text x="250" y="151" textAnchor="middle" className="stage-caption">
          {playing&&release&&position>=release.start_s?t('sceneRelease'):t('signalEnvelope')}
        </text>
      </g>:<g>
        {[1,2,3].map(r=><circle key={r} cx="250" cy="88" r={17*r+(hitAge===undefined?0:Math.min(hitAge,.65)*68)}
          stroke="currentColor" fill="none" opacity={hitAge===undefined?.16:Math.max(.12,1-hitAge*2)/r}/>)}
        <circle cx="250" cy="88" r={10+level*48} fill="currentColor"/>
        <text x="250" y="158" textAnchor="middle" className="stage-caption">{t('detectedEvents')} {metrics?.events.length??'—'}</text>
      </g>}
      {!!metrics?.duration_s&&<g>
        <path d="M94 179H406" className="gridline"/>
        {metrics.events.map(event=><circle key={event.peak_s} cx={94+312*event.peak_s/metrics.duration_s}
          cy="179" r="4" fill="currentColor" opacity={!playing||event.start_s<=position?1:.35}/>)}
        {playing&&<circle cx={94+312*position/metrics.duration_s} cy="179" r="3" fill="white"/>}
      </g>}
    </svg>}
  </div>
}

function CompareCard({source,side,play,enabled,active,wave,duration,position}:{source:SignalRef;side:string;play:()=>void;enabled:boolean;active:boolean;
  wave?:Preview;duration:number;position:number}){
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const {data:metrics}=useResource<Metrics>(source.url+'/analysis')
  const {data:meta}=useResource<Meta>(source.url+'/metadata')
  return <article className={`panel compare-card ${active?'compare-playing':''}`}>
    <header><span>{side}</span><div><h3>{signalTitle(source)}</h3><small>{sourceLabel(source.source ?? '')}</small></div></header>
    <div className="spark compare-wave"><WaveChart preview={wave} duration={duration} position={active?position:undefined} label={t('waveform')+' '+side}/></div>
    <div className="compare-numbers"><span>{t('duration')} <b>{number(metrics?.duration_s)} s</b></span>
      <span>{t('peak')} <b>{number(metrics?.peak_relative,3)}</b></span><span>RMS <b>{number(metrics?.rms_relative,3)}</b></span>
      <span>{t('detectedEvents')} <b>{metrics?.events.length??'—'}</b></span><span>{t('dominantAlt')} <b>{number(metrics?.dominant_hz,0)} Hz</b></span></div>
    <p>{display('hardConstraintsAlt')} {source.candidate?.constraints?.hard_constraints??'—'} {display('rewardAltAlt')} {number(source.candidate?.reward?.score,3)}</p>
    <code title={meta?.canonical_sha256}>{meta?.canonical_sha256.slice(0,16)??t('loadingSignal')}</code>
    <button type="button" className="button primary" disabled={!enabled||!meta} onClick={play}>{active?t('playing'):t('play')} {side}</button>
  </article>
}

function Compare({device,gain,pair,report}:{report:(s:string)=>void;device:DesktopDevice;gain:number;pair:[SignalRef?,SignalRef?]}){
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const [pairMode,setPairMode]=useState(pair[0]&&pair[1]?'pinned':'intensity')
  const [gap,setGap]=useState(.35)
  const {data:saved}=useResource<Session>(pairMode==='correction'?'/api/demos/C':undefined)
  let a:SignalRef|undefined,b:SignalRef|undefined
  const [recentA,setA]=useState<SignalRef>()
  const [recentB,setB]=useState<SignalRef>()
  if(pairMode==='recent')[a,b]=[recentA,recentB]
  if(pairMode==='intensity')[a,b]=[preset('steady','Fixed intensity'),preset('charge','Dynamic intensity')]
  if(pairMode==='impact')[a,b]=[preset('heavy-impact','Single impact'),preset('double-impact','Double impact')]
  if(pairMode==='pinned')[a,b]=pair
  if(pairMode==='correction'&&saved){
    const turn=saved.turns.find(item=>item.turn_id===saved.featured_turn)
    const available=turn?.candidates?.filter(item=>item.signal_id&&saved.available_signals?.includes(item.signal_id))??[]
    const before=available.find(item=>item.signal_id!==turn?.selected_signal&&item.source!=='DSP')
    const after=available.find(item=>item.signal_id===turn?.selected_signal)
    if(before?.signal_id&&after?.signal_id){
      a=savedRef('C',before.signal_id,'Original HapticGen candidate',before)
      b=savedRef('C',after.signal_id,'Two Short Taps correction',after)
    }
  }
  const {data:aMeta}=useResource<Meta>(a?.url&&a.url+'/metadata')
  const {data:bMeta}=useResource<Meta>(b?.url&&b.url+'/metadata')
  const {data:aWave}=useResource<Preview>(a?.url&&a.url+'/waveform?bins=128')
  const {data:bWave}=useResource<Preview>(b?.url&&b.url+'/waveform?bins=128')
  const duration=Math.max(aWave?.end_s.at(-1)??0,bWave?.end_s.at(-1)??0)||1
  const recipe={left_gain:1,right_gain:1,remove_dc:device.dc,master_gain:gain,sample_format:device.status.sample_format}
  const active=currentClip(device.playback)?.source_canonical_sha256
  return <section aria-label={t('aBComparison')} className="lab-compare">
    <header className="lab-panel-head"><GitCompareArrows size={22}/><div><h2>{display('aBComparison')}</h2><span>{t('commonGain')} {number(gain)} {t('bothChannels')}</span></div></header>
    <div className="compare-controls"><label className="field">{t('comparisonPair')}<select value={pairMode} onChange={e=>setPairMode(e.target.value)}>
      <option value="intensity">{t('fixedVsDynamicIntensity')}</option><option value="impact">{t('singleVsDoubleImpact')}</option>
      <option value="correction">{t('aiOriginalVsAgentCorrection')}</option><option value="recent">{t('recentProjectVersions')}</option><option value="pinned">{t('pinnedOriginalsAndEdits')}</option></select></label>
      {pairMode==='recent'&&<div>{t('a')} {a?.title}<RecentVersions choose={setA} report={report}/>{t('b')} {b?.title}<RecentVersions choose={setB} report={report}/></div>}
      <Range label={t('aBInterval')} min={0} max={3} step={.05} value={gap} change={setGap}/>
      <button type="button" className="button primary" disabled={!a||!b||!aMeta||!bMeta||!device.status.connected}
        onClick={()=>a&&b&&void device.play({source:handle(a,aMeta),second:handle(b,bMeta),recipe,gap})}>{t('playAThenB')}</button>
      <button type="button" className="button stop-button" onClick={()=>void device.stop()}>{t('stop')}</button>
    </div>
    {a&&b?<div className="compare-grid">
      <CompareCard source={a} side="A" wave={aWave} duration={duration} position={device.playback.clip_position_s}
        enabled={device.status.connected&&!!aMeta} active={!!active&&device.playback.clip_index===0&&active===aMeta?.canonical_sha256}
        play={()=>void device.play({source:handle(a,aMeta),recipe})}/>
      <CompareCard source={b} side="B" wave={bWave} duration={duration} position={device.playback.clip_position_s}
        enabled={device.status.connected&&!!bMeta} active={!!active&&(device.playback.clips?.length===1||device.playback.clip_index===1)&&active===bMeta?.canonical_sha256}
        play={()=>void device.play({source:handle(b,bMeta),recipe})}/>
    </div>:<p className="empty-text">{pairMode==='pinned'?t('pinAAndBFromTheStudio'):t('theRecordedModelCandidatesRequireTheLocal')}</p>}
  </section>
}

function RecentVersions({choose,report}:{choose:(v:SignalRef)=>void;report:(s:string)=>void}){
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const [items,set]=useState<SignalRef[]>([])
  async function load(){
    const rows=await api<SessionList[]>('/api/sessions')
    const results:SignalRef[]=[]
    for(const row of rows.filter(x=>x.versions>0).slice(0,8)){
      const path='/api/sessions/'+row.session_id
      const session=await api<Session>(path)
      const audio=new Map<string,string>()
      for(const job of (session.jobs??[]).filter(j=>j.task==='audio').slice(-4)){
        const data=await api<Job>(path+'/jobs/'+job.job_id)
        if(data.request&&'attachment' in data.request)for(const c of data.valid_candidates??[])
          if(c.canonical_sha256){
            const url=path+'/audio/'+data.request.attachment
            const old=audio.get(c.canonical_sha256)
            audio.set(c.canonical_sha256,old===undefined||old===url?url:'')
          }
      }
      session.versions.forEach((v,i)=>results.push({url:path+'/signals/'+v.signal_id,title:row.name+' v'+(i+1),
        candidate:v,source:'Saved Result · '+v.source,audioUrl:audio.get(v.canonical_sha256??'')}))
    }
    set(results)
  }
  return <details onToggle={e=>{if(e.currentTarget.open)void load().catch(e=>report(String(e)))}}>
    <summary data-testid="recent-versions">{t('recentProjectVersionsAlt')}</summary>
    <div className="toolbar wrap">{items.map((v,i)=><button key={i} className="button" onClick={()=>choose(v)}>{v.title}</button>)}</div>
  </details>
}

function Throttle({device,body}:{device:DesktopDevice;body:unknown}){
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const [enabled,enable]=useState(false)
  const [reading,read]=useState('Press a controller button to expose Gamepad')
  useEffect(()=>{
    if(!enabled)return
    let armed=false, fired=false
    function reset(){
      armed=false
      if(fired){fired=false;void device.stop()}
    }
    window.addEventListener('blur',reset)
    const timer=setInterval(()=>{
      const pads=Array.from(navigator.getGamepads()).filter(g=>g?.connected&&g.mapping==='standard'&&/054c.*0ce6/i.test(g.id))
      const pad=pads.length===1?pads[0]:null
      if(!pad||!document.hasFocus()){reset();read('Waiting for one Sony gamepad and focus');return}
      const r=pad.buttons[7]?.value??0
      read('R2 '+Math.round(r*100)+'% · buttons '+pad.buttons.map((b,i)=>b.pressed?i:'').filter(x=>x!=='').join(' ')+' · sticks '+pad.axes.map(x=>x.toFixed(1)).join(' '))
      if(r<.1){reset();armed=true}
      if(r>.35&&armed){armed=false;fired=true;void device.play(body)}
    },50)
    return ()=>{clearInterval(timer);window.removeEventListener('blur',reset);reset()}
  },[enabled])
  return <label><input type="checkbox" checked={enabled} onChange={e=>enable(e.target.checked)}/> {t('r2TriggerOnePreparedClipReleaseTo')} {enabled&&known(reading)}</label>
}

export function ExperienceLab({device,gain,setGain,pinned,initialBinding,pair,view,setView,importWave,report,audience=false,inactive=false}:{
  device:DesktopDevice;gain:number;setGain:(value:number)=>void;pinned?:SignalRef;pair:[SignalRef?,SignalRef?];
  view:'scenes'|'compare';setView:(value:'scenes'|'compare')=>void;importWave:(file:File)=>Promise<SignalRef>;report:(message:string)=>void;
  audience?:boolean;inactive?:boolean;initialBinding?:SignalRef
}){
  const {t, display,known,signalTitle,sourceLabel} = useI18n()
  const [scene,setScene]=useState(scenes[0])
  const [option,setOption]=useState(0)
  const [binding,setBinding]=useState<SignalRef|undefined>(initialBinding)
  const stageAudio=useRef<HTMLAudioElement>(null)
  const [right,setRight]=useState<SignalRef>()
  const [mode,setMode]=useState<Mode>('both')
  const [pan,setPan]=useState(0)
  const [transition,setTransition]=useState(3)
  const [interval,setInterval]=useState(.3)
  const [leftGain,setLeftGain]=useState(1)
  const [rightGain,setRightGain]=useState(1)
  const [rightOffset,setRightOffset]=useState(0)
  const [curve,setCurve]=useState('[[0,-1],[0.5,0],[1,1]]')
  const [loops,setLoops]=useState(1)
  const [preview,setPreview]=useState<{key:string;data:DevicePreview}>()
  const [previewError,setPreviewError]=useState('')
  const [savedChoice,setSavedChoice]=useState('')
  const savedSession=/^[ABCDF]$/.test(savedChoice)
  const {data:saved,error:savedError}=useResource<Session>(savedSession?'/api/demos/'+savedChoice:undefined)
  const selected=scene.options[option]
  const source=binding??preset(selected[0],selected[1])
  const sound=binding?binding.audioUrl:cue(selected[0])
  const {data:metrics}=useResource<Metrics>(source.url+'/analysis')
  const {data:meta}=useResource<Meta>(source.url+'/metadata')
  const {data:rightMeta}=useResource<Meta>(right?.url?right.url+'/metadata':undefined)
  const {status,playback}=device
  const active=currentClip(playback)
  const scenePlaying=!!(meta&&active?.source_canonical_sha256===meta.canonical_sha256)
  const position=scenePlaying?playback.clip_position_s:0
  function renderBody(){
    return {source:handle(source,meta),recipe:{mode,remove_dc:device.dc,master_gain:gain,left_gain:leftGain,right_gain:rightGain,pan,
      transition_s:transition,interval_s:interval,sample_format:status.sample_format,
      ...(mode==='custom'?{pan_curve:JSON.parse(curve)}:{}),...(mode==='independent'?{right_start_s:rightOffset}:{})},
      ...(mode==='independent'&&right?{right:handle(right,rightMeta)}:{})}
  }
  let request=''
  try{if(!inactive&&view==='scenes'&&meta&&(mode!=='independent'||rightMeta))request=JSON.stringify(renderBody())}
  catch{/* An incomplete custom curve stays editable. */}
  useEffect(()=>{
    if(!request)return
    const controller=new AbortController()
    const timer=window.setTimeout(()=>{
      api<DevicePreview>('/api/device/prepare','POST',JSON.parse(request),controller.signal)
        .then(data=>{if(!controller.signal.aborted){setPreview({key:request,data});setPreviewError('')}})
        .catch(error=>{if(!controller.signal.aborted)setPreviewError(error.message)})
    },180)
    return()=>{controller.abort();window.clearTimeout(timer)}
  },[request])
  useEffect(()=>{
    if(savedChoice&&saved?.active_signal&&saved.available_signals?.includes(saved.active_signal)){
      setBinding(savedRef(savedChoice,saved.active_signal,saved.name??'Saved Demo'))
    }
  },[savedChoice,saved])

  function select(item:Phase,index:number){
    if(scenePlaying)void device.stop()
    setScene(item);setOption(index);setBinding(undefined);setMode(item.options[index][2]??'both');setSavedChoice('')
  }
  function selectSaved(value:string){
    const offline:Record<string,[Phase,number]>={'spatial-ltr':[scenes[3],0],'spatial-alt':[scenes[3],2],'heartbeat':[scenes[4],0]}
    const local=offline[value]
    if(local)select(...local)
    else setBinding(undefined)
    setSavedChoice(value)
  }
  async function importAndBind(file:File){
    try{setBinding(await importWave(file));setSavedChoice('')}
    catch(error){report((error as Error).message)}
  }
  function play(){
    if(!previewData)return
    try{void device.play({...renderBody(),loops})}
    catch(error){report((error as Error).message)}
  }
  function exportRender(){
    try{void downloadDeviceRender(renderBody()).catch(error=>report(error.message))}
    catch(error){report((error as Error).message)}
  }
  const rightChoices=[preset('heavy-impact','Heavy Impact'),preset('engine-idle','Engine Idle'),preset('charge','Energy Charge'),...(pinned?[pinned]:[])]
  const previewData=preview?.key===request?preview.data:undefined
  // An in-flight render can have a different recipe from the selected controls.
  const clockMatches=scenePlaying&&previewData?.record.device_buffer_sha256===active?.device_buffer_sha256
  if(inactive)return null
  return <div className={`experience-lab ${audience?'audience-lab':''}`}>
    <div className="lab-tabs" role="group" aria-label={t('experienceViews')}>
      <button className={view==='scenes'?'selected':''} type="button" onClick={()=>setView('scenes')}><Activity size={16}/> {t('experienceScenes')}</button>
      <button className={view==='compare'?'selected':''} type="button" onClick={()=>setView('compare')}><GitCompareArrows size={16}/> {t('aBComparison')}</button>
      {!audience&&<button className="lab-device-jump" type="button" onClick={()=>document.getElementById('desktop-device-control')?.scrollIntoView({block:'nearest'})}><Cable size={16}/> {t('deviceControl')}</button>}
    </div>
    {view==='compare'?<Compare report={report} device={device} gain={gain} pair={pair}/>:<>
      <div className="scene-tabs" role="group" aria-label={t('experienceScenes')}>{scenes.map(item=><button key={item.id} type="button"
        className={!binding&&scene.id===item.id?'selected':''} onClick={()=>select(item,0)}><item.icon size={17}/>{item.id==='spatial'?t('spatialHaptics'):known(item.title)}</button>)}
        {!audience&&<button className={binding?'selected':''} disabled={!binding&&!pinned} type="button"
          onClick={()=>{if(pinned){setBinding(pinned);setMode('both');setSavedChoice('')}}}><AudioLines size={17}/>{t('customExperience')}</button>}
      </div>
      <div className="lab-columns">
        <section className="panel scene-stage" aria-label={binding?t('customExperience'):known(scene.title)}>
          <header><div><h2>{binding?t('customExperience'):known(scene.title)}</h2>
            <p>{binding?signalTitle(source):known(scene.description)}</p></div><span className="source-tag">{sourceLabel(source.source ?? '')}</span></header>
          {binding?<Controller values={clockMatches?playback.commanded_rms:[0,0]}/>:
            <SceneVisual scene={scene} metrics={metrics} position={clockMatches?position:0}
              values={clockMatches?playback.commanded_rms:[0,0]} playing={!!clockMatches}/>}
          {!binding&&scene.id==='racing'&&<p>{t('rpmSimulation',{rpm:number((metrics?.phases.find(p=>p.start_s<=position&&position<p.end_s)?.dominant_hz??metrics?.dominant_hz??0)*30,0)})}</p>}
          {!binding&&<div className="toolbar wrap scene-options">{scene.options.map((item,i)=><button key={known(item[1])} type="button"
            className={`button small-btn ${i===option?'selected':''}`} onClick={()=>select(scene,i)}>{known(item[1])}</button>)}</div>}
          {!audience&&<RecentVersions choose={v=>{setBinding(v);setSavedChoice('');setMode('both')}} report={report}/>}
          {!audience&&sound&&previewData&&<div className="toolbar wrap">
            <audio ref={stageAudio} controls preload="auto" aria-label={binding?t('sourceAudio'):t('timingCue')} src={sound}/>
            <Together key={request} device={device} url={sound} audioRef={stageAudio} body={{...renderBody(),loops:1}}/>
          </div>}
          {!binding&&scene===scenes[0]&&status.connected&&!status.simulated&&previewData&&gain>0&&gain<=.2&&<Throttle key={request} device={device} body={{...renderBody(),loops:1}}/>}
          <div className="toolbar wrap scene-commands"><button className="button primary" type="button" disabled={!status.connected||!previewData} onClick={play}>{t('play')} {signalTitle(source)}</button>
            <button className="button stop-button" type="button" onClick={()=>void device.stop()}>{t('stop')}</button>
            <button className="button small-btn" type="button" disabled={!previewData} onClick={exportRender}><ArrowDownToLine size={15}/> {t('deviceWavRecipe')}</button></div>
          {active&&!clockMatches&&<p className="playing-other">{display('continuingPreviousRenderSha256')} {active.source_canonical_sha256.slice(0,16)}</p>}
          <div className="active-channel-line"><span>{status.simulated?t('simulationMode'):''}</span>
            <span><i className="side-l"/>{t('left')} {number(clockMatches?playback.commanded_rms[0]:0,3)}</span>
            <span><i className="side-r"/>{t('right')} {number(clockMatches?playback.commanded_rms[1]:0,3)}</span>
            <span>{number(clockMatches?position:0)} s</span></div>
          <DeviceEnvelopes data={previewData} position={clockMatches?position:0}/>
          {!!request&&previewError&&!previewData&&<div className="alert"><Diagnostic message={previewError}/></div>}
        </section>
        {!audience&&<section className="panel spatial-settings">
          <header className="lab-panel-head"><AudioLines size={18}/><div><h2>{display('signalSpace')}</h2><span>{signalTitle(source)}</span></div></header>
          <span className="active-digest" title={meta?.canonical_sha256}>SHA-256 {meta?.canonical_sha256.slice(0,16)??'…'}</span>
          <div className="toolbar wrap"><button type="button" className="button small-btn" disabled={!pinned} onClick={()=>{setBinding(pinned);setSavedChoice('')}}>{t('useSelectedStudioSignal')}</button>
            <WavPicker label={t('importHapticWav')} onFile={file=>void importAndBind(file)}/></div>
          <label className="field">{t('savedPerformance')}<select value={savedChoice} onChange={e=>selectSaved(e.target.value)}>
            <option value="">{t('experiencePresetOrImportedSignal')}</option><option value="A">{t('dragonLanding')}</option>
            <option value="B">{t('racingEngine')}</option><option value="C">{t('twoShortTapsCorrection')}</option>
            <option value="D">{t('sound2hapAudioExample')}</option><option value="F">{t('energyCharge')}</option>
            <option value="spatial-ltr">{t('spatialLeftToRight')}</option><option value="spatial-alt">{t('spatialAlternating')}</option>
            <option value="heartbeat">{t('heartbeat')}</option></select></label>
          {(savedError||(savedChoice&&saved&&(!saved.active_signal||!saved.available_signals?.includes(saved.active_signal))))&&
            <small>{t('recordedWaveformUnavailableInThisWorkspace')}</small>}
          <label className="field">{t('spatialMode')}<select value={mode} onChange={e=>setMode(e.target.value as Mode)}>
            {Object.entries(modes).map(([value,name])=><option value={value} key={value}>{known(name)}</option>)}</select></label>
          {mode==='both'&&<Range label={t('pan')} min={-1} max={1} step={.05} value={pan} change={setPan}/>}
          {mode.includes('-to-')&&<Range label={t('transitionDuration')} min={.1} max={10} step={.05} value={transition} change={setTransition}/>}
          {mode==='alternating'&&<Range label={t('alternatingInterval')} min={.05} max={2} step={.05} value={interval} change={setInterval}/>}
          {mode==='custom'&&<label className="field">{t('curvePointsRelativeTimePan')}<input value={curve} onChange={e=>setCurve(e.target.value)}/></label>}
          {mode==='independent'&&<><label className="field">{t('rightTrack')}<select value={right?.url??''} onChange={e=>setRight(rightChoices.find(item=>item.url===e.target.value))}>
            <option value="">{t('chooseRightTrack')}</option>{rightChoices.map(item=><option key={item.url} value={item.url}>{signalTitle(item)}</option>)}</select></label>
            <Range label={t('rightStartTime')} min={0} max={5} step={.05} value={rightOffset} change={setRightOffset}/></>}
          <Range label={t('leftGain')} min={0} max={1} step={.05} value={leftGain} change={setLeftGain}/>
          <Range label={t('rightGain')} min={0} max={1} step={.05} value={rightGain} change={setRightGain}/>
          <label className="field">{t('repeatCount')}<select value={loops} onChange={e=>setLoops(+e.target.value)}>
            {[1,2,3].map(value=><option key={value}>{value}</option>)}</select></label>
        </section>}
      </div>
      {!audience&&<WavePanel key={source.url} url={source.url} name={signalTitle(source)} metrics={metrics} position={clockMatches?position:undefined}/>}
      {!audience&&binding&&<details className="disclosure"><summary>{t('customSpectrum')}</summary>
        <FrequencyPlot url={source.url} metrics={metrics}/></details>}
    </>}
    {audience?<details className="disclosure audience-device-settings"><summary>{t('deviceControl')}</summary>
      <DevicePanel device={device} gain={gain} setGain={setGain}/></details>:
      <DevicePanel device={device} gain={gain} setGain={setGain}/>}
  </div>
}
