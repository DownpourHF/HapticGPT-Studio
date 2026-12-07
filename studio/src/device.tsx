import {Diagnostic} from './i18n/diagnostics'
import {useI18n} from './i18n'
import {useEffect, useRef, useState} from 'react'
import {Cable} from 'lucide-react'
import {api, number, SignalRef} from './api'

export type Identity = {master_gain?:number;source_canonical_sha256:string;source_signal_id:string;device_buffer_sha256:string}
export type Format = 'int16'|'float32'
export type Output = {device_id?:string;stream_mode?:string;label:string;connected:boolean;simulated:boolean;sample_format:Format;status:string;error?:string}
export type Playback = {playback_id?:string;status:string;position_s:number;duration_s:number;commanded_rms:[number,number];
  clip_index?:number|null;clip_position_s:number;clips?:Identity[];error?:string}
export type Meta = {canonical_sha256:string}
type DeviceRow = {device_id:string;device_name:string;simulated:boolean;formats?:Record<string,string>;warnings?:string[]}
type Diagnostics = {host_apis:string[];endpoints:{name:string;channels:number;default_rate:number;sony_usb:boolean}[];
  sounddevice?:string;portaudio?:string;error?:string;hid_initialization:string}
export const handle = (source:SignalRef,meta?:Meta)=>({ref:source.url,canonical_sha256:meta?.canonical_sha256??source.candidate?.canonical_sha256})
export const currentClip = (playback:Playback)=>playback.status==='playing'&&playback.clip_index!=null?playback.clips?.[playback.clip_index]:undefined
const idlePlayback:Playback={status:'idle',position_s:0,duration_s:0,commanded_rms:[0,0],clip_position_s:0}

export function useDesktopDevice(enabled:boolean,report:(message:string)=>void) {
  const [status,setStatus]=useState<Output>({label:'Not Connected',connected:false,simulated:false,sample_format:'int16',status:'unavailable'})
  const [playback,setPlayback]=useState<Playback>(idlePlayback)
  const sequence=useRef(0)
  useEffect(()=>{
    if(!enabled)return
    const controller=new AbortController()
    let timer:number
    let lastOutput=-Infinity
    async function poll(){
      const revision=sequence.current
      try{
        const next=await api<Playback>('/api/device/playback','GET',undefined,controller.signal)
        const shouldRead=performance.now()-lastOutput>1600
        const output=shouldRead?await api<Output>('/api/device','GET',undefined,controller.signal):undefined
        if(!controller.signal.aborted&&revision===sequence.current){
          setPlayback(next)
          if(output){setStatus(output);lastOutput=performance.now()}
        }
        if(!controller.signal.aborted)timer=window.setTimeout(poll,next.status==='playing'?100:550)
      }catch(error){
        if(!controller.signal.aborted){
          if(revision===sequence.current){
            lastOutput=-Infinity
            window.dispatchEvent(new Event('studio-stop'))
            setPlayback(idlePlayback)
            setStatus(previous=>({...previous,connected:false,simulated:false,status:'unavailable',label:'Not Connected'}))
          }
          report((error as Error).message)
          timer=window.setTimeout(poll,1200)
        }
      }
    }
    void poll()
    return()=>{controller.abort();window.clearTimeout(timer)}
  },[enabled,report])
  async function command<T>(path:string,method='POST',body:unknown=undefined,apply?:(value:T)=>void){
    const revision=++sequence.current
    try{
      const value=await api<T>(path,method,body)
      if(revision===sequence.current){apply?.(value);return value}
    }catch(error){if(revision===sequence.current)report((error as Error).message)}
  }
  useEffect(()=>{
    const id=playback.playback_id
    if(!id||status.simulated||!['completed','stopped','failed'].includes(playback.status))return
    const record=localStorage.getItem('sync-'+id)
    if(record&&!localStorage.getItem('saved-sync-'+id))
      api('/api/device/note','POST',{id,note:'SOFTWARE_SYNC '+record}).then(()=>localStorage.setItem('saved-sync-'+id,'1')).catch(()=>{})
  },[playback.playback_id,playback.status])
  const [dc,setDC]=useState(false)
  return {status,playback,command,dc,setDC,
    probe:(query:string)=>command('/api/device/probe?'+query,'POST',undefined,setPlayback),
    connect:(device_id:string,exclusive:boolean,sample_format:Format)=>command('/api/device/connect','POST',{device_id,exclusive,sample_format},setStatus),
    disconnect:()=>command('/api/device/disconnect','POST',undefined,setStatus),
    play:(body:unknown)=>command<Playback>('/api/device/play','POST',body,setPlayback),
    stop:()=>{window.dispatchEvent(new Event('studio-stop'));return command('/api/device/stop','POST',undefined,setPlayback)}}
}
export type DesktopDevice=ReturnType<typeof useDesktopDevice>

export function Range({label,value,min,max,step,change}:{label:string;value:number;min:number;max:number;step:number;change:(v:number)=>void}){
  return <label className="field range-field"><span>{label} <b>{number(value,2)}</b></span>
    <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={e=>change(+e.target.value)}/></label>
}

export function Controller({values}:{values:[number,number]}){
  const {t, display,known} = useI18n()
  return <figure className="controller">
    <svg viewBox="0 0 360 200" role="img" aria-label={t('commandedLeftAndRightActuatorPositionsOn')}>
      <path d="M78 37Q103 18 131 32H229Q255 18 282 37Q302 50 325 137Q337 181 309 184Q289 188 254 143Q244 132 226 130H134Q116 132 106 143Q71 188 51 184Q23 181 35 137Q58 50 78 37Z"
        stroke="#65808b" strokeWidth="2" fill="#20353f"/>
      <path d="M125 49H235L226 96Q222 109 210 109H150Q138 109 134 96Z" fill="#0d171e" stroke="#2d4f59" strokeWidth="2"/>
      <path d="M88 67v32m-16-16h32" stroke="#6a858e" strokeWidth="10" strokeLinecap="round"/>
      {[[180,121,3],[131,117,15],[229,117,15],[270,68,5],[285,84,5],[270,100,5],[255,84,5]].map(([x,y,r])=>
        <circle key={x+','+y} cx={x} cy={y} r={r} fill="#0d171e" stroke="#58747d" strokeWidth="2"/>)}
      {values.map((value,i)=><g key={i} transform={`translate(${i?282:78} 138)`}>
        <circle r={20+Math.min(value*54,17)} fill={i?'#71b7ff':'#62e8c5'} opacity={value?Math.min(.25+value*1.5,.8):.11}/>
        <circle r="15" fill="#132831" stroke={i?'#71b7ff':'#62e8c5'} strokeWidth="2"/>
        <text y="5" textAnchor="middle" fill="white" fontSize="13">{i?t('r'):t('l')}</text>
      </g>)}
    </svg>
    <figcaption>{t('commandedOutputRmsRelativeToDigitalFull')}</figcaption>
    <div className="actuator-readouts">{values.map((value,i)=><span key={i}><i className={i?'side-r':'side-l'}/>{i?t('right'):t('left')} <strong>{number(value,3)}</strong></span>)}</div>
  </figure>
}

function Calibration({device:d,gain}:{device:DesktopDevice;gain:number}){
  const {t, display,known} = useI18n()
  const id=d.playback.playback_id
  const [saved,setSaved]=useState('')
  return <details><summary>{t('hardwareTest')}</summary>
    <p>{display('sonyUsb054c0ce6Direct030')} {gain.toFixed(2)}{t('nextGain')}</p>
    <div className="toolbar wrap" onClick={e=>e.stopPropagation()}>
      <select aria-label={t('pattern')} name="pattern">{(['tone','single','double','rise','fall','sweep','split','mixed'] as const).map(x=><option key={x} value={x}>{t(x)}</option>)}</select>
      <select aria-label={t('route')} name="side">{['both','left','right','alternating','left-to-right','right-to-left'].map(x=><option key={x} value={x}>{known(x.replaceAll('-',' '))}</option>)}</select>
      <select aria-label={t('frequency')} name="hz">{[120,50,100,150,200,250,300,400].map(x=><option key={x} value={x}>{x} Hz</option>)}</select>
      <select aria-label={t('length')} name="seconds">{[1.2,2,4].map(x=><option key={x} value={x}>{x} s</option>)}</select>
      <button className="button" disabled={!d.status.connected||gain<=0||gain>.2||d.playback.status==='playing'} onClick={e=>{
        const q=new URLSearchParams({gain:String(gain)})
        e.currentTarget.parentElement!.querySelectorAll('select').forEach(s=>q.set(s.name,s.value))
        void d.probe(q.toString())
      }}>{t('playOnce020')}</button>
      <button className="button stop-button" onClick={()=>void d.stop()}>{t('emergencyStop')}</button>
    </div>
    {id&&<p>#{id.slice(0,8)} · {known(d.playback.status)} · {d.playback.clips?.[0]?.source_signal_id}</p>}
    {id&&!d.status.simulated&&d.playback.status!=='playing'&&<div key={id}>
      <input placeholder={t('ownerFeedback')} style={{width:'100%'}}/>
      <button className="button" onClick={e=>{
        const note=(e.currentTarget.previousElementSibling as HTMLInputElement).value.trim()
        if(note)void d.command('/api/device/note','POST',{id,note},()=>setSaved(id))
      }}>{saved===id?t('feedbackAppended'):t('saveFeedback')}</button></div>}
    <label><input type="checkbox" checked={d.dc} onChange={e=>d.setDC(e.target.checked)}/> {t('studioLabDirect')}</label>
  </details>
}

export function DevicePanel({device,gain,setGain}:{device:DesktopDevice;gain:number;setGain:(value:number)=>void}){
  const {t, display,known} = useI18n()
  const [rows,setRows]=useState<DeviceRow[]>([{device_id:'simulation',device_name:'Simulated DualSense',simulated:true}])
  const [selected,setSelected]=useState('simulation')
  const [format,setFormat]=useState('shared/int16')
  const [diagnostics,setDiagnostics]=useState<Diagnostics>()
  const [show,setShow]=useState(false)
  useEffect(()=>{
    const id=status.device_id
    if(!status.connected||!id||status.simulated)return
    let current=true
    api<DeviceRow[]>('/api/devices').then(list=>{
      if(current&&list.some(x=>x.device_id===id)){
        setRows(list);setSelected(id);setFormat(status.stream_mode+'/'+status.sample_format)
      }
    }).catch(()=>{})
    return ()=>{current=false}
  },[device.status.connected,device.status.device_id])
  const row=rows.find(item=>item.device_id===selected)
  const {status,playback}=device
  const active=currentClip(playback)
  function refresh(){
    void device.command<DeviceRow[]>('/api/devices','GET',undefined,next=>{
      setRows(next)
      if(!next.some(item=>item.device_id===selected))setSelected('simulation')
    })
  }
  function toggleDiagnostics(){
    setShow(!show)
    if(!show)void device.command('/api/device/diagnostics','GET',undefined,setDiagnostics)
  }
  return <section id="desktop-device-control" className="panel device-panel" aria-label={t('deviceControl')}>
    <header className="lab-panel-head"><Cable size={20}/><div><h2>{display('deviceControl')}</h2><span className={status.simulated?'simulation-label':''}>{known(status.label)}</span></div></header>
    <div className="device-grid"><Controller values={playback.commanded_rms}/><div className="device-form">
      <label className="field">{t('deviceSelector')}<select value={selected} onChange={e=>{setSelected(e.target.value);setFormat('shared/int16')}}>
        {rows.map(item=><option key={item.device_id} value={item.device_id}>{item.simulated ? known(item.device_name) : item.device_name}</option>)}</select></label>
      <div className="toolbar wrap"><button className="button small-btn" type="button" onClick={refresh}>{t('refreshDevices')}</button>
        <button className="button small-btn" type="button" onClick={()=>void device.connect(selected,format.startsWith('exclusive'),format.endsWith('float32')?'float32':'int16')}
          disabled={!row||(!row.simulated&&row.formats?.[format]!=='supported')}>{t('connect')}</button>
        <button className="button small-btn" type="button" disabled={!status.connected} onClick={()=>void device.disconnect()}>{t('disconnect')}</button></div>
      {!row?.simulated&&<label className="field">{t('wasapiFormat')}<select value={format} onChange={e=>setFormat(e.target.value)}>
        {['shared/int16','shared/float32','exclusive/int16','exclusive/float32'].map(value=><option key={value}>{value}</option>)}</select>
        <small>{row?.formats?.[format]??row?.warnings?.join(' ')}</small></label>}
      <Range label={t('masterGain')} value={gain} min={0} max={.5} step={.01} change={value=>{setGain(value);if(value===0)void device.stop()}}/>
      <div className="toolbar wrap">
        <button className="button small-btn" onClick={()=>{device.setDC(false);setGain(.05)}}>{t('direct005')}</button>
        <button className="button small-btn" onClick={()=>{device.setDC(false);setGain(.20)}}>{t('usbDemo020')}</button>
        <small>{t('nextPlayOnly')} {device.dc?t('dcRemoval'):t('direct')}</small>
      </div>
      {playback.status==='playing'&&<small>{t('gainEditsApplyOnTheNextPlay')}</small>}
      <div className="output-strip"><strong>{known(playback.status)}</strong><span>{number(playback.position_s)} / {number(playback.duration_s)} s</span>
        <span>{t('48KhzQuad')} {status.sample_format==='int16'?t('pcm16'):t('float32')}</span></div>
      <progress aria-label={t('devicePlaybackProgress')} value={playback.position_s} max={playback.duration_s||1}/>
      {active&&<small className="active-digest" title={active.source_canonical_sha256}>{status.simulated?t('simulation'):t('realUsbPlayback')} · {active.source_signal_id.slice(0,24)} {t('gain')} {active.master_gain} {t('playingSha256')} {active.source_canonical_sha256.slice(0,16)}</small>}
      {(playback.error||status.error)&&<div className="alert" role="alert"><Diagnostic message={(playback.error||status.error)!}/></div>}
      <div className="toolbar wrap"><button className="button stop-button" type="button" onClick={()=>void device.stop()}>{t('stop')}</button>
        <button className="button small-btn" type="button" onClick={toggleDiagnostics}>{show?t('closeDiagnostics'):t('deviceDiagnostics')}</button></div>
    </div></div>
    <Calibration device={device} gain={gain}/>
    {show&&<section className="diagnostic-list" aria-label={t('deviceDiagnosticsAlt')}><h3>{display('wasapiDiagnostics')}</h3>
      <p>{diagnostics?.error??diagnostics?.host_apis.join(' · ')??t('enumerating')}</p>
      {diagnostics?.sounddevice&&<p>{display('sounddevice')} {diagnostics.sounddevice} · {diagnostics.portaudio}</p>}
      {diagnostics?.endpoints.map(item=><div className="data-row" key={item.name}><span>{item.name}</span>
        <b>{item.channels} {t('ch')} {item.default_rate} {t('hz')} {item.sony_usb?t('sonyUsb'):t('otherEndpoint')}</b></div>)}
      <p>{diagnostics?.hid_initialization}</p></section>}
  </section>
}
