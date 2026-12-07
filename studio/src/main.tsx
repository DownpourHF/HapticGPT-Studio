import {promptErrors} from './prompt'
import {AgentFeedback,PlanReview} from './feedback'
import {Diagnostic} from './i18n/diagnostics'
import {LanguageProvider,LanguageSelector,useI18n} from './i18n'
import { FormEvent, useCallback, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, AudioLines, BookOpen, ChevronDown, ChevronLeft, ChevronRight, CircleAlert, Command, GalleryVerticalEnd,
  History, LayoutPanelLeft, Maximize, MessageSquare, Pencil, Plus, Redo2, Send, Settings2, SlidersHorizontal, Sparkles, Undo2, X } from 'lucide-react'

import { api, Asset, assetSource, Attachment, AudioRequest, Candidate, connect, Demo, Job, Metrics, nice, number, Session,
  SessionList, Settings, settled, SignalRef, System, TextRequest, Turn, Version } from './api'
import { CandidateCards, CorrectionPanel, Inspector, Progress, StatusPill, ToolTimeline } from './components'
import { EditorTools, GenerationForm, LibraryMode, SettingsMode, WavPicker } from './modes'
import { useResource, WavePanel } from './plots'
import {ExperienceLab} from './experience'
import {Together} from './together'
import {currentClip, DevicePanel, handle, Meta, useDesktopDevice} from './device'
import {Audience,chapters} from './audience'
import type {Segment} from './timeline'
import './studio.css'
import './product.css'

type Mode = 'agent'|'text'|'audio'|'library'|'editor'|'demos'|'settings'|'experience'
const modes = [
  {id:'agent', label:'Design Agent', icon:Sparkles},
  {id:'text', label:'Text to Haptic', icon:Command},
  {id:'audio', label:'Audio to Haptic', icon:AudioLines},
  {id:'library', label:'Haptic Library', icon:BookOpen},
  {id:'editor', label:'Waveform Editor', icon:SlidersHorizontal},
  {id:'experience', label:'Experience Lab', icon:Activity},
  {id:'demos', label:'Saved Demos', icon:GalleryVerticalEnd},
] as const
const prompts = [
  {label:'Dragon landing', prompt:'设计巨龙落地的振动，持续3秒。', detail:'3 s impact and rumble'},
  {label:'Racing engine', prompt:'设计赛车发动机启动和加速，持续3秒。', detail:'Ignition and accelerating sweep'},
  {label:'Energy charge', prompt:'设计科幻能量蓄力，频率逐渐升高，末尾有冲击，持续3秒。', detail:'Rising energy with a final hit'},
]
const intro: Record<Mode,{title:string;description:string}> = {
  agent:{title:'Design Agent',description:'Describe a sensation, iterate on the result, and inspect every design decision.'},
  text:{title:'Text to Haptic',description:'Generate and compare HapticGen candidates from an English, Chinese or mixed prompt.'},
  audio:{title:'Audio to Haptic',description:'Turn audio transients and textures into timed haptic signals.'},
  library:{title:'Haptic Library',description:'Browse, compare and reuse haptic signals from your local library.'},
  editor:{title:'Waveform Editor',description:'Inspect and apply deterministic edits with full version history.'},
  demos:{title:'Saved Demos',description:'Open recorded designs with their original waveform, tool trace and measurements.'},
  experience:{title:'Experience Lab',description:'Play, compare and route haptic signals to the desktop device.'},
  settings:{title:'Studio settings',description:'Configure the planner, compute backend and local workspace.'},
}

function Logo() {
  const {t, display} = useI18n()
  return <div className="brand"><div className="brand-icon" aria-hidden="true"><AudioLines size={22} strokeWidth={2.2}/></div>
    <div><strong>HapticGPT</strong><small>{t('designStudio')}</small></div></div>
}

function App() {
  const {t, display, known, signalTitle, language:lang, initialize, failure, dismissFailure} = useI18n()
  const [settings,setSettings] = useState<Settings>()
  const [system,setSystem] = useState<System>()
  const [mode,setMode] = useState<Mode>('agent')
  const [sessions,setSessions] = useState<SessionList[]>([])
  const [projectSearch,setProjectSearch] = useState('')
  const [trash,setTrash] = useState<SessionList[]>()
  const [session,setSession] = useState<Session>()
  const [sid,setSid] = useState('')
  const [turn,setTurn] = useState<Turn>()
  const [watchTurn,setWatchTurn] = useState('')
  const [jobs,setJobs] = useState<Partial<Record<'text'|'audio',Job>>>({})
  const [watchJob,setWatchJob] = useState<{id:string;task:'text'|'audio'}>()
  const [savedJobs,setSavedJobs] = useState<Partial<Record<'text'|'audio',string>>>({})
  const [focus,setFocus] = useState<SignalRef>()
  const [compare,setCompare] = useState<SignalRef>()
  const [selection,setSelection] = useState<[number,number]>()
  const [demos,setDemos] = useState<Demo[]>([])
  const [demo,setDemo] = useState<Session>()
  const [demoId,setDemoId] = useState('')
  const [demoTurn,setDemoTurn] = useState<Turn>()
  const [message,setMessage] = useState('')
  const [reviewPlan,setReviewPlan] = useState(false)
  const [agentAudio,setAgentAudio] = useState<Attachment>()
  const [audio,setAudio] = useState<Attachment>()
  const [position,setPosition] = useState<number>()
  const [error,setError] = useState('')
  const [notice,setNotice] = useState('')
  const [modal,setModal] = useState<'rename'|'save'|'duplicate'|'archive'>()
  const [title,setTitle] = useState('')
  const [saving,setSaving] = useState(false)
  const [revision,setRevision] = useState(0)
  const [showHistory,setShowHistory] = useState(false)
  const [left,setLeft] = useState(true)
  const [right,setRight] = useState(true)
  const initialShowcase=new URLSearchParams(location.search).has('showcase')
  const [presentation,setPresentation] = useState(initialShowcase)
  const [showcase,setShowcase] = useState<number|null>(initialShowcase?0:null)
  const [audience,setAudience] = useState(new URLSearchParams(location.search).has('audience'))
  const [audienceLab,setAudienceLab] = useState<'scenes'|'compare'>('scenes')
  const [labView,setLabView] = useState<'scenes'|'compare'>('scenes')
  const [pinned,setPinned] = useState<SignalRef>()
  const [labBinding,setLabBinding] = useState<SignalRef>()
  const [clipTransfer,setClipTransfer] = useState<{session:string;clip:Segment}>()
  const transferring = useRef(false)
  const [pair,setPair] = useState<[SignalRef?,SignalRef?]>([])
  const [gain,setGain] = useState(.05)
  const [network,setNetwork] = useState('Connecting…')
  const [visitedGeneration,setVisitedGeneration] = useState<Partial<Record<'text'|'audio',boolean>>>({})
  const signalViews = useRef<Partial<Record<Mode,{focus?:SignalRef;compare?:SignalRef;selection?:[number,number]}>>>({})
  const textBox = useRef<HTMLTextAreaElement>(null)
  const messages = useRef<HTMLDivElement>(null)
  const postingJob = useRef(false)
  const jobLoadSequence = useRef(0)
  const activeSession = useRef(sid)
  const projectEpoch=useRef(0)
  const posting=useRef(false)
  const readingTurn=useRef(0)

  const alert = useCallback((value:string) => {setError(value);setNotice('')},[])
  const report = useCallback((value:string) => {setNotice(value);setError('')},[])
  const desktop = useDesktopDevice(!!settings,alert)
  useEffect(()=>{
    function exit(event:KeyboardEvent){
      if(event.key==='Escape'&&!document.fullscreenElement){
        if(audience)setAudience(false)
        else setPresentation(false)
      }
    }
    function fullscreen(){
      if(!document.fullscreenElement&&!audience)setPresentation(false)
    }
    window.addEventListener('keydown',exit)
    document.addEventListener('fullscreenchange',fullscreen)
    return ()=>{window.removeEventListener('keydown',exit);document.removeEventListener('fullscreenchange',fullscreen)}
  },[audience])
  const refresh = useCallback(()=>setRevision(v=>v+1),[])
  useEffect(() => {
    let active = true
    async function init() {
      try {
        const boot = await connect()
        const [listed, demoRows] = await Promise.all([api<SessionList[]>('/api/sessions'),api<Demo[]>('/api/demos')])
        if (!active) return
        const available=listed.filter(row=>!row.unavailable)
        let next = available.find(s=>s.session_id===localStorage.getItem('hapticgpt.session')) ?? available[0]
        if (!next) next = await api<SessionList>('/api/sessions','POST',{name:'Untitled design'})
        if (!active) return
        setSessions(listed.some(row=>row.session_id===next.session_id)?listed:[next,...listed])
        setDemos(demoRows)
        activeSession.current=next.session_id
        setSid(next.session_id)
        initialize(boot.settings.language)
        setSettings(boot.settings)
        setNetwork('Connected')
        if (['balanced','performance'].includes(boot.settings.performance_mode)) {
          requestAnimationFrame(()=>requestAnimationFrame(()=>{
            if(active)void api('/api/models/startup','POST').catch(e=>alert(e.message))
          }))
        }
      } catch(e) {if (active) {alert((e as Error).message);setNetwork('Studio unavailable')}}
    }
    void init()
    return ()=>{active=false}
  }, [alert])
  useEffect(() => {
    if (!settings) return
    const timerId = window.setInterval(update, 5000)
    let active = true
    function update() {
      api<System>('/api/system').then(v=>{if(active)setSystem(v)}).catch(()=>{if(active)setNetwork('Reconnecting…')})
    }
    update()
    return ()=>{active=false;clearInterval(timerId)}
  }, [settings])
  useEffect(() => {if(system)setNetwork('Connected')},[system])
  useEffect(() => {
    if (!sid) return
    const abort = new AbortController()
    localStorage.setItem('hapticgpt.session', sid)
    api<Session>(`/api/sessions/${sid}`,'GET',undefined,abort.signal)
      .then(data => {if(!abort.signal.aborted){setSession(data);if (data.pending) setWatchTurn(data.pending.turn_id)
        if(data.active_job)setWatchJob({id:data.active_job.job_id,task:data.active_job.task})}})
      .catch(e=>{if(!abort.signal.aborted)alert(e.message)})
    api<SessionList[]>('/api/sessions','GET',undefined,abort.signal).then(setSessions).catch(e=>{if(!abort.signal.aborted)alert(e.message)})
    return ()=>abort.abort()
  },[sid,revision,alert])
  useEffect(() => {
    if (!watchTurn || !sid) return
    let active = true
    let timer:number
    const base = `/api/sessions/${sid}/turns/${watchTurn}`
    async function poll() {
      try {
        const status = await api<Turn>(base+'/status')
        const done = settled(status.status)
        const row = done ? await api<Turn>(base) : status
        if(!active)return
        setTurn(row)
        if(done){setWatchTurn('');refresh()}
        else timer=window.setTimeout(poll,260)
      } catch(e) {if(active){alert((e as Error).message);timer=window.setTimeout(poll,1000)}}
    }
    void poll()
    return()=>{active=false;clearTimeout(timer)}
  },[sid,watchTurn,refresh,alert])
  const watchedId = watchJob?.id
  const watchedTask = watchJob?.task
  useEffect(() => {
    if (!watchedId || !watchedTask || !sid) return
    let active=true
    let timer:number
    const task = watchedTask
    async function poll() {
      try {
        const row = await api<Job>(`/api/sessions/${sid}/jobs/${watchedId}`)
        if(!active)return
        setJobs(previous=>({...previous,[task]:row}))
        if(settled(row.status)){setWatchJob(previous=>previous?.id===watchedId?undefined:previous);refresh()}
        else timer=window.setTimeout(poll,450)
      } catch(e) {if(active){alert((e as Error).message);timer=window.setTimeout(poll,1300)}}
    }
    void poll()
    return()=>{active=false;clearTimeout(timer)}
  },[sid,watchedId,watchedTask,refresh,alert])
  useEffect(() => {
    if (!session || session.session_id !== sid || turn || watchTurn || mode !== 'agent') return
    const last = session.turns.at(-1)
    if (!last) return
    const controller = new AbortController()
    api<Turn>(`/api/sessions/${sid}/turns/${last.turn_id}`,'GET',undefined,controller.signal).then(setTurn).catch(e=>{
      if(!controller.signal.aborted)alert(e.message)
    })
    return()=>controller.abort()
  },[session,sid,turn,watchTurn,mode,alert])
  useEffect(() => {
    if(!notice)return
    const timer=window.setTimeout(()=>setNotice(''),4500)
    return()=>clearTimeout(timer)
  },[notice])
  useEffect(() => {
    if (messages.current) messages.current.scrollTop = messages.current.scrollHeight
  }, [turn?.turn_id])

  const scope = `/api/sessions/${sid}`
  const current = session?.session_id === sid ? session : undefined
  const content = mode === 'demos' ? demo : current
  const version = current?.selected_version
  const job = mode === 'text' || mode === 'audio' ? jobs[mode] : undefined
  const modeTurn = mode === 'agent' ? turn : mode === 'demos' ? demoTurn : undefined
  const sourceScope = mode === 'demos' ? `/api/demos/${demoId}` : scope
  function versionRef(saved:Version, name='Current version', titleKey:SignalRef['titleKey']='currentVersion', titleIndex?:number):SignalRef {
    const attachment=saved.selection?.attachment
    return {url:scope+'/signals/'+saved.signal_id,title:name,titleKey,titleIndex,source:saved.source,token:saved.signal_id,
      candidate:saved,version:saved,audioUrl:attachment?scope+'/audio/'+attachment:undefined}
  }
  const demoToken = demo?.active_signal
  const demoVersion = demo?.versions.find(v=>v.signal_id===demoToken)
  const demoCandidate = demoTurn?.candidates?.find(c=>c.signal_id===demoToken)
  const turnRows = modeTurn?.candidates ?? modeTurn?.completed_candidates ?? []
  const candidates:SignalRef[] = modeTurn ? turnRows.filter(c=>c.signal_id && (mode !== 'demos' || demo?.available_signals?.includes(c.signal_id)))
    .map((c,i)=>({url:sourceScope+'/signals/'+c.signal_id,title:`${c.source === 'DSP' ? 'DSP candidate' : 'Candidate'} ${i+1}`,
      source:mode==='demos' ? `Saved Demo · ${c.source}` : c.source, token:c.signal_id,titleKey:c.source==='DSP'?'dspCandidateIndex' as const:'candidateIndex' as const,titleIndex:i+1,candidate:c})) :
    (job?.valid_candidates ?? []).map((c,i)=>({url:scope+`/jobs/${job?.job_id}/candidates/${c.ordinal}`,title:`Candidate ${i+1}`,
      titleKey:'candidateIndex' as const,titleIndex:i+1,source:job&&savedJobs[job.task]===job.job_id ? `Saved Result · ${c.source}` : c.source,candidate:c}))
  let signal = focus
  if (!signal && mode === 'demos' && demoToken && demo?.available_signals?.includes(demoToken)) signal = {
    url:sourceScope+'/signals/'+demoToken,title:demo.name ?? 'Saved vibration',source:'Saved Demo',
    candidate:demoCandidate ?? demoVersion,token:demoToken,version:demoVersion,
  }
  if (!signal && job && candidates.length) signal = [...candidates].sort((a,b)=>(b.candidate?.reward?.score ?? -Infinity)-(a.candidate?.reward?.score ?? -Infinity))[0]
  if (!signal && (mode==='agent'||mode==='editor'||mode==='settings') && version) signal = versionRef(version)
  if (!signal && mode==='agent' && modeTurn?.selected_signal) signal = candidates.find(c=>c.token===modeTurn.selected_signal)
  const {data:metrics} = useResource<Metrics>(signal?.url && mode !== 'settings' ? signal.url+'/analysis' : undefined)
  const {data:compareMetrics} = useResource<Metrics>(compare?.url && compare.url+'/analysis')
  const {data:signalMeta} = useResource<Meta>(signal?.url && mode !== 'settings' ? signal.url+'/metadata' : undefined)
  const activeClip = currentClip(desktop.playback)


  function switchMode(next:Mode, reset=false) {
    if(next==='experience'&&mode!=='experience'&&signal&&signalMeta)setPinned({...signal,candidate:signal.candidate&&{...signal.candidate,canonical_sha256:signalMeta.canonical_sha256}})
    if(reset)signalViews.current={}
    else if(next===mode)return
    else signalViews.current[mode]={focus,compare,selection}
    const remembered=signalViews.current[next]
    setMode(next);setFocus(remembered?.focus);setCompare(remembered?.compare);setSelection(remembered?.selection);setError('')
    if(next==='text'||next==='audio')setVisitedGeneration(previous=>({...previous,[next]:true}))
  }
  function switchSession(id:string) {
    if (id === sid) {
      switchMode('agent')
      return
    }
    activeSession.current=id
    ++projectEpoch.current
    ++readingTurn.current
    ++jobLoadSequence.current
    setSid(id);setSession(undefined);setTurn(undefined);setWatchTurn('');setWatchJob(undefined);setJobs({});setSavedJobs({})
    setAudio(undefined);setPosition(undefined);setAgentAudio(undefined);setMessage('');setDemo(undefined)
    setPinned(undefined);setLabBinding(undefined);setClipTransfer(undefined);setPair([]);setModal(undefined);switchMode('agent',true)
  }
  async function create() {
    if(posting.current)return
    posting.current=true
    const epoch=projectEpoch.current
    try {const row=await api<SessionList>('/api/sessions','POST',{name:'Untitled design'});if(projectEpoch.current===epoch)switchSession(row.session_id);else refresh()}
    catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)}
    finally{posting.current=false}
  }
  async function send(event:FormEvent) {
    event.preventDefault()
    if(!message.trim()||watchTurn||posting.current)return
    const epoch=projectEpoch.current
    posting.current=true
    setSaving(true);setError('')
    try {
      const row = await api<{turn_id:string}>(scope+'/messages','POST',{message:message.trim(),attachment:agentAudio?.attachment,
        review_plan:reviewPlan,request_id:crypto.randomUUID().replaceAll('-','')})
      if(projectEpoch.current!==epoch)return
      setTurn({turn_id:row.turn_id,status:'queued',user_message:message})
      setWatchTurn(row.turn_id);setMessage('');setAgentAudio(undefined);setFocus(undefined);setCompare(undefined)
    } catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)} finally {posting.current=false;setSaving(false)}
  }
  async function action(path:string) {
    if(posting.current)return
    posting.current=true
    const epoch=projectEpoch.current
    try {const row=await api<{turn_id:string}>(scope+path,'POST');if(projectEpoch.current===epoch){setWatchTurn(row.turn_id);setFocus(undefined);setCompare(undefined)}}
    catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)}
    finally{posting.current=false}
  }
  async function approve(){
    if(!watchTurn||posting.current)return
    const epoch=projectEpoch.current
    posting.current=true;setSaving(true)
    try {
      const row=await api<Turn>(scope+`/turns/${watchTurn}/approve`,'POST')
      if(projectEpoch.current===epoch)setTurn(old=>old?.stage==='awaiting_approval'?row:old)
    }catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)}
    finally{posting.current=false;setSaving(false)}
  }
  async function uploadAgent(file:File) {
    const epoch=projectEpoch.current
    try {const attachment=await api<Attachment>(scope+'/audio','POST',file);if(projectEpoch.current===epoch)setAgentAudio({...attachment,name:file.name})}
    catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)}
  }
  async function generate(body:TextRequest|AudioRequest) {
    const task='text' in body ? 'text' : 'audio'
    if (postingJob.current) return
    if (watchJob&&!settled(jobs[watchJob.task]?.status)) {alert('A generation request is already being monitored in this project.');return}
    postingJob.current = true
    const epoch=projectEpoch.current
    try {
      ++jobLoadSequence.current
      setError('');setFocus(undefined);setCompare(undefined);setSavedJobs(previous=>({...previous,[task]:undefined}))
      const data=await api<Job>(scope+'/generate/'+task,'POST',body)
      if (projectEpoch.current!==epoch) return
      setJobs(previous=>({...previous,[task]:data}));setWatchJob({id:data.job_id,task});refresh()
    } catch(e){if(projectEpoch.current===epoch) alert((e as Error).message)}
    finally {postingJob.current=false}
  }
  async function loadJob(id:string, project=sid) {
    const projectScope='/api/sessions/'+project
    const request=++jobLoadSequence.current
    try {
      const data=await api<Job>(projectScope+'/jobs/'+id)
      if(request!==jobLoadSequence.current||activeSession.current!==project)return
      delete signalViews.current[data.task]
      setJobs(previous=>({...previous,[data.task]:data}));setSavedJobs(previous=>({...previous,[data.task]:id}));setFocus(undefined);setCompare(undefined)
      if(!settled(data.status))setWatchJob({id,task:data.task})
      if(data.task==='audio'&&data.request && 'attachment' in data.request) {
        const attachment=data.request.attachment
        const preview=await api<Attachment['preview']>(projectScope+`/audio/${attachment}/preview`)
        if(request===jobLoadSequence.current&&activeSession.current===project)setAudio({attachment,preview,name:'Saved request audio'})
      }
    }catch(e){if(request===jobLoadSequence.current)alert((e as Error).message)}
  }
  async function readDemo(id:string) {
    try {
      const data=await api<Session>('/api/demos/'+id)
      switchMode('demos');setDemo(data);setDemoId(id)
      setDemoTurn(data.turns.find(t=>t.turn_id===data.featured_turn))
    }catch(e){alert((e as Error).message)}
  }
  async function openChapter(index:number){
    setShowcase(index)
    const [,,,target]=chapters[index]
    if(target==='correction'){await readDemo('C');return}
    if(target==='experience'){openLab();return}
    const project=sessions.find(row=>row.name===chapters[index][2])
    if(!project){switchMode(target);alert('Saved project unavailable. Open Saved Demos or create a design.');return}
    if(project.session_id!==sid){
      switchSession(project.session_id)
      if(target!=='agent')switchMode(target,true)
    }else switchMode(target)
    if(target==='agent')return
    try{
      const saved=await api<Session>('/api/sessions/'+project.session_id)
      const job=[...(saved.jobs??[])].reverse().find(row=>row.task===target)
      if(job)await loadJob(job.job_id,project.session_id)
    }catch(e){alert((e as Error).message)}
  }
  function choose(value:SignalRef) {
    setFocus(value);setSelection(undefined);setRight(true)
  }
  function toggleCompare(value:SignalRef) {
    setCompare(old=>old?.url===value.url ? undefined : value)
  }
  async function transferSignal(value:SignalRef, destination:'agent'|'editor'|'clip'){
    if(transferring.current)return
    transferring.current=true
    const project=sid, epoch=projectEpoch.current
    try{
      const meta=await api<Meta>(value.url+'/metadata')
      if(projectEpoch.current!==epoch)return
      const saved=await api<Version>(scope+'/handoff','POST',{
        ref:value.url,canonical_sha256:meta.canonical_sha256,select:destination!=='clip',
      })
      if(projectEpoch.current!==epoch)return
      if(destination==='clip')setClipTransfer({session:project,clip:{token:saved.signal_id,offset:0,duration:0,gain:1,label:signalTitle(value)}})
      switchMode(destination==='agent'?'agent':'editor')
      setFocus(undefined);setCompare(undefined);setSelection(undefined);setTurn(undefined);refresh()
    }catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)}
    finally{transferring.current=false}
  }
  async function useCandidate(asEditor:boolean) {
    if(!signal||posting.current)return
    const epoch=projectEpoch.current
    posting.current=true
    try {
      if (job && signal.candidate?.ordinal != null) {
        await api(signal.url+'/select','POST')
      } else if (mode === 'agent' && turn && signal.token && candidates.some(c=>c.token===signal?.token)) {
        await api(scope+`/turns/${turn.turn_id}/select/${signal.token}`,'POST')
      }
      if(projectEpoch.current!==epoch)return
      refresh()
      if(asEditor){switchMode('editor');setFocus(undefined);setCompare(undefined);setSelection(undefined)}
      else report('Candidate selected as project version')
    }catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)}
    finally{posting.current=false}
  }
  async function dialogSubmit(event:FormEvent) {
    event.preventDefault()
    if(posting.current)return
    posting.current=true
    const epoch=projectEpoch.current
    setSaving(true)
    try {
      if(modal==='rename')await api(scope,'PATCH',{name:title.trim()})
      else if(modal==='duplicate') {
        const row=await api<SessionList>(scope+'/duplicate','POST',{name:title.trim()})
        if(projectEpoch.current===epoch)switchSession(row.session_id)
        else refresh()
        return
      } else if(modal==='archive') {
        await api(scope+'/archive','PATCH',{archived:true})
        if(projectEpoch.current===epoch){
          const next=sessions.find(row=>row.session_id!==sid&&!row.unavailable)??await api<SessionList>('/api/sessions','POST',{name:'Untitled design'})
          if(projectEpoch.current===epoch)switchSession(next.session_id)
        }
        refresh()
        if(trash)void showTrash()
        return
      }
      else if(signal) {
        let token=signal.token
        if(!token&&job&&signal.candidate?.ordinal != null) token=(await api<Version>(signal.url+'/select','POST')).signal_id
        if(!token)throw new Error('Select a project signal before saving.')
        await api(scope+`/signals/${token}/save`,'POST',{name:title.trim()})
      }
      if(projectEpoch.current===epoch){report(modal==='rename'?'Project renamed':'Saved to My Library');setModal(undefined);refresh()}
    }catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)}
    finally{posting.current=false;setSaving(false)}
  }
  async function showTrash(){
    try {setTrash(await api<SessionList[]>('/api/sessions?archived=true'))}
    catch(e){alert((e as Error).message)}
  }
  async function restoreProject(id:string){
    if(posting.current)return
    posting.current=true
    try {await api('/api/sessions/'+id+'/archive','PATCH',{archived:false});await showTrash();refresh()}
    catch(e){alert((e as Error).message)}
    finally{posting.current=false}
  }
  async function readTurn(id:string){
    const request=++readingTurn.current
    try {const row=await api<Turn>(scope+'/turns/'+id);if(request===readingTurn.current){setTurn(row);setFocus(undefined)}}
    catch(e){if(request===readingTurn.current)alert((e as Error).message)}
  }
  function save() {setTitle('Designed haptic effect');setModal('save')}
  async function assetInEditor(asset:Asset) {
    await transferSignal({url:'/api/library/'+asset.asset_id+'/signal',title:asset.name},'editor')
  }
  async function importLab(file:File) {
    const imported=await api<Version>(scope+'/waveform','POST',file)
    refresh()
    return {...versionRef(imported,file.name),titleKey:undefined}
  }
  function openLab(useSignal=false) {
    if(useSignal&&signal){
      const audioUrl=mode==='audio'&&audio&&job?.request&&'attachment' in job.request&&job.request.attachment===audio.attachment&&
        signal.url.includes('/jobs/'+job.job_id+'/')?scope+'/audio/'+audio.attachment:signal.audioUrl
      setLabBinding({...signal,audioUrl})
      setPinned(signal)
    }
    setLabView('scenes')
    switchMode('experience')
  }
  async function endPresentation(){
    setPresentation(false)
    if(document.fullscreenElement)await document.exitFullscreen()
  }
  async function importEditor(file:File) {
    try {await api(scope+'/waveform','POST',file);setFocus(undefined);refresh();report('Haptic WAV imported')}
    catch(e){alert((e as Error).message)}
  }
  async function restore(version:Version) {
    try {await api(scope+`/versions/${version.version_id}/restore`,'POST');setFocus(undefined);setCompare(undefined);refresh();report('Version restored')}
    catch(e){alert((e as Error).message)}
  }
  async function cancel(value:'job'|'turn') {
    const epoch=projectEpoch.current
    try {
      if(value==='job'&&job){const row=await api<Job>(scope+`/jobs/${job.job_id}/cancel`,'POST')
        if(projectEpoch.current===epoch)setJobs(old=>old[job.task]?.job_id===job.job_id&&!settled(old[job.task]?.status)?{...old,[job.task]:row}:old)}
      if(value==='turn'&&watchTurn){const row=await api<Turn>(scope+`/turns/${watchTurn}/cancel`,'POST')
        if(projectEpoch.current===epoch)setTurn(old=>old?.turn_id===row.turn_id&&!settled(old?.status)?row:old)}
    }catch(e){if(projectEpoch.current===epoch)alert((e as Error).message)}
  }
  const wave = <WavePanel key={signal?.url ?? 'empty'} url={signal?.url} name={signal && signalTitle(signal)} metrics={metrics}
    compareUrl={compare?.url} selection={selection} onSelection={(a,b)=>setSelection([a,b])} position={activeClip?.source_canonical_sha256===signalMeta?.canonical_sha256&&activeClip ? desktop.playback.clip_position_s : mode==='audio' ? position : undefined}
    alignedDuration={mode==='audio' ? audio?.preview.duration_s : undefined}/>
  const visibleRight = !presentation && right && mode !== 'settings' && mode !== 'experience'
  const selectedIsCandidate = candidates.some(c=>c.url===signal?.url)
  const page = intro[mode]
  const label = modes.find(item=>item.id===mode)

  return <div className={`studio theme-${settings?.theme ?? 'graphite'} ${presentation?'presentation':''} ${audience?'audience-open':''}`}>
    {audience&&<Audience initial={showcase??0} sessions={sessions} device={desktop} gain={gain}
      close={()=>{setAudience(false);if(document.fullscreenElement)void document.exitFullscreen().catch(e=>alert(e.message))}}
      details={index=>{setAudience(false);setPresentation(true);void openChapter(index)}}
      lab={<ExperienceLab audience device={desktop} gain={gain} setGain={setGain} pair={pair}
        view={audienceLab} setView={setAudienceLab} importWave={importLab} report={alert}/>}/>}
    <header className="top"><Logo/><div className="top-project">
      {!left&&<button className="icon-btn" type="button" aria-label={t('expandNavigation')} onClick={()=>setLeft(true)}><LayoutPanelLeft size={17}/></button>}
      <span className="top-separator"/><span className="top-workspace">{t('workspace')}</span><ChevronRight size={13}/>
      <button className="project-name" type="button" disabled={!current} aria-label={t('renameCurrentProject')} onClick={()=>{setTitle(current?.name ?? 'Untitled design');setModal('rename')}}>
        {content?.name ?? t('untitledDesign')} <Pencil size={13}/></button>
    </div><div className="top-actions"><LanguageSelector location="top"/>
      <span className="runtime-chip"><i/> {mode === 'agent' && turn?.planner_fallback ? t('offlineTurnRuleFallback') :
        mode === 'agent' && turn?.planner_source === 'online_response' ? t('onlineTurn') : known(system?.provider.mode ?? network)}</span>
      <button className="top-chip compute-chip" type="button" onClick={()=>switchMode('settings')}><Activity size={14}/>{system?.models.gpus.length ? t('cudaHost') : t('cpuHost')}
        {system?.models.workers.text_cuda_fp16?.state==='idle' ? t('hapticgenReady') :
          system?.models.workers.audio_cpu_fp32?.state==='idle' ? t('sound2hapReady') : ''}</button>
      <button className="top-chip device-chip" type="button" title={known(desktop.status.label)} onClick={()=>openLab()}>
        {desktop.status.simulated?t('simulationMode'):known(desktop.status.label)}
      </button>
      <button className="button stop-button top-stop" type="button" onClick={()=>void desktop.stop()}>{t('stopOutput')}</button>
      {!presentation&&<button className="button projector-button" type="button" onClick={()=>{setPresentation(true);openLab()}}><Maximize size={16}/> {t('presentationMode')}</button>}
      <button className="icon-btn settings-toggle" type="button" onClick={()=>switchMode('settings')} aria-label={t('studioSettings')}><Settings2 size={19}/></button>
    </div></header>
    {presentation&&<nav className="presentation-nav" aria-label={t('presentationNavigation')}>
      <button className="button" type="button" aria-current={mode==='text'?'page':undefined} onClick={()=>switchMode('text')}>{t('aiGeneration')}</button>
      <button className="button" type="button" aria-current={mode==='agent'?'page':undefined} onClick={()=>switchMode('agent')}>{t('agentDesign')}</button>
      <button className="button" type="button" aria-current={mode==='experience'&&labView==='scenes'?'page':undefined} onClick={()=>openLab()}>{t('hapticExperience')}</button>
      <button className="button" type="button" aria-current={mode==='experience'&&labView==='compare'?'page':undefined}
        onClick={()=>{switchMode('experience');setLabView('compare')}}>{t('aBComparison')}</button>
      <button className="button" onClick={()=>setShowcase(0)}>{t('classDemo')}</button>
      <button className="button primary" type="button" onClick={()=>setAudience(true)}>{t('audienceView')}</button>
      <button className="button" onClick={()=>switchMode('demos')}>{t('savedDemos')}</button>
      <div className="presentation-actions"><button className="button" type="button" onClick={()=>void document.documentElement.requestFullscreen().catch(e=>alert(e.message))}>{t('fullScreen')}</button>
        <button className="button" type="button" onClick={()=>void endPresentation()}>{t('exitPresentation')}</button></div>
    </nav>}
    {presentation&&showcase!==null&&<section className="showcase-strip" aria-label={t('classDemo')}>
      <div><small>{t('classDemoAlt')} {showcase+1} / {chapters.length}</small><h2>{known(chapters[showcase][0],true)}</h2><p>{known(chapters[showcase][1],true)}</p></div>
      <div className="toolbar wrap">
        <button className="button" disabled={showcase===0} onClick={()=>void openChapter(showcase-1)}>{t('previous')}</button>
        <button className="button primary" onClick={()=>void openChapter(showcase)}>{t('openChapter')}</button>
        <button className="button" disabled={showcase===chapters.length-1} onClick={()=>void openChapter(showcase+1)}>{t('next')}</button>
        <button className="button" onClick={()=>{setShowcase(null);openLab()}}>{t('closeGuide')}</button>
      </div>
    </section>}
    <div className={`layout ${left&&!presentation?'':'left-hidden'} ${visibleRight?'':'right-hidden'}`}>
      {left&&!presentation&&<nav className="sidebar" aria-label={t('studioNavigation')}>
        <div className="side-heading"><span>{t('workspaceAlt')}</span><button className="icon-btn" type="button" aria-label={t('collapseNavigation')} onClick={()=>setLeft(false)}><ChevronLeft size={17}/></button></div>
        <button className="new-design" type="button" disabled={!settings} onClick={()=>void create()}><Plus size={19}/>{t('newDesign')}</button>
        <div className="nav-section">{modes.map(({id,label,icon:Icon})=><button type="button" key={id} data-testid={`nav-${id}`}
          className={`nav-link ${mode===id?'active':''}`} aria-current={mode===id?'page':undefined} onClick={()=>switchMode(id)}><Icon size={18}/><span>{known(label,true)}</span></button>)}</div>
        <div className="side-heading projects-heading"><span>{t('projects')}</span><History size={15}/></div>
        <input className="project-search" type="search" aria-label={t('projectSearch')} placeholder={t('projectSearch')} value={projectSearch} onChange={e=>setProjectSearch(e.target.value)}/>
        <div className="project-list">{sessions.filter(row=>row.name.toLocaleLowerCase().includes(projectSearch.trim().toLocaleLowerCase())).map(row=><button type="button" key={row.session_id} className={`project-link ${row.session_id===sid?'active':''}`}
          onClick={()=>row.unavailable?alert(t('projectUnreadable',{id:row.session_id})):switchSession(row.session_id)}><MessageSquare size={15}/><span>{row.unavailable?t('unavailable')+' · '+row.session_id.slice(0,8):row.name}</span></button>)}</div>
        <div className="project-actions toolbar wrap">
          {current&&<><button className="subtle-btn" type="button" disabled={saving} onClick={()=>{setTitle((current.name??'').slice(0,100)+' · '+t('copySuffix'));setModal('duplicate')}}>{t('copyProject')}</button>
          <button className="subtle-btn" type="button" disabled={saving} onClick={()=>setModal('archive')}>{t('moveToTrash')}</button></>}
          <button className="subtle-btn" type="button" onClick={()=>trash?setTrash(undefined):void showTrash()}>{t('projectTrash')}</button>
        </div>
        {trash&&<div className="project-trash">{trash.length?trash.map(row=><div key={row.session_id}><span>{row.name}</span>
          <button className="subtle-btn" type="button" onClick={()=>void restoreProject(row.session_id)}>{t('restore')}</button></div>):<p>{t('trashEmpty')}</p>}</div>}
        <div className="side-bottom"><button className={`nav-link ${mode==='settings'?'active':''}`} type="button" onClick={()=>switchMode('settings')}><Settings2 size={17}/>{t('settings')}</button></div>
      </nav>}
      <main className="main" aria-label={known(page.title)}>
        <div className="workspace-head"><div className="breadcrumbs">{t('studio')} <ChevronRight size={13}/> {label ? known(label.label) : t('settings')}</div>
          <div className="page-title"><div><h1>{known(page.title,true)}</h1><p>{known(page.description,true)}</p></div>
            <div className="toolbar">
              {showHistory && <button className="icon-btn active" type="button" onClick={()=>setShowHistory(false)} aria-label={t('closeVersionHistory')}><History size={18}/></button>}
              {!presentation&&!showHistory&&mode!=='settings'&&mode!=='experience'&&<button className="icon-btn" type="button" aria-label={t('showVersionHistory')} onClick={()=>setShowHistory(true)}><History size={18}/></button>}
              {!presentation&&!visibleRight&&mode!=='settings'&&mode!=='experience'&&<button className="button small-btn" type="button" onClick={()=>setRight(true)}><Activity size={16}/> {t('inspector')}</button>}
            </div>
          </div>
        </div>
        {(error || failure) && <div className="alert" role="alert"><CircleAlert size={18}/>{promptErrors[error] ? <span>{t(promptErrors[error])}</span> : <Diagnostic message={error || failure}/>}<button className="icon-btn" type="button" onClick={()=>{setError('');dismissFailure()}} aria-label={t('dismissError')}><X size={16}/></button></div>}
        {!settings || !current ? <div className="empty panel"><Activity size={29}/><strong>{settings ? t('loadingProject') : network}</strong>{!settings&&error&&<button className="button" type="button" onClick={()=>location.reload()}>{t('retry')}</button>}</div> : <>
          {showHistory&&!presentation&&mode!=='settings'&&mode!=='experience'&&<section className="panel history-panel"><div className="panel-head"><div className="head-label"><History size={17}/><div><h3>{display('versionHistory')}</h3><span>{content?.versions.length ?? 0} {t('recordedVersions')}</span></div></div>
            {mode!=='demos'&&<div className="toolbar"><button className="icon-btn" disabled={!!watchTurn||current.cursor<=0} type="button" onClick={()=>void action('/history/undo')} aria-label={t('undoVersion')}><Undo2 size={18}/></button>
              <button className="icon-btn" disabled={!!watchTurn||current.cursor>=current.lineage.length-1} type="button" onClick={()=>void action('/history/redo')} aria-label={t('redoVersion')}><Redo2 size={18}/></button></div>}</div>
            <div className="version-list">{[...(content?.versions ?? [])].reverse().map((row,i)=><div className="version-row" key={row.version_id}>
              <button className="subtle-btn" type="button" disabled={mode==='demos'&&!demo?.available_signals?.includes(row.signal_id)}
                onClick={()=>choose(mode==='demos' ? {url:sourceScope+'/signals/'+row.signal_id,title:`Saved version ${i+1}`,titleKey:'savedVersionNumber',titleIndex:i+1,candidate:row,source:'Saved Demo'} : versionRef(row,`Version ${(content?.versions.length ?? 0)-i}`,'versionNumber',(content?.versions.length ?? 0)-i))}>
                {row.source} · {number(row.properties?.duration_s)} {t('s')} {row.canonical_sha256.slice(0,8)}</button>
              {version?.version_id===row.version_id&&<StatusPill label={t('current')} status="pass"/>}
              {mode!=='demos'&&<button className="button small-btn" type="button" disabled={!!watchTurn||version?.version_id===row.version_id} onClick={()=>void restore(row)}>{t('restore')}</button>}
            </div>)}</div></section>}
          {mode==='agent'&&<>
            {!turn&&!current.turns.length ? <section className="agent-welcome panel">
              <div className="welcome-icon"><Sparkles size={25}/></div><h2>{display('whatShouldItFeelLike')}</h2>
              <p>{display('startWithASceneAVibrationPattern')}</p>
              <div className="suggestions">{prompts.map(item=><button className="suggestion" type="button" key={item.label}
                onClick={()=>{setMessage(item.prompt);textBox.current?.focus()}}><b>{known(item.label)}</b><span>{known(item.detail)}</span><ChevronRight size={15}/></button>)}</div>
            </section> : <section className="panel conversation">
              <div className="panel-head"><div className="head-label"><MessageSquare size={17}/><div><h3>{display('designConversation')}</h3><span>{current.turns.length} {t('recordedTurns')}</span></div></div>
                <div className="toolbar"><button className="icon-btn" type="button" disabled={!!watchTurn||current.cursor<=0} onClick={()=>void action('/history/undo')} aria-label={t('undo')}><Undo2 size={17}/></button>
                  <button className="icon-btn" type="button" disabled={!!watchTurn||current.cursor>=current.lineage.length-1} onClick={()=>void action('/history/redo')} aria-label={t('redo')}><Redo2 size={17}/></button></div></div>
              <div className="message-list" ref={messages}>{current.turns.filter(t=>t.turn_id!==turn?.turn_id).map(t=><button className="past-message" type="button" key={t.turn_id}
                onClick={()=>void readTurn(t.turn_id)}>
                <span>{t.user_message}</span><StatusPill status={t.status}/></button>)}
                {turn&&<div className="current-message"><p>{turn.user_message}</p><StatusPill status={turn.status}/></div>}
              </div>
              {turn&&<div className="conversation-detail"><Progress turn={turn} cancel={()=>void cancel('turn')}/>
                {turn.planner_source && <p className="helper">{turn.planner_fallback ? t('offlineRulePlannerFallback') :
                  known(({online_response:'Online planner response',fixture:'Offline Fixture',offline_rule:'Offline Rule Planner'})[turn.planner_source])}
                  {turn.planner_fallback && ` · ${turn.planner_fallback.detail}`}
                  {turn.provider?.returned_model && ` · ${turn.provider.returned_model}`}
                  {turn.provider?.reasoning_effort && ` · ${turn.provider.reasoning_effort}`}
                  {turn.provider?.returned_reasoning_effort && turn.provider.returned_reasoning_effort !== turn.provider.reasoning_effort &&
                    ` requested · ${turn.provider.returned_reasoning_effort} reported`}
                  {turn.provider?.usage && ` · ${turn.provider.usage.total_tokens} reported tokens`}</p>}
                {turn.planner_attempts && turn.planner_attempts.length > 1 && <p className="helper">{display('plannerRecovery')} {turn.planner_attempts.length} {display('attempts')} {turn.planner_attempts.map(row=>row.category ?? row.outcome).join(' / ')}
                </p>}
                {turn.error && settled(turn.status) && <p className="helper">
                  {turn.error.stage === 'planner' ? t('checkTheApiOrRerunThisTurn') :
                    t('reviewTheToolTraceAndAdjustThe')}
                </p>}
                <PlanReview turn={turn} execute={()=>void approve()} busy={saving}/>
                <AgentFeedback turn={turn} preference={settings.feedback_language}/><CorrectionPanel turn={turn}/><ToolTimeline turn={turn}/>
                {turn.generation?.map((row,i)=><Progress job={row} key={i}/>)}
                {settled(turn.status)&&<button className="subtle-btn" type="button" onClick={()=>void action(`/turns/${turn.turn_id}/rerun`)}>{t('rerunTurn')}</button>}</div>}
            </section>}
            {!!current.versions.length&&<div className="toolbar wrap">
              {['Make it slightly stronger.','Lower the strength.','Extend it to five seconds.','Add one tap.'].map(prompt=>
                <button key={prompt} type="button" className="button small-btn" disabled={!!watchTurn}
                  onClick={()=>{setMessage(prompt);textBox.current?.focus()}}>{known(prompt)}</button>)}
            </div>}
            <form className="composer panel" onSubmit={send}><label className="sr-only" htmlFor="design-message">{t('designMessage')}</label>
              <textarea id="design-message" ref={textBox} value={message} maxLength={512} onChange={e=>setMessage(e.target.value)}
                placeholder={t('describeAnEffectOrRefineTheSelected')} rows={2}
                onKeyDown={e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')e.currentTarget.form?.requestSubmit()}}/>
              <div className="composer-actions"><div className="toolbar wrap"><WavPicker label={t('attachAudio')} small onFile={file=>void uploadAgent(file)} disabled={!!watchTurn}/>
                {agentAudio&&<button className="subtle-btn" type="button" onClick={()=>setAgentAudio(undefined)}>{agentAudio.name}<X size={14}/></button>}
                <label><input type="checkbox" checked={reviewPlan} disabled={!!watchTurn} onChange={e=>setReviewPlan(e.target.checked)}/> {t('reviewBeforeExecution')}</label>
                <span className="keyboard-hint">{t('ctrlEnter')}</span></div>
                <button className="button primary" type="submit" disabled={!message.trim()||!!watchTurn||saving}><Send size={16}/> {t('send')}</button></div>
            </form>
            {version&&current.cursor>0&&<div className="toolbar wrap">
              <button className="button small-btn" type="button" aria-pressed={!!compare} onClick={()=>{
                const previous=current.versions.find(row=>row.version_id===current.lineage[current.cursor-1])
                if(previous)toggleCompare(versionRef(previous,'Previous version','previousVersion'))
              }}>{t('comparePrevious')}</button>
            </div>}
            {wave}
          </>}
          {(['text','audio'] as const).filter(kind=>visitedGeneration[kind]).map(kind=><div key={sid+kind} className="generation-workspace" hidden={mode!==kind}>
            <GenerationForm kind={kind} session={sid} settings={settings} job={jobs[kind]}
              jobIds={(current.jobs??[]).filter(row=>row.task===kind)} busy={!!watchJob&&watchJob.task!==kind&&!settled(jobs[watchJob.task]?.status)} submit={generate} load={id=>void loadJob(id)}
              attachment={audio} setAttachment={setAudio} report={alert} position={setPosition}
              alignedDuration={kind==='audio'&&audio ? Math.max(audio.preview.duration_s ?? 0,metrics?.duration_s ?? 0,compareMetrics?.duration_s ?? 0) : undefined}/>
          </div>)}
          {(mode==='text'||mode==='audio')&&<>
            <Progress job={job} cancel={()=>void cancel('job')}/>
            <CandidateCards rows={candidates} focus={signal} compare={compare} onFocus={choose} onCompare={toggleCompare}/>
            {wave}
          </>}
          {mode==='library'&&<><LibraryMode report={report} onSelect={asset=>choose({url:`/api/library/${asset.asset_id}/signal`,
            title:asset.name,source:assetSource(asset)})} onOpen={asset=>void assetInEditor(asset)}
            onSend={(asset,destination)=>{
              const ref={url:`/api/library/${asset.asset_id}/signal`,title:asset.name,source:assetSource(asset)}
              if(destination==='lab'){setLabBinding(ref);openLab()}
              else if(destination==='a'||destination==='b'){setPair(old=>destination==='a'?[ref,old[1]]:[old[0],ref]);report('Pinned '+destination.toUpperCase()+' · '+asset.name)}
              else void transferSignal(ref,destination)
            }}/>{signal&&wave}</>}
          {mode==='editor'&&<>
            <div className="toolbar wrap"><WavPicker label={t('importWaveform')} onFile={file=>void importEditor(file)}/>
              <button className="button" type="button" disabled={!!watchTurn||current.cursor<=0} onClick={()=>void action('/history/undo')}><Undo2 size={17}/> {t('undo')}</button>
              <button className="button" type="button" disabled={!!watchTurn||current.cursor>=current.lineage.length-1} onClick={()=>void action('/history/redo')}><Redo2 size={17}/> {t('redo')}</button>
              {current.cursor>0&&<button className="button" type="button" onClick={()=>{
                const prev=current.versions.find(v=>v.version_id===current.lineage[current.cursor-1])
                if(prev)toggleCompare(versionRef(prev,'Previous version','previousVersion'))
              }}>{t('comparePrevious')}</button>}
            </div>{wave}
            <EditorTools key={sid} session={current} metrics={metrics} selection={selection} selected={signal?.token}
              transferred={clipTransfer?.session===sid?clipTransfer.clip:undefined} consume={()=>setClipTransfer(undefined)}
              position={activeClip?.source_canonical_sha256===version?.canonical_sha256?desktop.playback.clip_position_s:undefined}
              onVersion={()=>{setFocus(undefined);refresh()}} report={report}/>
          </>}
          {mode==='demos'&&<>
            {demo?<><button className="subtle-btn" type="button" onClick={()=>{setDemo(undefined);setDemoId('');setDemoTurn(undefined);setFocus(undefined);setCompare(undefined)}}><ChevronLeft size={16}/> {t('allSavedDemos')}</button>
              <div className="demo-banner"><span className="source-tag">{t('savedDemo')}</span><h2>{demo.name}</h2><p>{demoTurn?.user_message}</p></div>
              {demoTurn && <AgentFeedback turn={demoTurn} preference={settings.feedback_language}/>}<CorrectionPanel turn={demoTurn}/>{demoTurn?.generation?.map((row,i)=><Progress job={row} key={i}/>)}
              {wave}{!signal&&<p className="helper">{display('thisWaveformIsAvailableInTheOriginal')}</p>}
              {demoTurn&&<ToolTimeline turn={demoTurn}/>}
            </>:<div className="demo-grid">{demos.map(item=><button className="panel demo-card" key={item.id} type="button"
              onClick={()=>void readDemo(item.id)} disabled={!item.available}><span className="source-tag">{t('savedDemo')} {item.id}</span>
              <h3>{item.name}</h3><span>{item.available?t('openRecordedSession'):t('sourceRunUnavailable')} <ChevronRight size={16}/></span></button>)}</div>}
          </>}
          {mode==='experience'&&<ExperienceLab inactive={audience} device={desktop} gain={gain} setGain={setGain} pinned={pinned} initialBinding={labBinding} pair={pair}
            view={labView} setView={setLabView} importWave={importLab} report={alert}/>}
          {mode==='settings'&&<DevicePanel device={desktop} gain={gain} setGain={setGain}/>}
          {signal&&signalMeta&&mode!=='experience'&&mode!=='settings'&&<div className="toolbar wrap studio-play-actions">
            <button className="button small-btn" type="button" disabled={!desktop.status.connected}
              onClick={()=>void desktop.play({source:handle(signal,signalMeta),recipe:{left_gain:1,right_gain:1,remove_dc:desktop.dc,master_gain:gain,sample_format:desktop.status.sample_format}})}>{t('playSelectedSignal')}</button>
            {mode==='audio'&&audio&&job?.request&&'attachment' in job.request&&job.request.attachment===audio.attachment&&signal.url.startsWith(scope+'/jobs/'+job.job_id+'/')&&
              <Together key={signal.url} device={desktop} url={scope+'/audio/'+audio.attachment} body={{source:handle(signal,signalMeta),recipe:{left_gain:1,right_gain:1,remove_dc:desktop.dc,master_gain:gain,sample_format:desktop.status.sample_format}}}/>}

            <button className="button small-btn" type="button" onClick={()=>openLab(true)}>{t('sendToExperienceLab')}</button>
            {mode!=='editor'&&<button className="button small-btn" type="button" disabled={!!watchTurn} onClick={()=>void transferSignal(signal,'clip')}>{t('timelineAddSignal')}</button>}
            {mode==='demos'&&<button className="button small-btn" type="button" onClick={()=>void transferSignal(signal,'editor')}>{t('openInEditor')}</button>}
            {mode!=='agent'&&<button className="button small-btn" type="button" disabled={!!watchTurn} onClick={()=>void transferSignal(signal,'agent')}>{t('continueWithAgent')}</button>}
            <button className="button small-btn" type="button" onClick={()=>{setPair([signal,pair[1]]);report('Pinned A · '+signal.title)}}>{t('pinAsA')}</button>
            <button className="button small-btn" type="button" onClick={()=>{setPair([pair[0],signal]);report('Pinned B · '+signal.title)}}>{t('pinAsB')}</button>
          </div>}
          {mode==='settings'&&<SettingsMode initial={settings} system={system} session={sid} signal={version?.signal_id}
            onSettings={setSettings} report={report}/>}
          {['agent','demos'].includes(mode)&&<CandidateCards rows={candidates} focus={signal} compare={compare} onFocus={choose} onCompare={toggleCompare}/>}
          {selectedIsCandidate&&mode!=='demos'&&<div className="toolbar wrap candidate-actions"><button className="button primary" type="button"
            disabled={!!watchTurn} onClick={()=>void useCandidate(false)}>{t('selectCandidate')}</button><button className="button" type="button"
            disabled={!!watchTurn} onClick={()=>void useCandidate(true)}><SlidersHorizontal size={16}/> {t('openInEditor')}</button></div>}
        </>}
      </main>
      {visibleRight&&<Inspector signal={signal} metrics={metrics} compare={compare} compareMetrics={compareMetrics} language={lang}
        onClose={()=>setRight(false)} onSave={signal&&(mode==='agent'||mode==='editor'||!!job)?save:undefined}
        onEdit={signal&&['agent','text','audio'].includes(mode) ? ()=>void useCandidate(true):undefined}/>}
    </div>
    <footer className="footer"><div><i className={network==='Connected'?'online':''}/>{network==='Connected'?t('localWorkspace'):known(network)}{watchJob&&mode!==watchJob.task&&<span>{t('generationInProgress')}</span>}</div>
      <div>{activeClip&&<span className="active-digest" title={activeClip.source_canonical_sha256}>{t('playing')} {activeClip.source_canonical_sha256.slice(0,10)} · </span>}{signalMeta?.canonical_sha256&&<span title={signalMeta.canonical_sha256}>SHA-256 {signalMeta.canonical_sha256.slice(0,10)} <span className="footer-dot">·</span></span>}
        {metrics ? `${number(metrics.duration_s)} s · 8 kHz mono` : t('canonicalWav8KhzMono')}</div></footer>
    {notice&&<div className="toast" role="status">{known(notice)}<button type="button" className="icon-btn" aria-label={t('dismissNotification')} onClick={()=>setNotice('')}><X size={16}/></button></div>}
    {modal&&<dialog open className="modal" aria-labelledby="modal-heading"><form className="form-body" onSubmit={dialogSubmit}>
      <div className="section-head"><h3 id="modal-heading">{t({rename:'renameProject',save:'saveToMyLibrary',duplicate:'copyProject',archive:'moveToTrash'}[modal] as 'renameProject'|'saveToMyLibrary'|'copyProject'|'moveToTrash')}</h3>
        <button type="button" className="icon-btn" aria-label={t('closeDialog')} onClick={()=>setModal(undefined)}><X size={17}/></button></div>
      {modal==='archive'?<p>{t('trashConfirmation',{name:current?.name??''})}</p>:<label className="field">{modal==='save'?t('assetName'):t('projectName')}<input autoFocus required maxLength={128} value={title} onChange={e=>setTitle(e.target.value)}/></label>}
      {error&&<div className="warning" role="alert"><Diagnostic message={error}/></div>}
      <div className="toolbar spread"><button className="button" type="button" onClick={()=>setModal(undefined)}>{t('cancel')}</button>
        <button className="button primary" disabled={saving} type="submit">{modal==='archive'?t('moveToTrash'):t('save')}</button></div></form></dialog>}
    <button className="scroll-marker" type="button" aria-label={t('backToTop')} onClick={()=>document.querySelector('.main')?.scrollTo({top:0,behavior:'smooth'})}><ChevronDown size={16}/></button>
  </div>
}

createRoot(document.getElementById('root')!).render(<LanguageProvider><App/></LanguageProvider>)
