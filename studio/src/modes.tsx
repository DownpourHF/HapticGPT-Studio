import {Diagnostic} from './i18n/diagnostics'
import {LanguageSelector,useI18n} from './i18n'
import { FormEvent, useEffect, useRef, useState } from 'react'
import { ArrowDownToLine, AudioLines, CirclePlus, Command, Database, FolderOpen, Layers3, Paperclip,
  Plus, Search, Settings2, Star, Trash2, Upload, Waves, X } from 'lucide-react'

import { api, Asset, assetSource, Attachment, AudioRequest, encoded, GenAction, Job, Metrics, nice, number, Preview, ProviderProbe,
  Session, Settings, settled, System, TextRequest } from './api'
import { DeviceControls } from './components'
import {RuntimePanel} from './runtime'
import {Timeline,type Segment} from './timeline'
import {useDraft} from './draft'
import { Spark, WaveChart } from './plots'
import {PromptInput, PromptRecord, usePromptDraft} from './prompt'

export function WavPicker({label, onFile, disabled, small}: { label:string; onFile:(file:File)=>void; disabled?:boolean; small?:boolean }) {
  const {t} = useI18n()
  const input = useRef<HTMLInputElement>(null)
  return <><input ref={input} hidden type="file" accept=".wav,audio/wav,audio/x-wav" aria-label={t('fileInput',{label})}
    disabled={disabled} onChange={event => {
      const file = event.target.files?.[0]
      event.target.value = ''
      if (file) onFile(file)
    }}/>
    <button className={`button ${small ? 'small-btn' : ''}`} type="button" disabled={disabled} onClick={() => input.current?.click()}>
      {small ? <Paperclip size={15}/> : <Upload size={16}/>} {label}
    </button></>
}

type Props = {session:string; settings:Settings; job?:Job; jobIds:{job_id:string}[]; submit:(body:TextRequest|AudioRequest)=>Promise<void>;
  load:(id:string)=>void; attachment?:Attachment; setAttachment:(value?:Attachment)=>void; report:(value:string)=>void;
  position:(value?:number)=>void; alignedDuration?:number }

export function GenerationForm({ kind, session, settings, job, jobIds, busy, submit, load, attachment, setAttachment, report, position, alignedDuration }:
  Props & {kind:'text'|'audio';busy?:boolean}) {
  const {t, display,known,language,saveSettings} = useI18n()
  const text = kind === 'text'
  const prompt = usePromptDraft(session)
  const posting = useRef(false)
  const [submitting,setSubmitting] = useState(false)
  const [duration, setDuration] = useState(settings.duration)
  const [backend, setBackend] = useState(settings.backend)
  const [mode, setMode] = useState<'fast'|'standard'>('fast')
  const [count, setCount] = useState(settings.count)
  const [seed, setSeed] = useState('')
  const [saved, setSaved] = useState('')
  const [generators, setGenerators] = useState(['s2h_model1','s2h_model2','s2h_envelope_200hz'])
  const [audioPos, setAudioPos] = useState<number>()
  const audio = useRef<HTMLAudioElement>(null)
  const [uploading, setUploading] = useState(false)
  const running = Boolean(job && !settled(job.status))
  const blocked = busy || running || uploading || submitting || prompt.preparing
  const canRun = !blocked && (text ? prompt.canGenerate : attachment && generators.length > 0)
  async function run(action: GenAction) {
    if (blocked || posting.current) return
    posting.current = true
    setSubmitting(true)
    try {
      if (action !== 'generate' && job?.request) {
        const previous = job.request
        await submit('text' in previous ? {...previous,action,reuse_job:job.job_id} : {...previous,action})
        return
      }
      const common = {mode, target:Math.max(1,count), seed:seed === '' ? undefined : +seed, action}
      if (text) {
        const input = await prompt.forGeneration()
        if (input) await submit({...common,...input,duration,backend})
      } else if (attachment) await submit({...common,attachment:attachment.attachment,generators})
    } finally {
      posting.current = false
      setSubmitting(false)
    }
  }
  async function attach(file?: File) {
    setUploading(true)
    try {
      const data = await api<Attachment>(`/api/sessions/${session}/${file ? 'audio' : 'audio-demo'}`, 'POST', file)
      setAttachment({...data, name:file?.name ?? 'Studio bass transients'})
      setAudioPos(undefined)
      position(undefined)
    } catch (error) {report((error as Error).message)} finally {setUploading(false)}
  }
  return <section className="panel generation-form">
    <div className="panel-head"><div className="head-label">{text ? <Command size={18}/> : <AudioLines size={18}/>}
      <div><h3>{text ? t('textGeneration') : t('audioSource')}</h3><span>{text ? t('promptInputNotice') : t('sound2hapLocalWavInput')}</span></div>
    </div></div>
    <form className="form-body" onSubmit={(event:FormEvent) => {event.preventDefault(); run('generate')}}>
      {text ? <PromptInput draft={prompt} locked={Boolean(running || busy || submitting)} /> :
        <><div className="toolbar wrap"><WavPicker label={t('uploadAudioWav')} onFile={file => void attach(file)} disabled={uploading || running}/>
          <button className="button" type="button" onClick={() => void attach()} disabled={uploading || running}><FolderOpen size={16}/> {t('useDemoAudio')}</button>
          {attachment && <button className="icon-btn" type="button" aria-label={t('removeAudioAttachment')} onClick={() => setAttachment(undefined)}><X size={17}/></button>}
        </div>
        {attachment && <div className="audio-track"><div className="section-head"><b>{known(attachment.name ?? '') || t('sourceAudio')}</b><span>{number(attachment.preview.duration_s)} s</span></div>
          <WaveChart tone="audio" preview={attachment.preview} duration={attachment.preview.duration_s ?? 1} timelineDuration={alignedDuration} position={audioPos} label={t('sourceAudioWaveform')}
            select={a => { if (audio.current) audio.current.currentTime = a }}/>
          <audio ref={audio} controls preload="metadata" src={`/api/sessions/${session}/audio/${attachment.attachment}`}
            onTimeUpdate={event => {const time = event.currentTarget.paused ? undefined : event.currentTarget.currentTime; setAudioPos(time); position(time)}}
            onPause={()=>{setAudioPos(undefined);position(undefined)}} onEnded={()=>{setAudioPos(undefined);position(undefined)}} aria-label={t('sourceAudioPlayback')}/>
          <small>{t('sourceAudioPlaybackTimelineAlignedToVibration')}</small></div>}
        <fieldset><legend>{t('generatorSelection')}</legend><div className="checkbox-row">
          {[['s2h_model1','Sound2Hap Model 1'],['s2h_model2','Sound2Hap Model 2'],['s2h_envelope_200hz','Envelope · 200 Hz']].map(([value,label]) =>
            <label key={value}><input type="checkbox" checked={generators.includes(value)} onChange={e =>
              setGenerators(e.target.checked ? [...generators,value] : generators.filter(g => g !== value))}/>{label}</label>)}</div></fieldset></>}
      <details className="disclosure generation-advanced"><summary><Settings2 size={16}/> {t('advancedGenerationSettings')}</summary>
      <div className="form-grid">
        <label className="field">{t('mode')}<select aria-label={t('mode')} value={mode} onChange={e => {const newMode = e.target.value as 'fast'|'standard'; setMode(newMode); setCount(newMode === 'fast' ? 1 : 3)}}>
          <option value="fast">{t('fast')}</option><option value="standard">{t('standard')}</option></select></label>
        {text && <><label className="field">{t('backend')}<select aria-label={t('backend')} value={backend} onChange={e => setBackend(e.target.value as Settings['backend'])}>
          <option value="auto">{t('auto')}</option><option value="cuda">CUDA · FP16</option><option value="cpu">CPU</option></select></label>
          <label className="field">{t('durationS')}<input type="number" min="1" max="5" step=".1" value={duration} onChange={e => setDuration(+e.target.value)}/></label></>}
        <label className="field">{t('candidatesAlt')}<input type="number" min="1" max="5" value={count} onChange={e => setCount(+e.target.value)}/></label>
        <label className="field">{t('seed')} <span className="muted">{t('optional')}</span><input type="number" min="0" max="4294967295" placeholder={t('default')} value={seed} onChange={e => setSeed(e.target.value)}/></label>
      </div></details>
      <div className="toolbar wrap"><button className="button primary" disabled={!canRun} type="submit"><Waves size={16}/> {t('generate')}</button>
        <button className="button" disabled={blocked || !job?.request} type="button" onClick={() => run('again')}>{t('generateAgain')}</button>
        <button className="button" disabled={blocked || !job?.request} type="button" onClick={() => run('variants')}>{t('newVariants')}</button></div>
      {jobIds.length > 0 && <div className="saved-result"><select aria-label={t('savedGenerationRequest')} value={saved || job?.job_id || ''}
        onChange={e => setSaved(e.target.value)}><option value="">{t('chooseSavedRequest')}</option>
        {[...jobIds].reverse().map(({job_id},i) => <option value={job_id} key={job_id}>{t('request')} {jobIds.length-i} · {job_id.slice(0,8)}</option>)}</select>
        <button className="button small-btn" disabled={!(saved || job?.job_id) || running} type="button" onClick={() => load(saved || job?.job_id || '')}>
          <ArrowDownToLine size={15}/> {t('loadSavedResult')}</button></div>}
      {text && job?.prompt_provenance && <PromptRecord record={job.prompt_provenance}/>}
    </form>
  </section>
}

export function LibraryMode({onSelect, onOpen, onSend, report}: {onSelect:(asset:Asset)=>void; onOpen:(asset:Asset)=>void;
  onSend:(asset:Asset,destination:'agent'|'clip'|'lab'|'a'|'b')=>void; report:(value:string)=>void}) {
  const {t, display,known,language,saveSettings} = useI18n()
  const [query, setQuery] = useState('')
  const [source, setSource] = useState('')
  const [category, setCategory] = useState('')
  const [max, setMax] = useState('')
  const [favorites, setFavorites] = useState(false)
  const [tag,setTag] = useState('')
  const [tags,setTags] = useState<string[]>([])
  const [sort,setSort] = useState('relevance')
  const [recent,setRecent] = useState<string[]>(()=>{
    try {const rows=JSON.parse(localStorage.getItem('hapticgpt.recent-assets')??'[]')
      return Array.isArray(rows)?rows.filter(value=>typeof value==='string').slice(0,24):[]}
    catch {return []}
  })
  const [items, setItems] = useState<Asset[]>([])
  const [editing, setEditing] = useState<Asset>()
  const [loading, setLoading] = useState(true)
  const [revision, setRevision] = useState(0)
  const [categories, setCategories] = useState<string[]>([])
  const [error, setError] = useState('')
  useEffect(() => {
    const abort = new AbortController()
    const timer = window.setTimeout(() => {
      setLoading(true)
      const params = new URLSearchParams()
      if (query.trim()) params.set('q',query.trim())
      if (source) params.set('source',source)
      if (category) params.set('category',category)
      if (max) params.set('max_s',max)
      if (favorites) params.set('favorites','true')
      if (tag) params.set('tag',tag)
      api<Asset[]>('/api/library?' + params, 'GET', undefined, abort.signal).then(result => {
        if(abort.signal.aborted)return
        setItems(result); setError('')
        if (!params.size) {
          setCategories([...new Set(result.map(asset => asset.category))].sort())
          setTags([...new Set(result.flatMap(asset=>asset.tags??[]))].sort())
        }
      }).catch(e => {if (!abort.signal.aborted) setError(e.message)})
        .finally(() => {if (!abort.signal.aborted) setLoading(false)})
    }, 140)
    return () => {clearTimeout(timer); abort.abort()}
  }, [query, source, category, max, favorites, tag, revision])
  const visible=[...items]
  if(sort==='name')visible.sort((a,b)=>a.name.localeCompare(b.name))
  if(sort==='duration')visible.sort((a,b)=>a.duration_s-b.duration_s)
  if(sort==='frequency')visible.sort((a,b)=>(a.dominant_hz??Infinity)-(b.dominant_hz??Infinity))
  if(sort==='recent')visible.sort((a,b)=>(recent.includes(a.asset_id)?recent.indexOf(a.asset_id):Infinity)-
    (recent.includes(b.asset_id)?recent.indexOf(b.asset_id):Infinity))
  function remember(asset:Asset){
    const next=[asset.asset_id,...recent.filter(id=>id!==asset.asset_id)].slice(0,24)
    setRecent(next)
    try {localStorage.setItem('hapticgpt.recent-assets',JSON.stringify(next))}catch {/* The current view still has recency. */}
  }
  const categoryKeys={notification:'libNotification',impact:'libImpact',motor:'libMotor',energy:'libEnergy',
    'sci-fi':'libSciFi',nature:'libNature',mechanical:'libMechanical',rhythm:'libRhythm',spatial:'libSpatial'} as const
  const categoryName=(value:string)=>value in categoryKeys?t(categoryKeys[value as keyof typeof categoryKeys]):known(nice(value))
  async function refresh(url:string, method:string, body?:unknown, label?:string) {
    try {const result = await api(url, method, body); setRevision(value => value+1); if (label) report(label); return result}
    catch(e) {report((e as Error).message)}
  }
  return <div className="library-mode">
    <div className="library-tools">
      <label className="searchbox"><Search size={18}/><input aria-label={t('searchLibrary')} placeholder={t('searchImpactsMotors')} value={query} onChange={e => setQuery(e.target.value)}/></label>
      <WavPicker label={t('importHapticWav')} onFile={file => void refresh('/api/library/import?name='+encoded(file.name.replace(/\.wav$/i,'')), 'POST', file, 'WAV imported')}/>
    </div>
    <div className="filter-row">
      <select aria-label={t('assetSource')} value={source} onChange={e => setSource(e.target.value)}><option value="">{t('allSources')}</option>
        <option value="built-in">{t('builtIn')}</option><option value="my-library">{t('myLibrary')}</option><option value="ai-generated">{t('aiGenerated')}</option><option value="hapticcap-audit">{t('hapticcapLocal')}</option></select>
      <select aria-label={t('assetCategory')} value={category} onChange={e => setCategory(e.target.value)}><option value="">{t('allCategories')}</option>
        {categories.map(value => <option key={value} value={value}>{categoryName(value)}</option>)}</select>
      <select aria-label={t('libTag')} value={tag} onChange={e=>setTag(e.target.value)}><option value="">{t('libAllTags')}</option>
        {tags.map(value=><option key={value}>{value}</option>)}</select>
      <select aria-label={t('libSort')} value={sort} onChange={e=>setSort(e.target.value)}>
        <option value="relevance">{t('libRelevance')}</option><option value="name">{t('name')}</option>
        <option value="duration">{t('duration')}</option><option value="frequency">{t('dominantAlt')}</option>
        <option value="recent">{t('recentlyUsed')}</option></select>
      <select aria-label={t('maximumDuration')} value={max} onChange={e => setMax(e.target.value)}><option value="">{t('anyDuration')}</option>
        {[.5,1,2,5,10].map(value => <option key={value} value={value}>≤ {value} s</option>)}</select>
      <button className={`button small-btn ${favorites?'active':''}`} type="button" aria-pressed={favorites} onClick={() => setFavorites(v=>!v)}><Star size={15}/> {t('favorites')}</button>
      <span className="muted result-count">{loading ? t('loading') : t('assetCount',{count:items.length})}</span>
    </div>
    {error ? <div className="empty small" role="alert"><Diagnostic message={error}/></div> : !items.length && !loading ? <div className="panel empty"><Database size={28}/><strong>{t('noMatchingAssets')}</strong>
      <span>{t('changeTheFiltersOrImportAHaptic')}</span></div> : <div className="asset-grid">
      {visible.map(asset => <article className="panel asset" data-testid={'asset-'+asset.asset_id} key={asset.asset_id}>
        <div className="asset-top"><span className="source-tag">{known(assetSource(asset))}</span>
          <button className={`icon-btn ${asset.favorite?'starred':''}`} aria-label={t('favoriteNamed',{name:asset.name})} aria-pressed={!!asset.favorite} type="button"
            onClick={() => void refresh(`/api/library/${asset.asset_id}/favorite`, 'POST')}><Star size={16}/></button></div>
        <button className="asset-focus" type="button" disabled={!asset.preview} onClick={() => {remember(asset);onSelect(asset)}}><h3>{asset.name}</h3><span>{categoryName(asset.category)}</span>
          {asset.preview?<Spark preview={asset.preview}/>:<span>{t('libMetadataOnly')}</span>}
          <span className="asset-metrics">{number(asset.duration_s)} s <span>·</span> {number(asset.dominant_hz,1)} Hz
            <span>·</span> RMS {number(asset.rms_relative,3)}</span></button>
        <div className="asset-actions">
          <button className="subtle-btn" disabled={!asset.preview||asset.source === 'hapticcap-audit'} type="button" onClick={() => {remember(asset);onOpen(asset)}}><Plus size={15}/> {t('useInEditor')}</button>
          <details className="asset-send"><summary>{t('libActions')}</summary><div className="toolbar wrap">
            {(['agent','clip','lab','a','b'] as const).map((key,i)=><button key={key} type="button" className="button small-btn"
              disabled={!asset.preview||asset.source==='hapticcap-audit'} onClick={()=>{remember(asset);onSend(asset,key)}}>
              {t((['continueWithAgent','timelineAddSignal','customExperience','pinAsA','pinAsB'] as const)[i])}</button>)}
            <small>{asset.license ?? t('unavailable')}</small>
          </div></details>
          {asset.source === 'my-library' && <button className="icon-btn" aria-label={t('editNamed',{name:asset.name})} type="button" onClick={async () => {
            try {setEditing(await api<Asset>(`/api/library/${asset.asset_id}`))} catch(e) {report((e as Error).message)}
          }}><Settings2 size={16}/></button>}
        </div>
      </article>)}</div>}
    {editing && <dialog open className="modal" aria-label={t('editLibraryAsset')}><form className="form-body" onSubmit={async e => {
      e.preventDefault()
      const body = {name:editing.name, category:editing.category, description:editing.description ?? '', tags:editing.tags ?? []}
      if (await refresh(`/api/library/${editing.asset_id}`,'PATCH',body,'Asset updated')) setEditing(undefined)
    }}><div className="section-head"><h3>{display('editLibraryAsset')}</h3><button className="icon-btn" aria-label={t('closeAssetEditor')} type="button" onClick={() => setEditing(undefined)}><X size={18}/></button></div>
      <label className="field">{t('name')}<input required maxLength={128} value={editing.name} onChange={e=>setEditing({...editing,name:e.target.value})}/></label>
      <label className="field">{t('category')}<select value={editing.category} onChange={e=>setEditing({...editing,category:e.target.value})}>
        {[...new Set(['custom',editing.category,...categories])].map(value => <option key={value} value={value}>{categoryName(value)}</option>)}</select></label>
      <label className="field">{t('description')}<textarea maxLength={512} value={editing.description ?? ''} onChange={e=>setEditing({...editing,description:e.target.value})}/></label>
      <label className="field">{t('tagsCommaSeparated')}<input defaultValue={(editing.tags ?? []).join(', ')} onChange={e=>setEditing({...editing,tags:e.target.value.split(',').map(t=>t.trim()).filter(Boolean)})}/></label>
      <div className="toolbar spread"><button className="button danger" type="button" onClick={async () => {
        if (window.confirm(t('deleteAssetConfirm',{name:editing.name})) && await refresh(`/api/library/${editing.asset_id}`,'DELETE',undefined,'Asset deleted')) setEditing(undefined)
      }}><Trash2 size={15}/> {t('deleteAsset')}</button><button className="button primary" type="submit">{t('saveChanges')}</button></div>
    </form></dialog>}
  </div>
}

type Values = Record<string,number|string>
const editOptions:Record<string,{name:string; fields:[string,string,number,number,number,number][]}> = {
  gain:{name:'Gain',fields:[['gain','Gain multiplier',.75,-8,8,.01]]},
  fade_in:{name:'Fade in',fields:[['seconds','Fade seconds',.1,.001,10,.001]]},
  fade_out:{name:'Fade out',fields:[['seconds','Fade seconds',.15,.001,10,.001]]},
  crop:{name:'Crop',fields:[['start_s','Start (s)',0,0,10,.001],['end_s','End (s)',1,.001,10,.001]]},
  adjust_duration:{name:'Duration (pad or crop)',fields:[['seconds','Duration (s)',3,.001,10,.001]]},
  repeat:{name:'Repeat',fields:[['count','Count',2,1,16,1],['gap_s','Gap (s)',0,0,10,.001]]},
  loop:{name:'Loop to duration',fields:[['seconds','Duration (s)',4,.001,10,.001]]},
  filter:{name:'Filter',fields:[['cutoff_hz','Cutoff (Hz)',160,1,3999,1],['order','Order',4,1,8,1]]},
  envelope:{name:'Envelope',fields:[['start','Start gain',0,0,8,.01],['middle','Midpoint gain',1,0,8,.01],['end','End gain',0,0,8,.01]]},
  adjust_frequency:{name:'Standard recipe frequency',fields:[['frequency_hz','Start frequency (Hz)',120,1,3000,1],['end_hz','End frequency (Hz)',180,1,3000,1]]},
}
type EditBody = {base?:string; preview:boolean; steps:{type:string; inputs:string[]; parameters:Record<string,unknown>}[]}

export function EditorTools({ session, metrics, selection, onVersion, report, selected, transferred, consume, position }:
  {session:Session; metrics?:Metrics; selection?:[number,number]; onVersion:()=>void; report:(value:string)=>void;
    selected?:string; transferred?:Segment; consume:()=>void; position?:number}) {
  const {t, display,known,language,saveSettings} = useI18n()
  const base = session.selected_version?.signal_id
  const [tool,setTool] = useState('gain')
  const [values,setValues] = useState<Values>({})
  const [filter,setFilter] = useState('lowpass')
  const [asset,setAsset] = useState('')
  const [standard,setStandard] = useState<Asset[]>([])
  const key='hapticgpt.timeline.'+session.session_id
  const {draft,update:updateDraft,undo,redo,canUndo,canRedo}=useDraft(key)
  const {segments,combine,active,snap,zoom}=draft
  const setActive=(active:number)=>updateDraft(old=>({...old,active}),false)
  const [preview,setPreview] = useState<{properties:Metrics;waveform:Preview;canonical_sha256:string;request:string}>()
  const [busy,setBusy] = useState(false)
  const requestLock=useRef(false)
  const mounted=useRef(true)
  const editSignal=selected??base
  const request=JSON.stringify([session.selected_version?.version_id,editSignal,segments,combine,tool,values,filter,asset,selection])
  const shownPreview=preview?.request===request?preview:undefined
  const missing=segments.filter(row=>!session.signals[row.token])
  useEffect(()=>{
    mounted.current=true
    return()=>{mounted.current=false}
  },[])
  useEffect(()=>{
    if(!transferred)return
    consume()
    if(segments.length<7)updateDraft(old=>({...old,active:old.segments.length,segments:[...old.segments,transferred]}))
    else report('Composition is limited to seven segments.')
  },[transferred])
  useEffect(() => {
    if (tool !== 'adjust_frequency') return
    const abort=new AbortController()
    api<Asset[]>('/api/library?source=built-in','GET',undefined,abort.signal).then(setStandard)
      .catch(e=>{if(!abort.signal.aborted)report(e.message)})
    return()=>abort.abort()
  }, [tool,report])
  function fields() {
    if (tool === 'crop' && selection && !Object.keys(values).length) return {start_s:selection[0],end_s:selection[1]}
    return Object.fromEntries(editOptions[tool].fields.map(([name,,defaultValue])=>[name,values[name] ?? defaultValue])) as Values
  }
  async function apply(previewOnly:boolean, timeline=false) {
    if(requestLock.current||timeline&&missing.length)return
    requestLock.current=true
    setBusy(true)
    try {
      const steps:EditBody['steps'] = []
      if (timeline) {
        const refs = segments.map((segment,index) => {
          let previous = segment.token
          if (segment.trim!==undefined) {
            const start_s=segment.trim,end_s=start_s+segment.duration
            if(!sources[index]||end_s>sources[index]!+1e-8||end_s<=start_s)throw new Error(t('trimOutsideSource'))
            previous='step-'+steps.length
            steps.push({type:'crop',inputs:[segment.token],parameters:{start_s,end_s}})
          } else if (segment.duration) {
            previous = 'step-'+steps.length
            steps.push({type:'adjust_duration',inputs:[segment.token],parameters:{seconds:segment.duration}})
          }
          if (combine === 'concatenate' && segment.gain !== 1) {
            steps.push({type:'gain',inputs:[previous],parameters:{gain:segment.gain}})
            previous = 'step-'+(steps.length-1)
          }
          if (index >= 7) throw new Error('Use up to seven segments in a composition.')
          return previous
        })
        steps.push({type:combine,inputs:refs,parameters:combine === 'timeline' ? {
          offsets_s:segments.map(s=>s.offset),gains:segments.map(s=>s.gain),
        } : {}})
      } else {
        const params:Record<string,unknown> = fields()
        if (tool === 'filter') params.mode = filter
        if (tool === 'envelope') {
          params.points = [[0,params.start],[.5,params.middle],[1,params.end]]
          for (const key of ['start','middle','end']) delete params[key]
        }
        if (tool === 'adjust_frequency') params.asset_id = asset
        steps.push({type:tool,inputs:editSignal && tool !== 'adjust_frequency' ? [editSignal] : [],parameters:params})
      }
      const result = await api<Omit<NonNullable<typeof preview>,'request'>>(`/api/sessions/${session.session_id}/dsp`, 'POST',
        {base:base ?? null,base_version:session.selected_version?.version_id,preview:previewOnly,steps})
      if(!mounted.current)return
      if (previewOnly) setPreview({...result,request})
      else {setPreview(undefined);onVersion();report('DSP version applied')}
    } catch(e) {if(mounted.current)report((e as Error).message)}
    finally {requestLock.current=false;if(mounted.current)setBusy(false)}
  }
  const signalNames = Object.entries(session.signals)
  const sources=segments.map(s=>session.signals[s.token]?.duration_s ??
    session.versions.find(v=>v.signal_id===s.token)?.properties?.duration_s)
  const lengths=segments.map((s,i)=>s.duration || sources[i] || 1)
  function update(i:number,patch:Partial<Segment>){updateDraft(old=>({...old,segments:old.segments.map((s,k)=>k===i?{...s,...patch}:s)}))}
  function reorder(i:number,j:number){
    if(j<0||j>=segments.length)return
    const next=[...segments]
    ;[next[i],next[j]]=[next[j],next[i]]
    updateDraft(old=>({...old,segments:next,active:j}))
  }
  return <>
    <section className="panel">
      <div className="panel-head"><div className="head-label"><Settings2 size={17}/><div><h3>{display('dspControls')}</h3><span>{t('eachAppliedOperationCreatesAVersion')}</span></div></div></div>
      <form className="form-body" onSubmit={event => {event.preventDefault();void apply(false)}}>
        <div className="form-grid"><label className="field">{t('operation')}<select value={tool} onChange={e=>{setTool(e.target.value);setValues({});setPreview(undefined)}}>
          {Object.entries(editOptions).map(([key,v])=><option key={key} value={key}>{known(v.name)}</option>)}</select></label>
          {tool === 'filter' && <label className="field">{t('filterType')}<select value={filter} onChange={e=>setFilter(e.target.value)}>
            <option value="lowpass">{t('lowPass')}</option><option value="highpass">{t('highPass')}</option></select></label>}
          {tool === 'adjust_frequency' && <label className="field">{t('standardRecipe')}<select required value={asset} onChange={e=>setAsset(e.target.value)}>
            <option value="">{t('chooseRecipe')}</option>{standard.map(a=><option key={a.asset_id} value={a.asset_id}>{a.name}</option>)}</select></label>}
          {editOptions[tool].fields.map(([key,label,initial,min,max,step])=><label className="field" key={key}>{known(label)}
            <input type="number" min={min} max={max} step="any" value={fields()[key] ?? initial} onChange={e=>setValues({...fields(),[key]:+e.target.value})}
              data-step={step}/></label>)}</div>
        {tool === 'gain' && <input type="range" min="0" max="2" step=".01" aria-label={t('gainMultiplierSlider')} value={Number(fields().gain)} onChange={e=>setValues({gain:+e.target.value})}/>}
        {tool === 'crop' && selection && <button className="subtle-btn" type="button" onClick={()=>setValues({start_s:selection[0],end_s:selection[1]})}>{t('useWaveformSelection')}</button>}
        <p className="helper">{tool === 'adjust_frequency' ? t('rendersANewSignalFromAStandard') :
          tool === 'adjust_duration' ? t('padsWithSilenceOrCropsSamplesComplex') :
          tool === 'gain' && metrics?.peak_relative ? t('gainLimit',{limit:number(1/metrics.peak_relative,3)}) : ''}</p>
        <div className="toolbar"><button className="button" type="button" disabled={busy || (!editSignal && tool!=='adjust_frequency')} onClick={()=>void apply(true)}>{t('preview')}</button>
          <button className="button primary" type="submit" disabled={busy || (!editSignal && tool!=='adjust_frequency')}>{t('applyDsp')}</button></div>
      </form>
    </section>
    {shownPreview && <section className="panel"><div className="panel-head"><h3>{display('dspPreview')}</h3></div><WaveChart preview={shownPreview.waveform} duration={shownPreview.properties.duration_s}/>
      <div className="panel-foot" data-testid="dsp-preview-id" title={shownPreview.canonical_sha256}>{number(shownPreview.properties.duration_s)} {t('sPeak')} {number(shownPreview.properties.peak_relative,3)} · {number(shownPreview.properties.dominant_hz,1)} Hz</div></section>}
    <section className="panel">
      <div className="panel-head"><div className="head-label"><Layers3 size={17}/><div><h3>{display('compositionTimeline')}</h3><span>{t('boundToStoredProjectSignals')}</span></div></div>
        <button className="button small-btn" disabled={busy||!editSignal||segments.length>=7} type="button"
          onClick={()=>{if(editSignal)updateDraft(old=>({...old,active:old.segments.length,segments:[...old.segments,{token:editSignal,offset:0,duration:0,gain:1}]}))}}><CirclePlus size={15}/> {t('addSegment')}</button>
      </div>
      <div className="form-body">
        <div className="toolbar wrap">
          <button className="button small-btn" type="button" disabled={busy||!canUndo} onClick={undo}>{t('undoDraft')}</button>
          <button className="button small-btn" type="button" disabled={busy||!canRedo} onClick={redo}>{t('redoDraft')}</button>
          <label>{t('timelineZoom')} <select value={zoom} onChange={e=>updateDraft(old=>({...old,zoom:+e.target.value}),false)}>
            {[1,2,4].map(value=><option key={value} value={value}>{value}×</option>)}</select></label>
        </div>
        {!!missing.length&&<p className="alert" role="alert">{t('draftMissingSignals')}</p>}
        {!segments.length ? <div className="empty small"><span>{t('addTheSelectedSignalThenChooseA')}</span></div> : <>
          <label className="field">{t('compositionMode')}<select disabled={busy} value={combine} onChange={e=>updateDraft(old=>({...old,combine:e.target.value as typeof combine}))}>
            <option value="timeline">{t('mixAtOffsets')}</option><option value="concatenate">{t('concatenateInOrder')}</option></select></label>
          <label><input type="checkbox" disabled={busy} checked={snap} onChange={e=>updateDraft(old=>({...old,snap:e.target.checked}))}/> {t('timelineSnap')}</label>
          <Timeline segments={segments} sources={sources} lengths={lengths} active={active} choose={setActive} edit={update}
            scope={'/api/sessions/'+session.session_id} sequence={combine==='concatenate'} snap={snap} zoom={zoom} busy={busy} position={position}/>
          {segments.map((seg,i)=><div className={'segment-row'+(active===i?' segment-active':'')} key={i}><label className="field">{t('source')} {i+1}
            <select disabled={busy} value={seg.token} onChange={e=>update(i,{token:e.target.value,label:undefined,trim:undefined,duration:0})}>
              {!session.signals[seg.token]&&<option value={seg.token}>{t('unavailable')} · {seg.token.slice(0,8)}</option>}
              {signalNames.map(([token,row])=><option key={token} value={token}>{row.source} · {token.slice(0,6)}</option>)}</select></label>
            {(['offset','duration','gain'] as const).map(field=><label className="field" key={field}>{known(nice(field))}{field === 'duration' && (seg.trim===undefined?t('0Original'):t('croppedDuration'))}
              <input disabled={busy||field==='offset'&&combine==='concatenate'} type="number" min={field==='gain'?-8:0} max={field==='gain'?8:10}
                step="any" value={seg[field]} onChange={e=>update(i,{[field]:+e.target.value})}/></label>)}
            {seg.trim!==undefined&&<label className="field">{t('sourceStart')}<input type="number" min="0" step="any" max={sources[i]}
              value={seg.trim} disabled={busy} onChange={e=>update(i,{trim:+e.target.value})}/></label>}
            <div className="toolbar wrap">
              {seg.trim!==undefined&&<button type="button" className="button small-btn" disabled={busy}
                onClick={()=>update(i,{trim:undefined,duration:0})}>{t('resetTrim')}</button>}
              <button type="button" className="button small-btn" disabled={busy||segments.length>=7}
                onClick={()=>updateDraft(old=>({...old,segments:[...segments.slice(0,i+1),{...seg},...segments.slice(i+1)],active:i+1}))}>{t('timelineDuplicate')}</button>
              <button type="button" className="button small-btn" disabled={busy||i===0} onClick={()=>reorder(i,i-1)}>{t('timelineEarlier')}</button>
              <button type="button" className="button small-btn" disabled={busy||i===segments.length-1} onClick={()=>reorder(i,i+1)}>{t('timelineLater')}</button>
              <button type="button" className="icon-btn" disabled={busy} aria-label={t('removeSegment',{index:i+1})}
                onClick={()=>updateDraft(old=>({...old,segments:segments.filter((_,k)=>k!==i),active:Math.max(0,i-1)}))}><X size={17}/></button>
            </div></div>)}
          <div className="toolbar"><button className="button" type="button" disabled={busy||!!missing.length} onClick={()=>void apply(true,true)}>{t('previewMix')}</button>
            <button className="button primary" type="button" disabled={busy||!!missing.length} onClick={()=>void apply(false,true)}>{t('renderComposition')}</button></div>
        </>}
      </div>
    </section>
  </>
}

export function SettingsMode({initial, system, session, signal, onSettings, report}: {initial:Settings;system?:System;session:string;signal?:string;
  onSettings:(value:Settings)=>void;report:(text:string)=>void}) {
  const {t, display,known,language,saveSettings} = useI18n()
  const [draft,setDraft] = useState(initial)
  const [busy,setBusy] = useState(false)
  const [result,setResult] = useState('')
  const [probe,setProbe] = useState<ProviderProbe>()
  const provider = system?.provider
  const preset = provider?.profiles[draft.model_profile]
  const update = <K extends keyof Settings>(key:K,value:Settings[K]) => setDraft({...draft,[key]:value})
  async function save(test=false) {
    setBusy(true)
    try {
      const next = await saveSettings(draft)
      onSettings(next)
      setProbe(undefined)
      if (test) {
        setResult('')
        setProbe(await api<ProviderProbe>('/api/provider/test','POST'))
      } else report('Studio settings saved')
    } catch(e) {setResult((e as Error).message)}
    finally {setBusy(false)}
  }
  return <div className="settings-layout">
    <RuntimePanel draft={draft} update={update} save={save} saving={busy}/>
    <section className="settings-card"><h3><Command size={18}/> {display('plannerProvider')}</h3>
      <div className="form-grid"><label className="field">{t('provider')}<select aria-label={t('plannerProvider')} value={draft.provider} onChange={e=>update('provider',e.target.value as Settings['provider'])}>
        <option value="rule">{t('offlineRulePlanner')}</option><option value="fixture">{t('offlineFixture90Hz')}</option>
        <option value="openai">{t('openaiCompatibleApi')}</option></select></label>
        <label className="field">{t('modelProfile')}<select aria-label={t('modelProfile')} value={draft.model_profile}
          onChange={e=>update('model_profile',e.target.value as Settings['model_profile'])}>
          <option value="fast">{t('fast')}</option><option value="balanced">{t('balanced')}</option>
          <option value="advanced">{t('advanced')}</option><option value="deep">{t('deepReasoning')}</option>
          <option value="custom">{t('custom')}</option></select></label></div>
      {draft.model_profile === 'custom' ? <div className="form-grid">
        <label className="field">{t('customModelId')}<input value={draft.model} placeholder={t('enterTheProviderModelId')}
          onChange={e=>update('model',e.target.value)}/></label>
        <label className="field">{t('reasoningEffort')}<select aria-label={t('reasoningEffort')} value={draft.reasoning_effort}
          onChange={e=>update('reasoning_effort',e.target.value as Settings['reasoning_effort'])}>
          <option value="none">{t('modelDefault')}</option><option value="low">{t('low')}</option>
          <option value="medium">{t('medium')}</option><option value="high">{t('high')}</option></select></label>
      </div> : preset && <div className="data-row"><span>{t('modelAndReasoningEffort')}</span><b>{preset.model} · {preset.effort}</b></div>}
      <label className="field">{t('apiEndpoint')}<input value={provider?.endpoint ?? 'https://api.openai.com/v1'} readOnly/></label>
      <p className="helper">{display('protocol')} {provider?.api === 'chat_completions' ? t('chatCompletions') : t('responses')}{display('configureTheProjectEnvAndRestartStudio')}</p>
      {draft.provider === 'fixture' && <p className="helper">{display('fixtureInputCreateADspToneAt')}</p>}
      <div className="checkbox-row"><label><input type="checkbox" checked={draft.planner_fallback}
        onChange={e=>update('planner_fallback',e.target.checked)}/> {t('useOfflineRulesIfTheOnlinePlanner')}</label></div>
      <div className="data-row"><span>{t('apiConfiguration')}</span><b>{provider?.key_configured ? t('keyConfigured') : t('apiUnavailableKeyMissing')}</b></div>
      <div className="toolbar"><button className="button" type="button" disabled={busy} onClick={()=>void save(true)}>
        {busy ? t('working') : t('saveTestConnection')}</button></div>
      {result && <div className="warning" role="status"><Diagnostic message={result}/></div>}
      {(probe ?? provider?.connection_test) && (() => {
        const receipt = (probe ?? provider?.connection_test)!
        return <div role="status"><p>{nice(receipt.status)} · {receipt.requests} {display('requests')} {receipt.usage && ` · ${receipt.usage.total_tokens} reported tokens`}</p>
          {receipt.detail && <p className="helper">{receipt.detail}</p>}
          {receipt.steps?.map(step => <div className="data-row" key={step.name}>
            <span>{nice(step.name)}</span><b>{nice(step.status)} · {number(step.elapsed_s,2)} s</b>
            {step.returned_reasoning_effort && step.reasoning_effort !== step.returned_reasoning_effort &&
              <small>{step.reasoning_effort ?? t('default')} {t('requested')} {step.returned_reasoning_effort} {t('reported')}</small>}
            {step.detail && <small>{step.detail}</small>}</div>)}</div>
      })()}
    </section>
    <section className="settings-card"><h3><Waves size={18}/> {display('generationDefaults')}</h3>
      <div className="form-grid"><label className="field">{t('backend')}<select value={draft.backend} onChange={e=>update('backend',e.target.value as Settings['backend'])}>
        <option value="auto">{t('auto')}</option><option value="cuda">{t('cuda')}</option><option value="cpu">CPU</option></select></label>
        <label className="field">{t('candidatesAlt')}<input type="number" min={1} max={5} value={draft.count} onChange={e=>update('count',+e.target.value)}/></label>
        <label className="field">{t('durationS')}<input type="number" min={1} max={5} step=".1" value={draft.duration} onChange={e=>update('duration',+e.target.value)}/></label></div>
      <div className="checkbox-row"><label><input type="checkbox" checked={draft.fallback} onChange={e=>update('fallback',e.target.checked)}/> {t('cpuFallbackAlt')}</label>
        <label><input type="checkbox" checked={draft.cache} onChange={e=>update('cache',e.target.checked)}/> {t('useGenerationCache')}</label></div>
    </section>
    <section className="settings-card"><h3><Settings2 size={18}/> {display('workspaceAppearance')}</h3><div className="data-row"><span>{t('localWorkspace')}</span><b>{system?.workspace}</b></div>
      <div className="form-grid"><label className="field">{t('language')}<LanguageSelector location="settings"/></label>
        <label className="field">{t('feedbackLanguage')}<select data-testid="feedback-language" value={draft.feedback_language ?? 'follow'}
          onChange={e=>update('feedback_language',e.target.value as Settings['feedback_language'])}>
          <option value="follow">{t('followInterface')}</option><option value="en">English</option>
          <option value="zh">简体中文</option><option value="bilingual">Bilingual / 双语</option>
        </select></label>
        <label className="field">{t('theme')}<select value={draft.theme} onChange={e=>update('theme',e.target.value as Settings['theme'])}>
          <option value="graphite">{t('graphite')}</option><option value="deep">{t('deepContrast')}</option></select></label></div>
      <button className="button primary" type="button" disabled={busy} onClick={()=>void save()}>{t('saveSettings')}</button></section>
    <DeviceControls session={session} signal={signal} report={report}/>
  </div>
}
