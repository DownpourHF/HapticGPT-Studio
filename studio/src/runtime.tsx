import {useEffect,useState} from 'react'
import {Cpu,RefreshCw} from 'lucide-react'
import {api,nice,number,type Settings,type Worker} from './api'
import {Hardware} from './components'
import {useI18n} from './i18n'
import {Diagnostic} from './i18n/diagnostics'

type Task='text'|'audio'|'reward'
type Timing={preload_s:number;load_s?:number}
type RuntimeStatus={
  policy:{mode:Settings['performance_mode'];idle_seconds:number};
  last_eviction?:{workers:string[];reason:string};
  cpu:string;cpu_threads:number;workers:Record<string,Worker>;
  resources:{total_bytes:number;available_bytes:number;host_rss_bytes:number;tree_rss_bytes:number;worker_rss_bytes:Record<string,number>};
  gpu_memory:{index:string;name:string;total_mib:number;free_mib:number;used_mib:number}[]|null;
  warmup?:{task:Task;status:string;backend:string;detail?:string;elapsed_s?:number};
  active?:{task:Task;stage:string;backend:string;precision:string;candidate_count:number;elapsed_s:number};
  latest?:{task:string;backend:string;precision:string;status:string;generation_source?:string;
    queue_s:number;elapsed_s:number;generation?:Record<string,number>;analysis_s?:number;scoring_s?:number;
    model_instance?:Timing;reward_instance?:Timing;
    resource_usage?:{gpu_peak_allocated_bytes?:number;gpu_peak_reserved_bytes?:number}};
  cache:Record<string,{entries:number;payload_bytes:number}>;
}
const modeLabels={economy:'runtimeEconomy',balanced:'runtimeBalanced',performance:'runtimePerformance'} as const
const families={text:'HapticGen',audio:'Sound2Hap',reward:'Reward'}
const asGiB=(bytes:number|undefined)=>bytes==null?'—':number(bytes/1024**3)+' GiB'

export function RuntimePanel({draft,update,save,saving}:{draft:Settings;update:<K extends keyof Settings>(key:K,value:Settings[K])=>void;
  save:()=>Promise<void>;saving:boolean}){
  const {t,display,known}=useI18n()
  const [data,setData]=useState<RuntimeStatus>()
  const [revision,refresh]=useState(0)
  const [error,setError]=useState('')
  const [notice,setNotice]=useState<'runtimeReleaseBusy'|'runtimeReleased'|'runtimeNoIdle'>()
  const [action,setAction]=useState(false)
  const warm=data?.warmup
  const busy=warm?.status==='loading'||warm?.status==='queued'
  useEffect(()=>{
    const abort=new AbortController()
    let timer:number
    async function poll(){
      try{
        const status=await api<RuntimeStatus>('/api/models/runtime','GET',undefined,abort.signal)
        if(!abort.signal.aborted)setData(status)
      }catch(e){if(!abort.signal.aborted)setError((e as Error).message)}
      if(!abort.signal.aborted)timer=window.setTimeout(poll,5000)
    }
    void poll()
    return()=>{abort.abort();clearTimeout(timer)}
  },[revision])
  async function command(task?:Task){
    setAction(true);setNotice(undefined);setError('')
    try{
      if(task)await api('/api/models/warmup','POST',{task,backend:draft.backend})
      else{
        const result=await api<{busy:boolean;released:string[]}>('/api/models/release','POST')
        setNotice(result.busy?'runtimeReleaseBusy':result.released.length?'runtimeReleased':'runtimeNoIdle')
      }
      refresh(i=>i+1)
    }catch(e){setError((e as Error).message)}
    finally{setAction(false)}
  }
  const recent=data?.latest
  const timingRows=[
    ['runtimeQueueSeconds',recent?.queue_s],['runtimeElapsedSeconds',recent?.elapsed_s],
    ['runtimeWorkerLoad',recent?.model_instance?.preload_s],['runtimeRewardLoad',recent?.reward_instance?.preload_s],
    ['runtimeInference',recent?.generation?.generation_s??recent?.generation?.generator_compute],
    ['runtimeTextEncoding',recent?.generation?.text_encode_s],['runtimeCodecDecoding',recent?.generation?.codec_decode_s],
    ['runtimeScoring',recent?.scoring_s],['runtimeAnalysis',recent?.analysis_s],
  ] as const
  return <section className="settings-card runtime-settings" aria-label={t('runtimeHeading')}>
    <div className="section-head"><h3><Cpu size={18}/> {display('runtimeHeading')}</h3>
      <button className="button small-btn" type="button" onClick={()=>{setError('');refresh(i=>i+1)}}><RefreshCw size={15}/> {t('runtimeRefresh')}</button></div>
    <div className="form-grid">
      <label className="field">{t('runtimeMode')}<select value={draft.performance_mode??'economy'} onChange={e=>update('performance_mode',e.target.value as Settings['performance_mode'])}>
        {Object.entries(modeLabels).map(([mode,label])=><option key={mode} value={mode}>{t(label)}</option>)}</select></label>
      <label className="field">{t('runtimeIdleSeconds')}<input type="number" min={1} max={3600} step={1}
        placeholder={t('default')} value={draft.model_idle_seconds??''}
        onChange={e=>update('model_idle_seconds',e.target.value===''?null:Number(e.target.value))}/></label>
      <label className="field">{t('startupWarmup')}<select value={draft.preload} onChange={e=>update('preload',e.target.value as Settings['preload'])}>
        <option value="off">{t('off')}</option><option value="text">HapticGen</option><option value="audio">Sound2Hap</option></select></label>
    </div>
    <div className="checkbox-row">
      {(['keep_cuda','keep_audio','keep_reward','preload_reward'] as const).map((flag,i)=><label key={flag}><input type="checkbox"
        disabled={flag==='preload_reward'&&draft.performance_mode!=='performance'} checked={draft[flag]??flag!=='preload_reward'}
        onChange={e=>update(flag,e.target.checked)}/>{t((['runtimeKeepCUDA','runtimeKeepAudio','runtimeKeepReward','runtimeStartupReward'] as const)[i])}</label>)}
    </div>
    <p className="helper">{t('runtimePolicyHelp')}</p>
    {data&&<div className="data-row"><span>{t('runtimeActivePolicy')}</span><b>{t(modeLabels[data.policy.mode])} · {data.policy.idle_seconds} s</b></div>}
    <div className="toolbar wrap">
      <button className="button small-btn" disabled={action||busy} type="button" onClick={()=>void command('text')}>{t('warmUpHapticgen')}</button>
      <button className="button small-btn" disabled={action||busy} type="button" onClick={()=>void command('audio')}>{t('warmUpSound2hap')}</button>
      <button className="button small-btn" disabled={action||busy} type="button" onClick={()=>void command('reward')}>{t('runtimeWarmReward')}</button>
      <button className="button small-btn" disabled={action} type="button" onClick={()=>void command()}>{t('runtimeRelease')}</button>
      <button className="button primary small-btn" disabled={saving} type="button"
        onClick={()=>void save().then(()=>refresh(i=>i+1))}>{t('runtimeApply')}</button>
    </div>
    {warm&&<p className="helper" role="status">{known(nice(warm.status))} · {families[warm.task]} · {warm.backend.toUpperCase()}
      {warm.elapsed_s!=null&&` · ${number(warm.elapsed_s,1)} s`} {warm.detail&&<Diagnostic message={warm.detail}/>}</p>}
    {notice&&<p role="status">{t(notice)}</p>}
    {error&&<div role="alert"><Diagnostic message={error}/></div>}
    {data?.active&&<p role="status">{families[data.active.task]} ·
      {' '+(data.active.stage==='loading'?t('loadingModelStage'):known(nice(data.active.stage)))} · {data.active.backend.toUpperCase()} {data.active.precision}
      {' · '+number(data.active.elapsed_s,1)} s · {data.active.candidate_count} {t('candidates')}</p>}
    <div className="runtime-columns">
      <div><h4>{t('runtimeResources')}</h4>
        <div className="data-row"><span>CPU</span><b>{data?data.cpu+' · '+data.cpu_threads:t('unavailable')}</b></div>
        <div className="data-row"><span>{t('runtimeSystemMemory')}</span><b>{asGiB(data?.resources.available_bytes)} / {asGiB(data?.resources.total_bytes)}</b></div>
        <div className="data-row"><span>{t('runtimeStudioRSS')}</span><b>{asGiB(data?.resources.tree_rss_bytes)}</b></div>
        <div className="data-row"><span>{t('runtimeGPUCard')}</span><b>{t('runtimeGpuUsedFreeTotal')}</b></div>
        {data?.gpu_memory?.length?data.gpu_memory.map(gpu=><div className="data-row" key={gpu.index}><span>{gpu.name}</span>
          <b>{gpu.used_mib} / {gpu.free_mib} / {gpu.total_mib} MiB</b></div>):<p className="helper">{t('unavailable')}</p>}
        <div className="data-row"><span>{t('runtimeTorchPeak')}</span>
          <b>{asGiB(recent?.resource_usage?.gpu_peak_allocated_bytes)} / {asGiB(recent?.resource_usage?.gpu_peak_reserved_bytes)}</b></div>
      </div>
      <div><h4>{t('modelStatus')}</h4><Hardware workers={data?.workers} rss={data?.resources.worker_rss_bytes}/>
        {data?.last_eviction&&<p className="helper">{t('runtimeLastRelease')} {known(nice(data.last_eviction.reason))} · {data.last_eviction.workers.length}</p>}
      </div>
    </div>
    <details className="disclosure"><summary>{t('runtimeLatestJob')}</summary><div className="disclosure-body">
      {recent?<><p>{known(nice(recent.status))} · {families[recent.task as Task]??recent.task} · {recent.backend.toUpperCase()} {recent.precision}
        {recent.generation_source&&` · ${recent.generation_source==='cached'?t('runtimeCachedResult'):
          recent.generation_source==='actual_generated'?t('runtimeRealGeneration'):known(nice(recent.generation_source))}`}</p>
        {timingRows.map(([label,value])=><div className="data-row" key={label}><span>{t(label)}</span>
          <b>{value==null?t('unavailable'):number(value,3)+' s'}</b></div>)}</>:<p>{t('unavailable')}</p>}
    </div></details>
    <details className="disclosure"><summary>{t('runtimeCacheUsage')}</summary><div className="disclosure-body">
      {Object.entries({generation:'runtimeGenerationCache',features:'runtimeFeaturesCache',
        reward:'runtimeScoreCache',analysis:'runtimeAnalysisCache'} as const).map(([name,label])=>
        <div className="data-row" key={name}><span>{t(label)}</span><b>{data?
          `${data.cache[name]?.entries??0} · ${number((data.cache[name]?.payload_bytes??0)/1024**2)} MiB`:t('unavailable')}</b></div>)}
    </div></details>
  </section>
}
