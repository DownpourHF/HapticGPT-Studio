import {useI18n} from './i18n'
import {useEffect,useRef,useState,type RefObject} from 'react'
import type {DesktopDevice} from './device'

export function Together({device,body,url,audioRef}:{device:DesktopDevice;body:unknown;url:string;audioRef?:RefObject<HTMLAudioElement|null>}){
  const {t, known} = useI18n()
  const [offset,setOffset]=useState(0)
  const [label,setLabel]=useState('')
  const [lag,setLag]=useState<number>()
  const [busy,setBusy]=useState(false)
  const task=useRef<{audio:HTMLAudioElement,id?:string}|undefined>(undefined)
  function cancel(){
    if(task.current){task.current.audio.onended=null;task.current.audio.pause()}
    task.current=undefined
    setBusy(false)
  }
  useEffect(()=>{
    window.addEventListener('studio-stop',cancel)
    return ()=>{
      window.removeEventListener('studio-stop',cancel)
      if(task.current){cancel();void device.stop()}
    }
  },[url])
  const p=device.playback
  const lastPlayback=useRef(p)
  lastPlayback.current=p
  useEffect(()=>{
    const run=task.current
    if(run?.id && (run.id!==p.playback_id || !['playing','completed'].includes(p.status)
      || p.status==='completed' && run.audio.ended))cancel()
  },[p])
  async function start(){
    const audio=audioRef?.current ?? document.querySelector<HTMLAudioElement>(`audio[src="${CSS.escape(url)}"]`)
    if(!audio||audio.getAttribute('src')!==url||task.current)return
    audio.pause()
    audio.currentTime=0
    audio.playbackRate=1
    const run:{audio:HTMLAudioElement,id?:string}={audio}
    task.current=run
    setBusy(true)
    try{
      if(audio.readyState<3){
        audio.preload='auto'
        audio.load()
        for(let i=0;i<100&&audio.readyState<3&&task.current===run;i++)await new Promise(r=>setTimeout(r,50))
        if(audio.readyState<3)throw Error('Audio not ready')
      }
      if(task.current!==run)return
      const status=await device.play(body)
      const received=performance.now()
      if(task.current!==run)return
      if(status?.status!=='playing')throw Error('Haptics did not start')
      run.id=status.playback_id
      const wait=offset-status.position_s*1000
      if(wait>0)await new Promise(r=>setTimeout(r,wait))
      if(task.current!==run)return
      audio.currentTime=Math.max(0,status.position_s+(performance.now()-received-offset)/1000)
      await audio.play()
      if(task.current!==run)return
      const now=performance.now()
      const delta=now-received+(status.position_s-audio.currentTime)*1000
      const row={id:run.id,url,received,playing:now,offset,estimatedAudioLagMs:delta,frameTime:status.position_s,audioTime:audio.currentTime}
      localStorage.setItem('sync-'+run.id,JSON.stringify(row))
      setLabel('');setLag(Math.round(delta))
      audio.onended=()=>{
        if(task.current===run&&lastPlayback.current.status==='completed')cancel()
      }
    }catch(error){
      if(task.current===run){setLag(undefined);setLabel((error as Error).message);void device.stop()}
    }
  }
  return <>
    <button className="button primary" disabled={!device.status.connected||busy} onClick={()=>void start()}>{t('playTogether')}</button>
    <button className="button stop-button" onClick={()=>{(audioRef?.current ?? document.querySelector<HTMLAudioElement>(`audio[src="${CSS.escape(url)}"]`))?.pause();void device.stop()}}>{t('stopBoth')}</button>
    <label>{t('audioDelayMs')} <input type="number" min={-300} max={300} step={10} value={offset} onChange={e=>setOffset(Math.max(-300,Math.min(300,Number(e.target.value))))}/></label>
    <small>{lag !== undefined ? t('estimatedAudioLagMsMsSoftwareOnly',{ms:lag}) : known(label)} {t('haptic')} {p.position_s.toFixed(2)} s</small>
  </>
}
