import {useRef,useState,type PointerEvent,type KeyboardEvent} from 'react'
import {Spark,useResource} from './plots'
import {number,type Preview} from './api'
import {useI18n} from './i18n'
import type {Segment} from './draft'
export type {Segment} from './draft'

function ClipWave({url,start,end}:{url?:string;start:number;end:number}){
  const query=start||end ? '&start='+start+'&end='+end : ''
  const {data}=useResource<Preview>(url ? url+'/waveform?bins=96'+query : undefined)
  return <Spark preview={data}/>
}

type Grip='move'|'start'|'end'
type Drag={index:number;x:number;width:number;grip:Grip;length:number;clip:Segment}
const clamp=(value:number,lo:number,hi:number)=>Math.max(lo,Math.min(hi,value))

export function Timeline({segments,scope,sequence,lengths,sources,active,choose,edit,snap,zoom,position,busy}:{
  segments:Segment[];scope:string;sequence:boolean;lengths:number[];sources:(number|undefined)[];active:number;
  choose:(index:number)=>void;edit:(index:number,update:Partial<Segment>)=>void;snap:boolean;zoom:number;position?:number;busy:boolean
}){
  const {t}=useI18n()
  const drag=useRef<Drag|null>(null)
  const [pending,setPending]=useState<{index:number;patch:Partial<Segment>}|null>(null)
  const ticks=Array.from({length:5*zoom+1},(_,i)=>i*2/zoom)
  function change(clip:Segment,length:number,index:number,grip:Grip,delta:number){
    const scale=snap?20:8000
    const quantize=(value:number)=>Math.round(value*scale)/scale
    if(grip==='move')return {offset:clamp(quantize(clip.offset+delta),0,10-length)}
    const start=clip.trim??0, total=sources[index]??0
    const end=Math.min(start+length,total), minimum=1/8000
    if(grip==='end'){
      return {trim:start,duration:clamp(quantize(end+delta),start+minimum,total)-start}
    }
    const next=clamp(quantize(start+delta),0,end-minimum)
    return {trim:next,duration:end-next,...(sequence?{}:{offset:Math.max(0,clip.offset+next-start)})}
  }
  function begin(event:PointerEvent<HTMLButtonElement>,index:number,grip:Grip){
    choose(index)
    if(busy||event.button!==0||(grip==='move'?sequence:!sources[index]))return
    const track=event.currentTarget.closest('.timeline-track')
    if(!track?.clientWidth)return
    drag.current={index,x:event.clientX,width:track.clientWidth,grip,length:lengths[index],clip:segments[index]}
    event.currentTarget.setPointerCapture(event.pointerId)
  }
  function update(event:PointerEvent<HTMLButtonElement>,commit=false){
    const origin=drag.current
    if(!origin)return
    const dx=event.clientX-origin.x
    const patch=change(origin.clip,origin.length,origin.index,origin.grip,dx*10/origin.width)
    if(commit){drag.current=null;setPending(null);if(dx)edit(origin.index,patch)}
    else if(dx)setPending({index:origin.index,patch})
    else setPending(null)
  }
  function key(event:KeyboardEvent<HTMLButtonElement>,index:number,grip:Grip){
    if(busy||!['ArrowLeft','ArrowRight'].includes(event.key)||(grip==='move'?sequence:!sources[index]))return
    event.preventDefault()
    choose(index)
    const delta=(event.key==='ArrowLeft'?-1:1)*(event.shiftKey?.5:snap?.05:.01)
    edit(index,change(segments[index],lengths[index],index,grip,delta))
  }
  const handlers=(index:number,grip:Grip)=>({
    onPointerDown:(event:PointerEvent<HTMLButtonElement>)=>begin(event,index,grip),
    onPointerMove:(event:PointerEvent<HTMLButtonElement>)=>update(event),
    onPointerUp:(event:PointerEvent<HTMLButtonElement>)=>update(event,true),
    onPointerCancel:()=>{drag.current=null;setPending(null)},
    onKeyDown:(event:KeyboardEvent<HTMLButtonElement>)=>key(event,index,grip),
  })
  let next=0
  return <div className="composition-lanes timeline-scroll" role="group" aria-label={t('timelineSegmentOffsets')}>
    <div style={{width:zoom*100+'%'}}>
      <div className="timeline-ruler" aria-hidden="true">{ticks.map(s=><span key={s}>{s} s</span>)}</div>
      <div className="timeline-tracks">
        {segments.map((clip,i)=>{
          const changed=pending?.index===i?pending.patch:{}
          const view={...clip,...changed}
          const length=changed.duration??lengths[i]
          const offset=sequence?next:view.offset
          next+=length
          const trim=clip.trim??0
          const end=sources[i]?Math.min(trim+lengths[i],sources[i]!):0
          return <div className="timeline-track" key={i}>
            <div className="timeline-frame" style={{left:Math.min(10,offset)*10+'%',width:Math.max(1,Math.min(10-offset,length)*10)+'%'}}>
              <button type="button" className="timeline-clip" data-testid={'timeline-clip-'+i} aria-pressed={active===i}
                aria-label={t('timelineClip',{index:i+1,seconds:number(offset)})} onClick={()=>choose(i)} {...handlers(i,'move')}>
                <b>{clip.label || t('segment')+' '+(i+1)}</b>
                <ClipWave url={sources[i]===undefined?undefined:scope+'/signals/'+clip.token} start={trim} end={end}/>
              </button>
              {active===i&&(['start','end'] as const).map(grip=><button key={grip} type="button" className={'timeline-grip '+grip}
                data-testid={'trim-'+grip+'-'+i} aria-label={t(grip==='start'?'trimLeft':'trimRight')}
                disabled={busy||!sources[i]} {...handlers(i,grip)} />)}
            </div>
          </div>
        })}
        {position!==undefined&&<div className="timeline-playhead" style={{left:Math.min(10,position)*10+'%'}}/>}
      </div>
    </div>
  </div>
}
