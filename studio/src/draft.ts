import {useEffect,useRef,useState} from 'react'

export type Segment={token:string;offset:number;duration:number;gain:number;label?:string;trim?:number}
export type Draft={segments:Segment[];combine:'timeline'|'concatenate';snap:boolean;active:number;zoom:number}

const initial:Draft={segments:[],combine:'timeline',snap:true,active:0,zoom:1}

function read(key:string):Draft {
  try {
    const saved=JSON.parse(localStorage.getItem(key)??'null')
    if(!saved)return initial
    const draft=Array.isArray(saved)?{segments:saved}:saved
    const segments:Segment[]=Array.isArray(draft.segments)?draft.segments.filter((row:Segment)=>row&&
      typeof row.token==='string'&&[row.offset,row.duration,row.gain,row.trim??0].every(Number.isFinite)).slice(0,7):[]
    return {segments,combine:draft.combine==='concatenate'?'concatenate':'timeline',snap:draft.snap!==false,
      active:Number.isInteger(draft.active)?Math.max(0,Math.min(segments.length-1,draft.active)):0,
      zoom:[1,2,4].includes(draft.zoom)?draft.zoom:1}
  } catch {return initial}
}

export function useDraft(key:string){
  const [history,put]=useState(()=>({past:[] as Draft[],now:read(key),future:[] as Draft[]}))
  const saved=useRef(true)
  useEffect(()=>{
    try {localStorage.setItem(key,JSON.stringify(history.now));saved.current=true}
    catch {saved.current=false}
  },[key,history.now])
  function update(patch:(draft:Draft)=>Draft,record=true){
    put(({past,now,future})=>{
      const next=patch(now)
      if(JSON.stringify(now)===JSON.stringify(next))return {past,now,future}
      return record?{past:[...past.slice(-29),now],now:next,future:[]}:{past,now:next,future}
    })
  }
  function undo(){put(({past,now,future})=>past.length?
    {past:past.slice(0,-1),now:past[past.length-1],future:[now,...future]}:{past,now,future})}
  function redo(){put(({past,now,future})=>future.length?
    {past:[...past,now],now:future[0],future:future.slice(1)}:{past,now,future})}
  return {draft:history.now,update,undo,redo,canUndo:!!history.past.length,canRedo:!!history.future.length,saved}
}
