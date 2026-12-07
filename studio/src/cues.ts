// Project-owned audible timing references. Never read haptic samples.
const urls=new Map<string,string>()
export function cue(key:string){
  if(!['light-impact','double-impact','engine-accel'].includes(key))return undefined
  if(urls.has(key))return urls.get(key)
  const rate=24000, engine=key==='engine-accel', duration=engine?3:1.5
  const n=duration*rate, buffer=new ArrayBuffer(44+n*2), v=new DataView(buffer)
  const str=(i:number,s:string)=>new Uint8Array(buffer,i,s.length).set(new TextEncoder().encode(s))
  const u=(i:number,x:number)=>v.setUint32(i,x,true)
  const h=(i:number,x:number)=>v.setUint16(i,x,true)
  str(0,'RIFF');u(4,36+n*2);str(8,'WAVEfmt ');u(16,16)
  h(20,1);h(22,1);u(24,rate);u(28,rate*2);h(32,2);h(34,16);str(36,'data');u(40,n*2)
  const knock=(t:number)=>t<0?0:Math.exp(-25*t)*Math.sin(2*Math.PI*620*t)
  for(let i=0;i<n;i++){
    const t=i/rate, phase=2*Math.PI*(95*t+22*t*t)
    const x=engine?Math.min(1,20*t,20*(duration-t))*(.6*Math.sin(phase)+.4*Math.sin(3*phase)):
      knock(t)+(key==='double-impact'?knock(t-.39):0)
    v.setInt16(44+i*2,Math.round(2900*x),true)
  }
  const url=URL.createObjectURL(new Blob([buffer],{type:'audio/wav'}))
  urls.set(key,url)
  return url
}
