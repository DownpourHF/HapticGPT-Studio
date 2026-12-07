import {useEffect,useRef,useState} from 'react'
import {LoaderCircle} from 'lucide-react'
import {api,number,type PreparedPrompt,type PromptProvenance} from './api'
import {useI18n} from './i18n'
import type {Key} from './i18n/en'

const printable = (text:string) => /^[ -~]{1,512}$/.test(text) && /[a-z]/i.test(text)
const containsChinese = (text:string) => /[\u3400-\u9fff]/.test(text)
const examples = [
  ['A racing engine gradually accelerating','赛车引擎逐渐加速'],
  ['2 short impacts','两次短促撞击'],
  ['Energy building gradually, then releasing suddenly','能量逐渐蓄积后突然释放'],
  ['A dragon landing with a heavy impact followed by a low rumble','巨龙落地后的冲击及余震'],
  ['A brief phone notification vibration','手机式短促触觉通知'],
  ['A continuous vibration gradually fading out','一段逐渐衰减的连续震动'],
] as const
export const promptErrors:Record<string,Key> = {
  prompt_offline:'promptOffline', prompt_timeout:'promptTimeout', prompt_connection:'promptConnection',
  prompt_invalid_output:'promptInvalidOutput', prompt_changed_quantities:'promptChangedQuantities',
  prompt_provider_error:'promptProviderError', prompt_invalid_input:'promptInvalidInput',
  prompt_invalid_model:'promptInvalidModel', prompt_busy:'promptBusy', prompt_stale:'promptStale',
}

export function usePromptDraft(session:string) {
  const [original,setOriginal] = useState('')
  const [model,setModel] = useState('')
  const [receipt,setReceipt] = useState<PreparedPrompt>()
  const [preparing,setPreparing] = useState(false)
  const [error,setError] = useState('')
  const pending = useRef<AbortController | undefined>(undefined)
  useEffect(()=>()=>pending.current?.abort(),[])
  const text = original.trim()
  const english = printable(text)
  const canAdapt = containsChinese(text)
  const modelValid = printable(model.trim())
  const canGenerate = Boolean(text) && (english || modelValid || (canAdapt && !model.trim()))

  function editOriginal(value:string) {
    setOriginal(value)
    setModel('')
    setReceipt(undefined)
    setError('')
  }
  async function prepare() {
    if (pending.current || !canAdapt) return
    if (receipt) return receipt
    const controller = new AbortController()
    pending.current = controller
    setPreparing(true)
    setError('')
    try {
      const result = await api<PreparedPrompt>(`/api/sessions/${session}/prompt/prepare`,'POST',{text},controller.signal)
      if (controller.signal.aborted) return
      setReceipt(result)
      setModel(result.model_prompt)
      return result
    } catch (error) {
      if (!controller.signal.aborted) setError((error as Error).message)
    } finally {
      if (pending.current === controller) {
        pending.current = undefined
        setPreparing(false)
      }
    }
  }
  function cancel() {
    pending.current?.abort()
    pending.current = undefined
    setPreparing(false)
    setError('prompt_cancelled')
  }
  async function forGeneration() {
    if (english) return {text}
    if (modelValid) return {text:model.trim(),original_prompt:text,preparation_id:receipt?.preparation_id}
    if (!canAdapt || model.trim()) return
    const result = await prepare()
    if (result) return {text:result.model_prompt,original_prompt:text,preparation_id:result.preparation_id}
  }
  return {original,editOriginal,english,model,setModel,modelValid,canAdapt,canGenerate,receipt,preparing,error,
    prepare,cancel,forGeneration}
}

export function PromptInput({draft,locked}:{draft:ReturnType<typeof usePromptDraft>;locked:boolean}) {
  const {t,language} = useI18n()
  const [elapsed,setElapsed]=useState(0)
  useEffect(()=>{
    if(!draft.preparing)return
    const started=performance.now()
    setElapsed(0)
    const timer=window.setInterval(()=>setElapsed(Math.floor((performance.now()-started)/1000)),250)
    return()=>window.clearInterval(timer)
  },[draft.preparing])
  const disabled = locked || draft.preparing
  return <div className="prompt-input">
    <label className="field">{t('originalPrompt')}
      <textarea data-testid="original-prompt" required maxLength={512} value={draft.original} disabled={disabled}
        onChange={e=>draft.editOriginal(e.target.value)} placeholder={t('promptPlaceholder')} rows={3}/>
    </label>
    <label className="field">{t('promptExamples')}
      <select value="" disabled={disabled} onChange={e=>{
        if (e.target.value!=='') draft.editOriginal(examples[Number(e.target.value)][language==='en'?0:1])
      }}><option value="">{t('choosePromptExample')}</option>
        {examples.map(([en,zh],i)=><option key={en} value={i}>{language==='en'?en:language==='zh'?zh:en+' · '+zh}</option>)}
      </select>
    </label>
    {draft.original.trim() && !draft.english && <>
      <div className="toolbar wrap">
        <button className="button" data-testid="prepare-prompt" type="button" disabled={disabled || !draft.canAdapt || !!draft.receipt}
          onClick={()=>void draft.prepare()}>{t('preparePrompt')}</button>
        {draft.preparing && <button className="button" type="button" onClick={draft.cancel}>{t('cancelPreparation')}</button>}
      </div>
      {draft.preparing && <p className="prompt-working" role="status"><LoaderCircle aria-hidden="true" size={17} className="spin"/>
        {t('promptPreparing')} <span aria-hidden="true">{t('prepElapsed',{seconds:elapsed})}</span></p>}
      {draft.error && <p className="warning" role="alert">
        {t(draft.error==='prompt_cancelled'?'promptCancelled':(promptErrors[draft.error] ?? 'promptProviderError'))}
      </p>}
      <label className="field">{t('modelPrompt')}
        <textarea data-testid="model-prompt" aria-label={t('editModelPrompt')} maxLength={512} value={draft.model}
          disabled={disabled} onChange={e=>draft.setModel(e.target.value)} rows={3}/>
      </label>
      {draft.model.trim() && !draft.modelValid && <p role="alert">{t('promptInvalidModel')}</p>}
      {!draft.canAdapt && !draft.model.trim() && <p role="alert">{t('promptInvalidInput')}</p>}
      <small>{t('promptManualHelp')}</small>
    </>}
    <small>{t('promptPrecisionHelp')}</small>
  </div>
}

export function PromptRecord({record}:{record:PromptProvenance}) {
  const {t} = useI18n()
  return <details className="disclosure" data-testid="prompt-record">
    <summary>{t('promptProvenance')}</summary>
    <div className="disclosure-body">
      <dl>
        <dt>{t('originalPrompt')}</dt><dd>{record.original_prompt}</dd>
        <dt>{t('modelPrompt')}</dt><dd lang="en">{record.model_prompt}</dd>
        <dt>{t('source')}</dt><dd>{record.provider==='manual'?t('promptManual'):record.provider==='direct'?t('promptDirect'):record.provider}
          {record.model && ' · '+record.model}{record.edited && ' · '+t('promptEdited')}</dd>
        {record.converted && <><dt>{t('conversionElapsed')}</dt><dd>{number(record.conversion_elapsed_s,3)} s</dd></>}
      </dl>
    </div>
  </details>
}
