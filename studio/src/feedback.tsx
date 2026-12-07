import {number,settled,type Turn,type Settings} from './api'
import {format,useI18n} from './i18n'
import type {Key} from './i18n/en'

export function PlanReview({turn,execute,busy}:{turn:Turn;execute:()=>void;busy:boolean}){
  const {t,known}=useI18n()
  if(!turn.design_plan?.length)return null
  const intent=turn.parsed_intent??turn.intent
  const pending=turn.stage==='awaiting_approval'
  const phases=Array.isArray(intent?.phases)?intent.phases:[]
  const constraints=Array.isArray(intent?.hard_constraints)?intent.hard_constraints:[]
  const preferences=Array.isArray(intent?.soft_goals)?intent.soft_goals:[]
  const effects:Record<string,Key>={sweep:'designSweep',sine:'designCarrier',impact:'designImpact',silence:'designSilence',
    library:'hapticLibrary',gain:'designGain',carrier:'designCarrier','gear shift':'gearShift'}
  return <details className="design-plan" open={pending||undefined} data-testid="design-plan">
    <summary>{t('designPlan')}{pending&&<> · {t('planAwaiting')}</>}</summary>
    {pending&&<p>{t('planReviewHelp')}</p>}
    {!!phases.length&&<ol className="plan-phases">{phases.map((phase,i)=><li key={i}>
      <span>{phase.offset_s!==undefined?`${number(phase.offset_s,3)}${phase.end_s!==undefined?'–'+number(phase.end_s,3):''} s`:'—'}</span>
      <b>{effects[phase.effect]?t(effects[phase.effect]):known(phase.effect)}{phase.query&&` · ${phase.query}`}</b>
      <span>{phase.frequency_hz!==undefined?`${number(phase.frequency_hz,1)}${phase.end_hz!==phase.frequency_hz?' → '+number(phase.end_hz,1):''} Hz`:''}
        {phase.gain!==undefined?` ×${number(phase.gain,3)}`:''}</span>
    </li>)}</ol>}
    <ul>{turn.design_plan.map(step=><li key={step.step_id}><code>{step.tool}</code> · {known(step.purpose)}
      {step.parameters&&<details><summary>{t('planParameters')}</summary><pre>{JSON.stringify(step.parameters,null,2)}</pre></details>}</li>)}</ul>
    {!!constraints.length&&<p>{t('planChecks')} {constraints.map(rule=>rule.kind==='perceptual'?t('subjectiveUnchecked'):rule.kind).join(' · ')}</p>}
    {!!preferences.length&&<p>{t('planPreferences')} {preferences.map(rule=>known(String(rule.value))).join(' · ')}</p>}
    {pending&&<button className="button primary" type="button" disabled={busy} onClick={execute}>{t('executePlan')}</button>}
  </details>
}

export function AgentFeedback({turn,preference}:{turn:Turn;preference:Settings['feedback_language']}) {
  const {language,t} = useI18n()
  if (!settled(turn.status)) return null
  const selected = turn.candidates?.find(c=>c.signal_id===turn.selected_signal)
  const operation = turn.parsed_intent?.operation
  const change = turn.parsed_intent?.change
  const toolSucceeded = (name:string) => turn.tool_calls?.some(call=>call.tool===name && call.status==='ok')
  const rows: {key:Key; values?:Record<string,string|number>}[] = []
  if (turn.status==='cancelled' || turn.cancellation_requested) rows.push({key:'feedbackCancelled'})
  else if (turn.error || turn.status==='failed') rows.push({key:'feedbackFailed'})
  else if (turn.status==='partial') rows.push({key:'feedbackPartial'})
  if (toolSucceeded('execute_recipe')) {
    const recipe = turn.tool_calls?.find(call=>call.tool==='execute_recipe'&&call.status==='ok')
    const operations=recipe?.parameters?.operations
    if(Array.isArray(operations))rows.push({key:'feedbackDspOperations',values:{count:operations.length}})
  }
  if (selected?.constraints?.checks.length) {
    const checks=selected.constraints.checks
    rows.push({key:'feedbackConstraintCounts',values:{passed:checks.filter(check=>check.status==='pass').length,
      failed:checks.filter(check=>check.status==='fail').length,unknown:checks.filter(check=>check.status==='unknown').length}})
  }
  if (turn.version_id && selected && !turn.cancellation_requested) {
    if (operation==='create') rows.push({key:'feedbackCreated'})
    if (operation==='edit') rows.push({key:'feedbackEdited'})
    if (toolSucceeded('apply_gain')) {
      const call = turn.tool_calls?.find(call=>call.tool==='apply_gain' && call.status==='ok')
      const gain = call?.parameters?.gain
      if (typeof gain==='number') rows.push({key:'feedbackGain',values:{gain:number(gain,3)}})
    }
    if (change==='duration' && typeof selected.properties?.duration_s==='number')
      rows.push({key:'feedbackDuration',values:{seconds:number(selected.properties.duration_s,3)}})
    if (typeof selected.properties?.dominant_hz==='number')
      rows.push({key:'feedbackFrequency',values:{hz:number(selected.properties.dominant_hz,1)}})
  }
  const generated = turn.generation?.reduce((sum,job)=>sum+(job.candidate_count ?? 0),0) ?? 0
  if (generated) rows.push({key:'feedbackCandidates',values:{count:generated}})
  if (selected?.reward) rows.push({key:'feedbackReward',values:{score:number(selected.reward.score,3)}})
  if (operation==='compare' && toolSucceeded('analyze_haptic') && turn.status==='completed') rows.push({key:'feedbackCompared'})
  if (operation==='analyze' && toolSucceeded('analyze_haptic') && turn.status==='completed') rows.push({key:'feedbackAnalyzed'})
  if (turn.corrections?.length) rows.push({key:'feedbackCorrections',values:{count:turn.corrections.length,
    retained:turn.corrections.filter(row=>row.retained).length}})
  if (toolSucceeded('save_asset')) rows.push({key:'feedbackSaved'})
  if (toolSucceeded('export_asset')) rows.push({key:'feedbackExported'})
  const description = turn.tool_calls?.find(call=>call.tool==='describe_haptic' && call.status==='ok')
    ?.result?.sensory_description as Partial<Record<'en'|'zh',unknown>> | undefined
  const observed = (lang:'en'|'zh') => typeof description?.[lang]==='string' ? description[lang] as string : ''
  if (!rows.length && !observed('en') && !observed('zh')) return null
  const choice = preference && preference!=='follow' ? preference : language
  const languages = choice==='bilingual' ? ['en','zh'] as const : [choice]
  return <section className="agent-feedback" aria-label={t('executionFeedback')} data-testid="agent-feedback">
    <h4>{t('executionFeedback')}</h4>
    {languages.map(lang=><ul key={lang} lang={lang==='zh'?'zh-CN':'en'}>
      {rows.map(({key,values})=><li key={key}>{format(lang,key,values)}</li>)}
      {observed(lang) && <li>{observed(lang)}</li>}
    </ul>)}
    {turn.version_id&&<div className="helper">{t('currentVersion')} <code title={turn.version_id}>{turn.version_id.slice(0,10)}</code></div>}
    {choice!=='bilingual' && !observed(choice) && observed(choice==='zh'?'en':'zh') &&
      <p lang={choice==='zh'?'en':'zh-CN'}>{observed(choice==='zh'?'en':'zh')}</p>}
  </section>
}
