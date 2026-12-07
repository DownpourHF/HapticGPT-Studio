import {createContext, useContext, useLayoutEffect, useRef, useState, type ReactNode} from 'react'
import {api, type Settings, type SignalRef} from '../api'
import {en, type Key} from './en'
import {zh} from './zh'

export type Language = Settings['language']
type Params = Record<string, string | number>
const identifiers = new Map(Object.entries(en).map(([key,text]) => [text.toLowerCase(), key as Key]))
const interpolate = (text:string, params:Params) => text.replace(/\{(\w+)\}/g, (original,key) => String(params[key] ?? original))

export function format(language:Language, key:Key, params:Params = {}) {
  if (!Object.hasOwn(en,key)) return String(key)
  const english = interpolate(en[key],params)
  const chinese = interpolate(zh[key],params)
  if (language === 'zh') return chinese
  return language === 'bilingual' && english !== chinese ? english + ' · ' + chinese : english
}

function useLanguageState() {
  const [language, setLanguage] = useState<Language>('en')
  const [ready, setReady] = useState(false)
  const [failure, setFailure] = useState('')
  const pending = useRef(Promise.resolve())
  const desired = useRef<Language>('en')
  const persisted = useRef<Language>('en')

  function initialize(value:Language) {
    desired.current = persisted.current = value
    setLanguage(value)
    setReady(true)
  }
  function change(value:Language) {
    desired.current = value
    setLanguage(value)
    setFailure('')
    pending.current = pending.current.then(async () => {
      try {
        await api('/api/settings/language','PATCH',{language:value})
        persisted.current = value
      } catch (error) {
        if (desired.current === value) {
          setFailure((error as Error).message)
          desired.current = persisted.current
          setLanguage(persisted.current)
        }
      }
    })
  }
  function saveSettings(draft:Settings) {
    const save = pending.current.then(() => api<Settings>('/api/settings','PUT',{...draft,language:desired.current}))
    pending.current = save.then(()=>{},()=>{})
    return save
  }
  useLayoutEffect(() => {
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en'
    document.documentElement.dataset.language = language
  },[language])
  const t = (key:Key,params?:Params) => format(language,key,params)
  function display(key:Key) {
    if (language !== 'bilingual' || String(en[key]) === String(zh[key])) return t(key)
    return <span className="localized"><span lang="en">{en[key]}</span><span lang="zh-CN">{zh[key]}</span></span>
  }
  // Only call for known UI labels, never project names, user messages or model output.
  function known(text:string, stacked:true):ReactNode
  function known(text:string, stacked?:false):string
  function known(text:string, stacked=false) {
    const key = identifiers.get(text.toLowerCase())
    return key ? (stacked ? display(key) : t(key)) : text
  }
  function signalTitle(signal:SignalRef) {
    if (signal.titleKey) return t(signal.titleKey,{index:signal.titleIndex ?? 0})
    return signal.url.startsWith('/api/experience/') ? known(signal.title) : signal.title
  }
  function sourceLabel(source:string) {
    return source.split(' · ').map(part=>known(part)).join(' · ')
  }
  return {signalTitle,sourceLabel,language,ready,failure,dismissFailure:()=>setFailure(''),initialize,change,saveSettings,t,display,known}
}
const Context = createContext<ReturnType<typeof useLanguageState> | undefined>(undefined)
export function LanguageProvider({children}:{children:ReactNode}) {
  const value = useLanguageState()
  return <Context.Provider value={value}>{children}</Context.Provider>
}
export function useI18n() {
  const context = useContext(Context)
  if (!context) throw Error('Missing LanguageProvider')
  return context
}
export function LanguageSelector({location}:{location:'top'|'settings'|'audience'}) {
  const {language,ready,change,t} = useI18n()
  return <select className="language-selector" data-testid={'language-'+location} aria-label={t('language')}
    disabled={!ready} value={language} onChange={e=>change(e.target.value as Language)}>
    <option value="en">English</option><option value="zh">简体中文</option><option value="bilingual">Bilingual / 双语</option>
  </select>
}
