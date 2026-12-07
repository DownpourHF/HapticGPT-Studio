import {useI18n} from './index'
import type {Key} from './en'

export function safeDiagnostic(message:string) {
  return message.replace(/\bBearer\s+[^\s,;"']+/gi,'Bearer [redacted]')
    .replace(/\bsk-[\w-]{8,}/gi,'[redacted]')
    .replace(/((?:api[_-]?key|access[_-]?token|password)["']?\s*[:=]\s*["']?)[^\s,;"'&}]+/gi,'$1[redacted]')
}
const errors: [RegExp,Key][] = [
  [/reconnect.*fail|failed.*reconnect/i,'usbReconnectFailed'],
  [/USB.*disconnect/i,'dualsenseUsbDisconnected'],
  [/not connected|endpoint is unavailable/i,'notConnected'],
  [/not loaded/i,'modelNotLoaded'],
  [/provider.*unavailable|connection refused|failed to fetch/i,'onlineServiceUnavailable'],
  [/invalid.*wav|wav.*invalid|unsupported.*format|file format/i,'invalidFileFormat'],
  [/generation.*fail/i,'generationFailed'],
  [/invalid.*input|required field/i,'invalidInput'],
]
export function Diagnostic({message}:{message:string}) {
  const {t,known} = useI18n()
  const raw = safeDiagnostic(message)
  const key = errors.find(([pattern])=>pattern.test(raw))?.[1]
  const summary = key ? t(key) : known(raw)
  return <div className="diagnostic-message">{summary}{summary !== raw &&
    <details><summary>{t('technicalDetails')}</summary><code>{raw}</code></details>}</div>
}
