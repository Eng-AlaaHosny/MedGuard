import {
  MAX_ACTIVE_MEDS,
  STORAGE_MEDS,
  STORAGE_TODAY,
  type DoseStatus,
  type Medication,
  type TodayLog,
} from '../types'

function todayKey(): string {
  const d = new Date()
  const y = d.getFullYear()
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  return `${y}-${m}-${day}`
}

export function loadMeds(): Medication[] {
  try {
    const raw = localStorage.getItem(STORAGE_MEDS)
    if (!raw) return []
    const parsed = JSON.parse(raw) as Medication[]
    if (!Array.isArray(parsed)) return []
    return parsed
  } catch {
    return []
  }
}

export function saveMeds(meds: Medication[]): void {
  localStorage.setItem(STORAGE_MEDS, JSON.stringify(meds))
}

export function activeMedCount(meds: Medication[]): number {
  return meds.filter((m) => m.active).length
}

export function canAddActive(meds: Medication[]): boolean {
  return activeMedCount(meds) < MAX_ACTIVE_MEDS
}

export function newMedId(): string {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID()
  }
  return `med_${Date.now()}_${Math.random().toString(16).slice(2)}`
}

export function doseEntryKey(medId: string, time: string): string {
  return `${medId}|${time}`
}

export function loadTodayLog(): TodayLog {
  const date = todayKey()
  try {
    const raw = localStorage.getItem(STORAGE_TODAY)
    if (!raw) return { date, entries: {} }
    const parsed = JSON.parse(raw) as TodayLog
    if (parsed.date !== date) return { date, entries: {} }
    return { date, entries: parsed.entries || {} }
  } catch {
    return { date, entries: {} }
  }
}

export function saveTodayStatus(
  medId: string,
  time: string,
  status: DoseStatus | null,
): TodayLog {
  const log = loadTodayLog()
  const key = doseEntryKey(medId, time)
  if (status === null) {
    delete log.entries[key]
  } else {
    log.entries[key] = status
  }
  localStorage.setItem(STORAGE_TODAY, JSON.stringify(log))
  return log
}

export function normalizeDrugName(name: string): string {
  return name.trim().replace(/\s+/g, ' ')
}

export function parseTimes(input: string): string[] {
  return input
    .split(/[,;\s]+/)
    .map((t) => t.trim())
    .filter(Boolean)
    .map((t) => {
      const m = t.match(/^(\d{1,2}):(\d{2})$/)
      if (!m) return ''
      const hh = Math.min(23, Math.max(0, Number(m[1])))
      const mm = Math.min(59, Math.max(0, Number(m[2])))
      return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`
    })
    .filter(Boolean)
    .filter((t, i, arr) => arr.indexOf(t) === i)
    .sort()
}
