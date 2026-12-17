export type SeverityLabel = 'safe' | 'caution' | 'warning' | 'danger' | string

export interface Medication {
  id: string
  name: string
  note: string
  times: string[]
  active: boolean
  createdAt: string
}

export interface AnalyzeResponse {
  inference_text: string
  interaction_type: string
  severity_label: SeverityLabel
  severity_level: number
  severity_color: string
  interaction_reason: string
  evidence_text: string
  evidence_source: string
  plain_guidance: string
  confidence: {
    interaction?: Record<string, number>
    severity?: Record<string, number>
  }
  kg_context?: {
    known_interaction?: {
      severity_label?: string
      description?: string
    }
    status?: string
  }
  modality_coverage?: Record<
    string,
    {
      kg_embedding?: boolean
      lipinski_features?: boolean
      token_span_found?: boolean
    }
  >
}

export interface PairCheck {
  drugA: string
  drugB: string
  result: AnalyzeResponse
}

export type DoseStatus = 'taken' | 'skipped'

export interface TodayLog {
  date: string
  entries: Record<string, DoseStatus>
}

export const MAX_ACTIVE_MEDS = 12
export const STORAGE_MEDS = 'medguard_patient_meds_v1'
export const STORAGE_TODAY = 'medguard_patient_today_v1'

export const SEVERITY_RANK: Record<string, number> = {
  safe: 0,
  caution: 1,
  warning: 2,
  danger: 3,
}
