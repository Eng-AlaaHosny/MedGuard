import type { AnalyzeResponse } from '../types'

async function readError(res: Response): Promise<string> {
  try {
    const data = await res.json()
    if (typeof data?.detail === 'string') return data.detail
    if (Array.isArray(data?.detail)) return JSON.stringify(data.detail)
    return res.statusText || `HTTP ${res.status}`
  } catch {
    return res.statusText || `HTTP ${res.status}`
  }
}

export async function checkHealth(): Promise<{
  ok: boolean
  modelLoaded: boolean
  message: string
}> {
  try {
    const res = await fetch('/api/health')
    if (!res.ok) {
      return { ok: false, modelLoaded: false, message: await readError(res) }
    }
    const data = await res.json()
    const modelLoaded = Boolean(data.model_loaded)
    return {
      ok: modelLoaded,
      modelLoaded,
      message: modelLoaded
        ? 'MedGuard model is ready.'
        : 'API is up, but the model is still loading. Wait a moment and refresh.',
    }
  } catch {
    return {
      ok: false,
      modelLoaded: false,
      message:
        'Cannot reach MedGuard API. From backend/ run: python main.py  Then keep this app on port 5173.',
    }
  }
}

/** Same sentence the academic demo uses — keeps train/serve path consistent. */
export function demoSentence(drugA: string, drugB: string): string {
  return `The combination of ${drugA} and ${drugB} may result in a drug interaction.`
}

export async function analyzePair(
  drugA: string,
  drugB: string,
): Promise<AnalyzeResponse> {
  const res = await fetch('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      drug_a: drugA,
      drug_b: drugB,
      text: demoSentence(drugA, drugB),
    }),
  })
  if (!res.ok) {
    throw new Error(await readError(res))
  }
  return res.json()
}

export async function analyzeNewAgainstList(
  newDrug: string,
  existingNames: string[],
  onProgress?: (done: number, total: number) => void,
): Promise<AnalyzeResponse[]> {
  const total = existingNames.length
  const out: AnalyzeResponse[] = []
  for (let i = 0; i < existingNames.length; i += 1) {
    const other = existingNames[i]
    const result = await analyzePair(newDrug, other)
    out.push(result)
    onProgress?.(i + 1, total)
  }
  return out
}
