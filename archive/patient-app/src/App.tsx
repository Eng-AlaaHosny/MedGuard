import { useCallback, useEffect, useMemo, useState } from 'react'
import './App.css'
import { analyzeNewAgainstList, checkHealth } from './api/medguard'
import {
  activeMedCount,
  canAddActive,
  loadMeds,
  loadTodayLog,
  newMedId,
  normalizeDrugName,
  parseTimes,
  saveMeds,
  saveTodayStatus,
} from './storage/meds'
import {
  MAX_ACTIVE_MEDS,
  SEVERITY_RANK,
  type AnalyzeResponse,
  type Medication,
  type PairCheck,
  type TodayLog,
} from './types'

type Tab = 'meds' | 'add' | 'today'

function severityClass(label: string): string {
  const l = (label || 'safe').toLowerCase()
  if (l in SEVERITY_RANK) return l
  return 'safe'
}

function sortPairs(pairs: PairCheck[]): PairCheck[] {
  return [...pairs].sort(
    (a, b) =>
      (SEVERITY_RANK[b.result.severity_label] ?? 0) -
      (SEVERITY_RANK[a.result.severity_label] ?? 0),
  )
}

function doseSlots(meds: Medication[]) {
  const slots: { med: Medication; time: string }[] = []
  for (const med of meds.filter((m) => m.active)) {
    for (const time of med.times) {
      slots.push({ med, time })
    }
  }
  slots.sort((a, b) => a.time.localeCompare(b.time) || a.med.name.localeCompare(b.med.name))
  return slots
}

export default function App() {
  const [tab, setTab] = useState<Tab>('meds')
  const [meds, setMeds] = useState<Medication[]>(() => loadMeds())
  const [today, setToday] = useState<TodayLog>(() => loadTodayLog())
  const [health, setHealth] = useState<{
    ok: boolean
    message: string
  } | null>(null)

  const [name, setName] = useState('')
  const [note, setNote] = useState('')
  const [timesText, setTimesText] = useState('08:00, 20:00')
  const [checking, setChecking] = useState(false)
  const [progress, setProgress] = useState('')
  const [error, setError] = useState('')
  const [pendingPairs, setPendingPairs] = useState<PairCheck[] | null>(null)
  const [pendingMed, setPendingMed] = useState<Omit<Medication, 'id' | 'createdAt'> | null>(
    null,
  )

  const refreshHealth = useCallback(async () => {
    const h = await checkHealth()
    setHealth({ ok: h.ok, message: h.message })
  }, [])

  useEffect(() => {
    void refreshHealth()
  }, [refreshHealth])

  useEffect(() => {
    saveMeds(meds)
  }, [meds])

  const activeCount = activeMedCount(meds)
  const slots = useMemo(() => doseSlots(meds), [meds])

  function persist(next: Medication[]) {
    setMeds(next)
    saveMeds(next)
  }

  function removeMed(id: string) {
    persist(meds.filter((m) => m.id !== id))
  }

  function toggleActive(id: string) {
    const target = meds.find((m) => m.id === id)
    if (!target) return
    if (!target.active && !canAddActive(meds)) {
      setError(`Active medication limit is ${MAX_ACTIVE_MEDS} (keeps pair checks fast on CPU).`)
      return
    }
    setError('')
    persist(meds.map((m) => (m.id === id ? { ...m, active: !m.active } : m)))
  }

  async function runConflictCheck() {
    setError('')
    setPendingPairs(null)
    setPendingMed(null)

    const drug = normalizeDrugName(name)
    if (!drug) {
      setError('Enter a medication name.')
      return
    }
    if (!canAddActive(meds)) {
      setError(
        `You already have ${MAX_ACTIVE_MEDS} active medications. Pause or remove one before adding.`,
      )
      return
    }
    const times = parseTimes(timesText)
    if (!times.length) {
      setError('Add at least one time as HH:MM (example: 08:00, 20:00).')
      return
    }
    const dup = meds.some((m) => m.name.toLowerCase() === drug.toLowerCase())
    if (dup) {
      setError('That medication is already on your list.')
      return
    }

    const draft = {
      name: drug,
      note: note.trim(),
      times,
      active: true,
    }

    const others = meds.filter((m) => m.active).map((m) => m.name)
    if (others.length === 0) {
      setPendingMed(draft)
      setPendingPairs([])
      return
    }

    setChecking(true)
    setProgress(`Checking 0 / ${others.length}…`)
    try {
      const results = await analyzeNewAgainstList(drug, others, (done, total) => {
        setProgress(`Checking ${done} / ${total}…`)
      })
      const pairs: PairCheck[] = results.map((result, i) => ({
        drugA: drug,
        drugB: others[i],
        result,
      }))
      setPendingMed(draft)
      setPendingPairs(sortPairs(pairs))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Conflict check failed.')
    } finally {
      setChecking(false)
      setProgress('')
    }
  }

  function confirmAdd() {
    if (!pendingMed) return
    const med: Medication = {
      id: newMedId(),
      createdAt: new Date().toISOString(),
      ...pendingMed,
    }
    persist([...meds, med])
    setName('')
    setNote('')
    setTimesText('08:00, 20:00')
    setPendingMed(null)
    setPendingPairs(null)
    setTab('meds')
  }

  function cancelPending() {
    setPendingMed(null)
    setPendingPairs(null)
  }

  function markDose(medId: string, time: string, status: 'taken' | 'skipped' | null) {
    setToday(saveTodayStatus(medId, time, status))
  }

  const worstPending = pendingPairs?.[0]?.result.severity_label

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="eyebrow">MedGuard patient space</div>
          <h1>My medications</h1>
          <p>
            Keep your list and daily times here. When you add a new medicine, MedGuard checks it
            against every active medicine you already take.
          </p>
        </div>
        <nav className="nav-tabs" aria-label="Sections">
          <button type="button" className={tab === 'meds' ? 'active' : ''} onClick={() => setTab('meds')}>
            List
          </button>
          <button type="button" className={tab === 'add' ? 'active' : ''} onClick={() => setTab('add')}>
            Add
          </button>
          <button type="button" className={tab === 'today' ? 'active' : ''} onClick={() => setTab('today')}>
            Today
          </button>
        </nav>
      </header>

      <div className="disclaimer">
        Academic demonstration only — not medical advice and not for clinical use. Dose times are
        what you enter; MedGuard does not invent a clinical schedule. Always confirm with a
        clinician or pharmacist.
      </div>

      {health && (
        <div className={`banner ${health.ok ? 'ok' : 'bad'}`}>
          <div>
            <strong>{health.ok ? 'Model connected' : 'Model not ready'}</strong>
            <div>{health.message}</div>
          </div>
          <button type="button" className="btn" onClick={() => void refreshHealth()}>
            Recheck
          </button>
        </div>
      )}

      {error && (
        <div className="banner bad">
          <div>{error}</div>
          <button type="button" className="btn" onClick={() => setError('')}>
            Dismiss
          </button>
        </div>
      )}

      {tab === 'meds' && (
        <section className="panel">
          <h2>Your list</h2>
          <p className="sub">
            {activeCount} active / {meds.length} total · limit {MAX_ACTIVE_MEDS} active for
            presentation-speed pair checks
          </p>
          {meds.length === 0 ? (
            <div className="empty">
              No medications yet. Open <strong>Add</strong> to start your list.
            </div>
          ) : (
            <div className="med-list">
              {meds.map((med) => (
                <article key={med.id} className={`med-row ${med.active ? '' : 'paused'}`}>
                  <div>
                    <h3>{med.name}</h3>
                    <div className="med-meta">
                      {med.active ? 'Active' : 'Paused'}
                      {med.note ? ` · ${med.note}` : ''}
                    </div>
                    <div className="time-chips">
                      {med.times.length ? (
                        med.times.map((t) => (
                          <span key={t} className="chip">
                            {t}
                          </span>
                        ))
                      ) : (
                        <span className="hint">No times set</span>
                      )}
                    </div>
                  </div>
                  <div className="row-actions">
                    <button type="button" className="btn" onClick={() => toggleActive(med.id)}>
                      {med.active ? 'Pause' : 'Activate'}
                    </button>
                    <button type="button" className="btn danger" onClick={() => removeMed(med.id)}>
                      Remove
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      )}

      {tab === 'add' && (
        <section className="panel">
          <h2>Add a medication</h2>
          <p className="sub">
            MedGuard will compare the new name with each active medicine, using the same model path
            as the academic demo.
          </p>
          <div className="form-grid">
            <label>
              Medication name
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Warfarin"
                disabled={checking}
              />
            </label>
            <label>
              Note (optional)
              <input
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="e.g. evening dose with food"
                disabled={checking}
              />
            </label>
            <label>
              Times (HH:MM, comma-separated)
              <input
                value={timesText}
                onChange={(e) => setTimesText(e.target.value)}
                placeholder="08:00, 20:00"
                disabled={checking}
              />
            </label>
            <div className="form-actions">
              <button
                type="button"
                className="btn primary"
                disabled={checking || !health?.ok}
                onClick={() => void runConflictCheck()}
              >
                {checking ? 'Checking…' : 'Check conflicts, then save'}
              </button>
              {progress && <span className="hint">{progress}</span>}
              {!health?.ok && (
                <span className="hint">Start the MedGuard API before checking pairs.</span>
              )}
            </div>
          </div>

          {pendingMed && pendingPairs && (
            <div className="conflict-list">
              <div className={`banner ${worstPending === 'danger' || worstPending === 'warning' ? 'warn' : 'ok'}`}>
                <div>
                  <strong>
                    Ready to add {pendingMed.name}
                    {pendingPairs.length
                      ? ` · ${pendingPairs.length} pair check${pendingPairs.length === 1 ? '' : 's'}`
                      : ' · first medicine on your list'}
                  </strong>
                  <div>
                    Times are yours. Guidance below comes from MedGuard (model + DrugBank evidence when
                    present).
                  </div>
                </div>
              </div>

              {pendingPairs.length === 0 ? (
                <div className="empty">No other active medicines to compare against.</div>
              ) : (
                pendingPairs.map((pair) => (
                  <ConflictCard key={`${pair.drugA}-${pair.drugB}`} pair={pair} />
                ))
              )}

              <div className="form-actions">
                <button type="button" className="btn primary" onClick={confirmAdd}>
                  Save to my list
                </button>
                <button type="button" className="btn" onClick={cancelPending}>
                  Cancel
                </button>
              </div>
            </div>
          )}
        </section>
      )}

      {tab === 'today' && (
        <section className="panel">
          <h2>Today</h2>
          <p className="sub">
            In-app checklist for {today.date}. This is not a phone push notification — keep this tab
            open if you want to track doses here.
          </p>
          {slots.length === 0 ? (
            <div className="empty">No active medicines with times. Add times on the Add tab.</div>
          ) : (
            <div className="today-list">
              {slots.map(({ med, time }) => {
                const key = `${med.id}|${time}`
                const status = today.entries[key]
                return (
                  <div key={key} className={`today-row ${status ? 'done' : ''}`}>
                    <div className="time">{time}</div>
                    <div>
                      <strong>{med.name}</strong>
                      <div className="med-meta">
                        {status === 'taken'
                          ? 'Marked taken'
                          : status === 'skipped'
                            ? 'Marked skipped'
                            : 'Due'}
                        {med.note ? ` · ${med.note}` : ''}
                      </div>
                    </div>
                    <div className="today-actions">
                      <button
                        type="button"
                        className="btn primary"
                        onClick={() => markDose(med.id, time, 'taken')}
                      >
                        Taken
                      </button>
                      <button
                        type="button"
                        className="btn"
                        onClick={() => markDose(med.id, time, 'skipped')}
                      >
                        Skip
                      </button>
                      {status && (
                        <button
                          type="button"
                          className="btn"
                          onClick={() => markDose(med.id, time, null)}
                        >
                          Undo
                        </button>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </section>
      )}

      <p className="footer-note">
        Powered by the existing MedGuard API (Bio_ClinicalBERT · interaction · severity · DrugBank
        KG · Lipinski). Academic model page stays at the FastAPI root URL.
      </p>
    </div>
  )
}

function ConflictCard({ pair }: { pair: PairCheck }) {
  const r: AnalyzeResponse = pair.result
  const sev = severityClass(r.severity_label)
  return (
    <article className={`conflict-card ${sev}`}>
      <span className={`sev-pill ${sev}`}>{r.severity_label}</span>
      <h3>
        {pair.drugA} + {pair.drugB}
      </h3>
      <p>
        <strong>Interaction:</strong> {r.interaction_type}
      </p>
      <p>{r.interaction_reason}</p>
      {r.evidence_text ? (
        <p>
          <strong>Evidence:</strong> {r.evidence_text}
        </p>
      ) : null}
      <p>
        <strong>What to do:</strong> {r.plain_guidance}
      </p>
    </article>
  )
}
