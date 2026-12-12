import { useEffect, useRef, useState } from 'react'

const API_BASE = 'http://127.0.0.1:8000/api/v1'

interface ModelInfo {
  id: string
  name: string
  description: string
  task_type: string
  languages: string[]
  labels: string[]
}

const DEFAULT_MODELS: ModelInfo[] = [
  {
    id: 'rubert-sentiment-conversational',
    name: 'RuBERT Tiny · тональность (ONNX)',
    description: 'Анализ тональности текстов на базе RuBERT conversational (ONNX).',
    task_type: 'sentiment',
    languages: ['ru'],
    labels: ['negative', 'neutral', 'positive'],
  },
  {
    id: 'rubert-tiny2-sentiment',
    name: 'RuBERT Tiny2 Sentiment (230MB)',
    description: 'Полная модель RuBERT-tiny2 (~230 МБ) для глубокого анализа соцсетей.',
    task_type: 'sentiment',
    languages: ['ru'],
    labels: ['neutral', 'positive', 'negative'],
  },
  {
    id: 'roberta-sentiment-en',
    name: 'Twitter-RoBERTa Sentiment (English)',
    description: 'Анализ тональности англоязычных твитов и постов в соцсетях.',
    task_type: 'sentiment',
    languages: ['en'],
    labels: ['negative', 'neutral', 'positive'],
  },
  {
    id: 'rubert-toxicity-ru',
    name: 'RuBERT Toxicity & Hate Speech',
    description: 'Детекция токсичности, оскорблений и агрессии в комментариях.',
    task_type: 'toxicity',
    languages: ['ru'],
    labels: ['neutral', 'toxic', 'insult', 'threat', 'obscenity'],
  },
  {
    id: 'rubert-emotion-ru',
    name: 'RuBERT Emotion Classifier',
    description: 'Классификация спектра базовых эмоций в пользовательском контенте.',
    task_type: 'emotion',
    languages: ['ru'],
    labels: ['neutral', 'joy', 'sadness', 'anger', 'fear', 'surprise'],
  },
  {
    id: 'distilbert-emotion-en',
    name: 'DistilBERT Emotion (English)',
    description: 'Экспресс-классификация эмоций на английском языке.',
    task_type: 'emotion',
    languages: ['en'],
    labels: ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise'],
  },
]

const SUPPORTED_FILE = /\.csv$/i
const LABELS: Record<string, string> = {
  positive: 'Положительная', neutral: 'Нейтральная', negative: 'Отрицательная',
}

async function request(path: string, options?: RequestInit) {
  const response = await fetch(`${API_BASE}${path}`, { ...options, signal: AbortSignal.timeout(30_000) })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    if (typeof body?.detail === 'string') throw new Error(body.detail)
    throw new Error(`Локальный API вернул ошибку ${response.status}.`)
  }
  return response
}

type Mode = 'text' | 'file'
type UploadedFile = { name: string; failed: boolean; raw?: File }

interface LabelScore {
  label: string
  score: number
  percentage: number
}

interface ProbeResult {
  model_id: string
  text: string
  primary_label: string
  confidence: number
  scores: LabelScore[]
  latency_ms: number
  tokens_count: number
  device: string
  is_mock?: boolean
}

interface TaskResult {
  task_id: string
  filename: string
  total_rows: number
  processed_rows: number
  download_url: string
  status: 'pending' | 'processing' | 'completed' | 'failed'
  progress_percentage: number
  error?: string
  label_counts: Record<string, number>
  examples: Record<string, { row: number; text: string; confidence: number }>
  model_rows: number
  average_confidence: number
}

interface AnalysisEntry {
  id: number
  title: string
  time: string
  modelId: string
  mode: Mode
  text: string
  file: UploadedFile | null
  progress: number
  probeResult?: ProbeResult | null
  taskResult?: TaskResult | null
}

function App() {
  const [models, setModels] = useState<ModelInfo[]>(DEFAULT_MODELS)
  const [selectedModelId, setSelectedModelId] = useState<string>(DEFAULT_MODELS[0].id)
  const [mode, setMode] = useState<Mode>('text')
  const [text, setText] = useState('')
  const [file, setFile] = useState<UploadedFile | null>(null)
  const [progress, setProgress] = useState(0)
  const [showResults, setShowResults] = useState(false)
  const [serverOnline, setServerOnline] = useState(false)
  const [bundledModels, setBundledModels] = useState<string[]>([])
  const [errorMessage, setErrorMessage] = useState('')
  const [isProcessing, setIsProcessing] = useState(false)

  const [currentProbe, setCurrentProbe] = useState<ProbeResult | null>(null)
  const [currentTask, setCurrentTask] = useState<TaskResult | null>(null)

  const [history, setHistory] = useState<AnalysisEntry[]>([])
  const [currentId, setCurrentId] = useState<number | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)

  // Проверка статуса бэкенда и загрузка каталога моделей
  useEffect(() => {
    let mounted = true

    async function checkHealthAndModels() {
      try {
        const resHealth = await request('/health')
        if (resHealth.ok) {
          const health = await resHealth.json()
          if (!Array.isArray(health.bundled_models)) throw new Error('Требуется API из текущей версии приложения.')
          if (mounted) {
            setServerOnline(true)
            setBundledModels(health.bundled_models)
          }
          const resModels = await request('/models')
          if (resModels.ok && mounted) {
            const json = await resModels.json()
            const data: ModelInfo[] = Array.isArray(json) ? json : json.items || []
            if (data.length > 0) {
              setModels(data)
              if (!selectedModelId) {
                setSelectedModelId(data[0].id)
              }
            }
          }
        } else {
          if (mounted) setServerOnline(false)
        }
      } catch {
        if (mounted) setServerOnline(false)
      }
    }

    checkHealthAndModels()
    const timer = setInterval(checkHealthAndModels, 3000)
    return () => {
      mounted = false
      clearInterval(timer)
    }
  }, [selectedModelId])

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const chosen = e.target.files?.[0]
    e.target.value = ''
    if (!chosen) return
    const isSupported = SUPPORTED_FILE.test(chosen.name) && chosen.size <= 5_000_000
    setErrorMessage(isSupported ? '' : 'Выберите CSV до 5 МБ с одним столбцом текста.')
    setFile({ name: chosen.name, failed: !isSupported, raw: chosen })
    setProgress(0)
    setShowResults(false)
    setCurrentTask(null)
  }

  async function handleRun() {
    if (isProcessing) return
    setErrorMessage('')
    setIsProcessing(true)
    const id = currentId ?? Date.now()

    if (mode === 'text') {
      try {
        const payload = { text: text.trim() }
        const res = await request(`/models/${selectedModelId}/probe`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        })

        const probeData: ProbeResult = await res.json()
        setCurrentProbe(probeData)
        setCurrentTask(null)
        setShowResults(true)

        const entry: AnalysisEntry = {
          id,
          title: text.trim().slice(0, 32) + (text.length > 32 ? '...' : ''),
          time: new Date().toLocaleTimeString('ru', { hour: '2-digit', minute: '2-digit' }),
          modelId: selectedModelId,
          mode: 'text',
          text,
          file: null,
          progress: 100,
          probeResult: probeData,
        }

        setHistory((items) =>
          currentId === null ? [entry, ...items] : items.map((it) => (it.id === id ? entry : it)),
        )
        setCurrentId(id)
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : 'Не удалось проанализировать текст.')
      } finally {
        setIsProcessing(false)
      }
    } else if (mode === 'file' && file?.raw) {
      try {
        const formData = new FormData()
        formData.append('file', file.raw)
        formData.append('model_id', selectedModelId)

        setProgress(0)
        const uploadRes = await request('/files/process', {
          method: 'POST',
          body: formData,
        })

        const uploadData = await uploadRes.json()
        const taskId = encodeURIComponent(uploadData.task_id)

        // Опрос статуса прогресса
        let isDone = false
        while (!isDone) {
          await new Promise((r) => setTimeout(r, 400))
          const progRes = await request(`/files/tasks/${taskId}`)
          if (progRes.ok) {
            const progData: TaskResult = await progRes.json()
            setProgress(progData.progress_percentage)

            if (progData.status === 'completed') {
              isDone = true
              setProgress(100)
              const taskObj: TaskResult = {
                ...progData,
                filename: file.name,
                download_url: `${API_BASE}/files/tasks/${taskId}/download`,
              }
              setCurrentTask(taskObj)
              setCurrentProbe(null)
              setShowResults(true)

              const entry: AnalysisEntry = {
                id,
                title: file.name,
                time: new Date().toLocaleTimeString('ru', { hour: '2-digit', minute: '2-digit' }),
                modelId: selectedModelId,
                mode: 'file',
                text: '',
                file,
                progress: 100,
                taskResult: taskObj,
              }

              setHistory((items) =>
                currentId === null ? [entry, ...items] : items.map((it) => (it.id === id ? entry : it)),
              )
              setCurrentId(id)
            } else if (progData.status === 'failed') {
              throw new Error(progData.error || 'Ошибка при обработке файла.')
            }
          }
        }
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : 'Не удалось обработать файл.')
      } finally {
        setIsProcessing(false)
      }
    }
  }

  function handleNewAnalysis() {
    if (isProcessing) return
    setErrorMessage('')
    setCurrentId(null)
    setText('')
    setFile(null)
    setProgress(0)
    setShowResults(false)
    setCurrentProbe(null)
    setCurrentTask(null)
  }

  function handleOpenAnalysis(item: AnalysisEntry) {
    if (isProcessing) return
    setErrorMessage('')
    setCurrentId(item.id)
    setSelectedModelId(item.modelId)
    setMode(item.mode)
    setText(item.text)
    setFile(item.file)
    setProgress(item.progress)
    setCurrentProbe(item.probeResult ?? null)
    setCurrentTask(item.taskResult ?? null)
    setShowResults(true)
  }

  const canRun =
    serverOnline && !isProcessing &&
    (selectedModelId !== DEFAULT_MODELS[0].id || bundledModels.includes(selectedModelId)) &&
    (mode === 'text' ? text.trim().length > 0 : file !== null && !file.failed)

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">Я&amp;AI</div>

        <div className="server-status">
          <span className={`status-dot ${serverOnline ? 'online' : ''}`} />
          <span>{serverOnline ? 'Локальный API активен' : 'Ожидание локального API на порту 8000'}</span>
        </div>

        <button className="new-analysis" onClick={handleNewAnalysis}>
          <span>+</span> Новый анализ
        </button>

        {history.length > 0 && <div className="history-title">История</div>}
        {history.map((item) => (
          <button
            key={item.id}
            className={`history-item${item.id === currentId ? ' active' : ''}`}
            onClick={() => handleOpenAnalysis(item)}
          >
            <span className="history-name">{item.title}</span>
            <span className="history-time">{item.time}</span>
          </button>
        ))}
      </aside>

      <main className="content">
        <section className="model-picker">
          <h2>Выберите тип анализа</h2>
          <div className="model-grid">
            {models.slice(0, 6).map((m) => {
              const isSelected = selectedModelId === m.id
              return (
                <button
                  key={m.id}
                  type="button"
                  className={`model-card${isSelected ? ' selected' : ''}`}
                  disabled={isProcessing}
                  onClick={() => { setSelectedModelId(m.id); setErrorMessage('') }}
                >
                  <span className="model-radio" aria-hidden="true" />
                  <div className="model-title-wrap">
                    <span className="model-title">{m.id === DEFAULT_MODELS[0].id ? DEFAULT_MODELS[0].name : m.name}</span>
                    <span className="model-sub">{m.description}</span>
                    <span className="model-sub">
                      {bundledModels.includes(m.id) ? 'Локальная модель ONNX'
                        : m.id === DEFAULT_MODELS[0].id ? 'Ожидание встроенной модели'
                          : 'Деморежим в этой сборке'}
                    </span>
                  </div>
                </button>
              )
            })}
          </div>
        </section>

        {showResults && (
          <>
            <h2>Статистика запроса</h2>
            <section className="results">
              {/* Карточка 1: Тональность */}
              <article>
                <h3>{currentTask ? 'Распределение классов' : 'Прогноз модели'}</h3>
                <div className="card-content">
                  {currentProbe ? (
                    <>
                      <div className="card-primary-class">{LABELS[currentProbe.primary_label] ?? currentProbe.primary_label}</div>
                      <div className="card-confidence">
                        Уверенность модели: {(currentProbe.confidence * 100).toFixed(1)}%
                      </div>
                      <div className="score-bars">
                        {currentProbe.scores.map((s) => (
                          <div key={s.label} className="score-bar-row">
                            <span className="score-bar-label">{LABELS[s.label] ?? s.label}</span>
                            <div className="score-bar-track">
                              <div
                                className="score-bar-fill"
                                style={{ width: `${s.percentage}%` }}
                              />
                            </div>
                            <span className="score-bar-pct">{s.percentage.toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    </>
                  ) : currentTask ? (
                    <>
                      <ul>
                        {Object.entries(currentTask.label_counts).sort((a, b) => b[1] - a[1]).map(([label, count]) => (
                          <li key={label}>{LABELS[label] ?? label}: {count.toLocaleString('ru')} ({(count / currentTask.processed_rows * 100).toFixed(1)}%)</li>
                        ))}
                      </ul>
                      <a
                        href={currentTask.download_url}
                        download
                        className="download-link"
                      >
                        Скачать готовый CSV
                      </a>
                    </>
                  ) : (
                    <div>Нет данных</div>
                  )}
                </div>
              </article>

              {/* Карточка 2: Основные темы */}
              <article>
                <h3>Источник прогноза</h3>
                <div className="card-content">
                  {currentProbe ? (
                    <div style={{ lineHeight: 1.6 }}>
                      {currentProbe.is_mock ? 'Деморежим (эвристика)' : currentProbe.device}
                    </div>
                  ) : currentTask ? (
                    <div>
                      Строк обработано моделью: {currentTask.model_rows.toLocaleString('ru')}
                      <br />
                      Строк обработано в деморежиме: {(currentTask.processed_rows - currentTask.model_rows).toLocaleString('ru')}
                    </div>
                  ) : (
                    <div>—</div>
                  )}
                </div>
              </article>

              {/* Карточка 3 (tall): Ключевые цитаты */}
              <article className="tall">
                <h3>{currentTask ? 'Примеры прогнозов по классам' : 'Исходный текст'}</h3>
                <div className="card-content">
                  {currentProbe ? (
                    <div className="quote-box">«{currentProbe.text}»</div>
                  ) : currentTask ? (
                    <div>
                      {Object.entries(currentTask.examples).map(([label, example]) => (
                        <div className="quote-box" key={label}>
                          <strong>{LABELS[label] ?? label} · {(example.confidence * 100).toFixed(1)}%</strong>
                          <br />
                          Запись {example.row}: {example.text}
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div>—</div>
                  )}
                </div>
              </article>

              {/* Карточка 4: Связи между темами / Телеметрия */}
              <article>
                <h3>{currentTask ? 'Файл и прогресс' : 'Параметры запроса'}</h3>
                <div className="card-content">
                  {currentProbe ? (
                    <>
                      <div className="telemetry-row">
                        <span className="telemetry-label">Время инференса:</span>
                        <span className="telemetry-val">{currentProbe.latency_ms} мс</span>
                      </div>
                      <div className="telemetry-row">
                        <span className="telemetry-label">Вычислитель:</span>
                        <span className="telemetry-val">{currentProbe.device}</span>
                      </div>
                      <div className="telemetry-row">
                        <span className="telemetry-label">Модель ID:</span>
                        <span className="telemetry-val" style={{ fontSize: 10 }}>
                          {currentProbe.model_id}
                        </span>
                      </div>
                    </>
                  ) : currentTask ? (
                    <div>
                      <strong>{currentTask.filename}</strong>
                      <br />
                      Обработано {currentTask.processed_rows.toLocaleString('ru')} из {currentTask.total_rows.toLocaleString('ru')} записей
                    </div>
                  ) : (
                    <div>—</div>
                  )}
                </div>
              </article>

              {/* Карточка 5: Частотность упоминаний */}
              <article>
                <h3>{currentTask ? 'Средняя уверенность' : 'Объём текста'}</h3>
                <div className="card-content">
                  {currentProbe ? (
                    <>
                      <div className="telemetry-row">
                        <span className="telemetry-label">Количество токенов:</span>
                        <span className="telemetry-val">{currentProbe.tokens_count}</span>
                      </div>
                      <div className="telemetry-row">
                        <span className="telemetry-label">Длина символов:</span>
                        <span className="telemetry-val">{currentProbe.text.length}</span>
                      </div>
                    </>
                  ) : currentTask ? (
                    <div className="telemetry-row">
                      <span className="telemetry-val">{(currentTask.average_confidence * 100).toFixed(1)}%</span>
                    </div>
                  ) : (
                    <div>—</div>
                  )}
                </div>
              </article>
            </section>
          </>
        )}

        <section className="composer">
          <div className="composer-top">
            <div className="mode-switch">
              <button
                className={mode === 'text' ? 'active' : ''}
                disabled={isProcessing}
                onClick={() => setMode('text')}
              >
                Текст
              </button>
              <button
                className={mode === 'file' ? 'active' : ''}
                disabled={isProcessing}
                onClick={() => setMode('file')}
              >
                Файл
              </button>
            </div>

            <button
              className="send"
              aria-label="Запустить анализ"
              disabled={!canRun}
              onClick={handleRun}
            >
              {isProcessing ? (
                <span style={{ fontSize: 12 }}>...</span>
              ) : (
                <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
                  <path fill="currentColor" d="M3 11.5 21 3l-8.5 18-2.2-7.3L3 11.5Z" />
                </svg>
              )}
            </button>
          </div>

          <input ref={fileInput} type="file" accept=".csv,text/csv" hidden onChange={handleFileChange} />
          {errorMessage && <p role="alert">{errorMessage}</p>}

          {mode === 'text' && (
            <textarea
              rows={2}
              value={text}
              aria-label="Текст для анализа"
              disabled={isProcessing}
              onChange={(e) => setText(e.target.value)}
              placeholder="Введите текст для анализа..."
            />
          )}

          {mode === 'file' && !file && (
            <button className="choose-file" onClick={() => fileInput.current?.click()}>
              <FileIcon />
              Выберите CSV-файл для анализа
            </button>
          )}

          {mode === 'file' && file && (
            <div className="file-row">
              <FileIcon />
              <div className="file-info">
                <div className="file-top">
                  <span className="file-name">{file.name}</span>
                  {progress < 100 && <span>{progress}%</span>}
                  {progress === 100 && <span>Готово</span>}
                </div>
                {file.failed ? (
                  <div className="file-error">
                    <button onClick={() => fileInput.current?.click()}>Повторить</button>
                  </div>
                ) : (
                  <div className="progress">
                    <div style={{ width: `${progress}%` }} />
                  </div>
                )}
              </div>
              <button
                className="icon-button"
                aria-label="Убрать файл"
                disabled={isProcessing}
                onClick={() => {
                  setFile(null)
                  setShowResults(false)
                  setProgress(0)
                  setCurrentTask(null)
                }}
              >
                ✕
              </button>
            </div>
          )}
        </section>
      </main>
    </div>
  )
}

function FileIcon() {
  return (
    <svg className="file-icon" viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
      <path
        fill="currentColor"
        d="M6 2h8l6 6v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2Zm7 2v5h5l-5-5ZM8 13v2h8v-2H8Zm0 4v2h8v-2H8Z"
      />
    </svg>
  )
}

export default App
