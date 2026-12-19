import { useEffect, useRef, useState } from 'react'
import { getModelCatalog, runAnalysis, type AnalysisResult, type CatalogModel } from './backend'

interface Model {
  id: string
  title: string
  description: string
  image: string
  example: {
    text: string
    resultLabel: string
    result: string
  }
}

const MODELS: Model[] = [
  {
    id: 'sentiment',
    title: 'Анализ тональности',
    description: 'Определяет эмоциональную окраску текста: положительную, отрицательную или нейтральную',
    image: import.meta.env.BASE_URL + 'models/sentiment.png',
    example: {
      text: '«Мне нравится дистанционное обучение. Теперь проще совмещать учебу с работой»',
      resultLabel: 'Тональность текста',
      result: 'Положительная',
    },
  },
  {
    id: 'ner',
    title: 'Имена и названия в тексте',
    description: 'Находит упоминания людей, организации и географических объектов',
    image: import.meta.env.BASE_URL + 'models/ner.png',
    example: {
      text: '«Анна Петрова представила результаты исследования в МГУ в Москве»',
      resultLabel: 'Найденные имена и названия',
      result: 'Анна Петрова, МГУ, Москва',
    },
  },
  {
    id: 'emotion',
    title: 'Анализ эмоций',
    description: 'Определяет выраженные в тексте эмоции, например радость, грусть, страх или гнев',
    image: import.meta.env.BASE_URL + 'models/emotion.png',
    example: {
      text: '«Мне тревожно перед экзаменом, но я рад, что скоро всё закончится»',
      resultLabel: 'Найденные эмоции',
      result: 'Тревога, Радость',
    },
  },
]

type Mode = 'text' | 'file'
type UploadedFile = { name: string; failed: boolean; raw: File }

// Запись истории: заголовок, время и всё, что нужно, чтобы снова открыть запрос
interface Analysis {
  id: number
  title: string
  time: string
  models: string[]
  mode: Mode
  text: string
  file: UploadedFile | null
  progress: number
  result: AnalysisResult
}

function App() {
  const [limitMessage, setLimitMessage] = useState('')
  const [errorMessage, setErrorMessage] = useState('')
  const CHAR_LIMIT = 10000
  const [expandedModels, setExpandedModels] = useState<string[]>([])
  const [selectedModels, setSelectedModels] = useState<string[]>([])
  const [catalog, setCatalog] = useState<CatalogModel[]>([])
  const [catalogError, setCatalogError] = useState(false)
  const [mode, setMode] = useState<Mode>('text')
  const [text, setText] = useState('')
  const [file, setFile] = useState<UploadedFile | null>(null)
  const [progress, setProgress] = useState(0)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [isRunning, setIsRunning] = useState(false)
  // История живёт только пока открыто приложение
  const [history, setHistory] = useState<Analysis[]>([])
  const [currentId, setCurrentId] = useState<number | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)

  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      try {
        const models = await getModelCatalog()
        if (active) {
          setCatalog(models)
          setCatalogError(false)
          timer = setTimeout(load, 4000)
        }
      } catch {
        if (active) {
          setCatalogError(true)
          timer = setTimeout(load, 2000)
        }
      }
    }
    void load()
    return () => { active = false; clearTimeout(timer) }
  }, [])

  function toggleModel(id: string) {
    setSelectedModels(items => items.includes(id) ? items.filter(item => item !== id) : [...items, id])
  }

  function toggleCategory(options: CatalogModel[]) {
    setSelectedModels(items => {
      const ids = options.map(option => option.id)
      if (items.some(id => ids.includes(id))) return items.filter(id => !ids.includes(id))
      const first = options.find(option => option.bundled) ?? options[0]
      return first ? [...items, first.id] : items
    })
  }

  const isLoading = mode === 'file' && isRunning
  const isLoaded = file !== null && !file.failed && !isRunning
  const canRun = !isRunning && selectedModels.length > 0 && (mode === 'text' ? text.trim() !== '' : isLoaded)

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const chosen = e.target.files?.[0]
    e.target.value = ''
    if (!chosen || isRunning) return
    const failed = !/\.csv$/i.test(chosen.name) || chosen.size > 5_000_000
    setFile({ name: chosen.name, failed, raw: chosen })
    setErrorMessage(failed ? 'Выбери CSV до 5 МБ с одним столбцом текста.' : '')
    setProgress(0)
    setResult(null)
  }

  async function handleRun() {
    if (isRunning) return
    if (mode === 'text' && text.trim() === ''){
      setErrorMessage('Введите текст для анализа')
      return
    }

    if (!selectedModels.length) {
      setErrorMessage('Выберите модель')
      return
    }
    setErrorMessage('')

    const input = mode === 'text' ? text.trim() : file?.raw
    if (!input) return
    setIsRunning(true)
    setResult(null)
    setProgress(0)
    let nextResult: AnalysisResult
    try {
      nextResult = await runAnalysis(selectedModels, input, setProgress)
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : 'Не удалось выполнить анализ.')
      return
    } finally {
      setIsRunning(false)
    }

    const id = currentId ?? Date.now()
    const entry: Analysis = {
      id,
      title: mode === 'text' ? text.trim().slice(0, 40) : (file?.name ?? ''),
      time: new Date().toLocaleTimeString('ru', { hour: '2-digit', minute: '2-digit' }),
      models: selectedModels,
      mode,
      text,
      file,
      progress: mode === 'file' ? 100 : 0,
      result: nextResult,
    }
    // Повторный запуск обновляет открытую запись, новый запрос встаёт в начало истории
    setHistory((items) =>
      currentId === null ? [entry, ...items] : items.map((item) => (item.id === id ? entry : item)),
    )
    setCurrentId(id)
    setResult(nextResult)
  }

  function handleNewAnalysis() {
    if (isRunning) return
    setErrorMessage('')
    setLimitMessage('')
    setCurrentId(null)
    setSelectedModels([])
    setExpandedModels([])
    setMode('text')
    setText('')
    setFile(null)
    setProgress(0)
    setResult(null)
  }

  function handleOpenAnalysis(item: Analysis) {
    if (isRunning) return
    setErrorMessage('')
    setLimitMessage('')
    setCurrentId(item.id)
    setSelectedModels(item.models)
    setMode(item.mode)
    setText(item.text)
    setFile(item.file)
    setProgress(item.progress)
    setResult(item.result)
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">Я&amp;AI</div>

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
          <h2>Выберите типы анализа и модели</h2>
          {!catalog.length && <p className="model-catalog-status">{catalogError ? 'Ожидание запуска локального API…' : 'Загрузка каталога моделей…'}</p>}
          <div className="model-grid">
            {MODELS.map((model) => {
              const options = catalog.filter(option => option.task_type === model.id)
              const isSelected = options.some(option => selectedModels.includes(option.id))
              const isExpanded = expandedModels.includes(model.id)
              return (
                <article
                  key={model.id}
                  className={`model-card${isSelected ? ' selected ' : ''}`}
                  onClick={() => {
                    if (isRunning) return
                    toggleCategory(options)
                  }}
                >
                  <div className="model-card-top">
                    <input type="checkbox" className="model-checkbox" aria-label={model.title} checked={isSelected}
                      disabled={isRunning || !options.length} onClick={event => event.stopPropagation()}
                      onChange={() => toggleCategory(options)} />
                  </div>
                  <img className="model-image" src={model.image} alt={model.title} />
                  <h3 className="model-title" >{model.title}</h3>
                  <p className="model-description">{model.description}</p>
                  {options.length > 0 && (
                    <fieldset className="model-options" onClick={event => event.stopPropagation()}>
                      <legend>Модели</legend>
                      {options.map(option => (
                        <label key={option.id} className="model-option">
                          <input type="checkbox" checked={selectedModels.includes(option.id)}
                            disabled={isRunning} onChange={() => toggleModel(option.id)} />
                          <span><span>{option.name}</span><small>{option.languages.join(', ').toUpperCase()} · {option.bundled ? 'Локальная ONNX' : 'Деморежим'}</small></span>
                        </label>
                      ))}
                    </fieldset>
                  )}
                  <button
                    className="model-toggle"
                    onClick={(e) => {
                      e.stopPropagation()
                      if (isExpanded) {
                        setExpandedModels(expandedModels.filter(id => id !== model.id))
                      } else {
                        setExpandedModels([...expandedModels, model.id])
                      }
                    }}
                  >
                    {isExpanded ? 'Свернуть' : 'Подробнее'}
                    <svg
                      className="toggle-arrow"
                      viewBox="0 0 12 12"
                      width="12"
                      height="12"
                      aria-hidden="true"
                      style={{ transform: isExpanded ? 'rotate(180deg)' : 'none' }}
                    >
                      <path
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.5"
                        strokeLinecap='round'
                        strokeLinejoin='round'
                        d="M2.5 4.5 6 8l3.5-3.5"
                      />
                    </svg>
                  </button>
                  {isExpanded && (
                    <div className="model-example">
                      <h4 className="example-title">Пример анализа</h4>
                      <div className="example-block">
                        <div className="example-label">
                          <span className="label-icon">Т</span>
                          Исходный текст
                        </div>
                        <div className="example-text">{model.example.text}</div>
                      </div>
                      <div className="example-block">
                        <div className="example-label">
                            <span className="label-icon">✦</span>
                            {model.example.resultLabel}
                          </div>
                        <div className="example-result">{model.example.result}</div>
                      </div>
                    </div>
                  )}
                </article>
              )
            })}
          </div>
        </section>

        {result && (
          <>
            <h2>Статистика запроса</h2>
            {result.groups.map(group => <div key={group.modelId}>
              <h3>{catalog.find(model => model.id === group.modelId)?.name ?? group.modelId}</h3>
              <section className="results">
              {group.cards.map(({ title, lines }, index) => (
                <article key={title} className={index === 2 ? 'tall' : ''}>
                  <h3>{title}</h3>
                  <ul>{lines.map((line, i) => <li key={i}>{line}</li>)}</ul>
                  {index === 0 && group.download && <a className="download-link" href={group.download} download>Скачать готовый CSV</a>}
                </article>
              ))}
              </section>
            </div>)}
          </>
        )}

        <section className="composer">
          <div className="model-catalog-status" aria-live="polite">
            {selectedModels.length ? `Выбрано моделей: ${selectedModels.length} · ${selectedModels.map(id => catalog.find(model => model.id === id)?.name ?? id).join(', ')}` : 'Выберите модели для анализа'}
          </div>
          <div className="composer-top">
            <div className="mode-switch">
              <button className={mode === 'text' ? 'active' : ''} disabled={isRunning} onClick={() => setMode('text')}>
                Текст
              </button>
              <button className={mode === 'file' ? 'active' : ''} disabled={isRunning} onClick={() => setMode('file')}>
                Файл
              </button>
            </div>

            <button
              className="send"
              aria-label="Запустить анализ"
              disabled={!canRun}
              onClick={handleRun}
            >
              <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
                <path fill="currentColor" d="M3 11.5 21 3l-8.5 18-2.2-7.3L3 11.5Z" />
              </svg>
            </button>
          </div>

          <input ref={fileInput} type="file" accept=".csv,text/csv" hidden onChange={handleFileChange} />

          {mode === 'text' && (
            <>
            <textarea
              rows={2}
              value={text}
              onChange={(e) => {
                const value = e.target.value
                if (value.length > CHAR_LIMIT) {
                  setText(value.slice(0, CHAR_LIMIT))
                  setLimitMessage(`Достигнут лимит в ${CHAR_LIMIT} символов`)
              } else {
                setText(value)
                setLimitMessage('')
              }
              if (errorMessage) setErrorMessage('')
              }}
              placeholder="Введите текст"
              disabled={isRunning}
            /> 
            {errorMessage && <div className="error-text">{errorMessage}</div>}
            {limitMessage && <div className="limit-text">{limitMessage}</div>}
            </>
          )}

          {mode === 'file' && !file && (
            <>
            <button
            className="choose-file"
            onClick={() => fileInput.current?.click()}
            disabled={isRunning}
          >
              <FileIcon />
              Выберите файл
            </button>
            {errorMessage && <div className="error-text">{errorMessage}</div>}
            </>
          )}

          {mode === 'file' && file && (
            <>
            <div className="file-row">
              <FileIcon />
              <div className="file-info">
                <div className="file-top">
                  <span className="file-name">{file.name}</span>
                  {isLoading && <span>{progress}%</span>}
                </div>
                {isLoaded && <div className="file-status success">Загружено</div>}
                {file.failed && (
                  <div className="file-status error">
                    Ошибка загрузки{' '}
                    <button onClick={() => fileInput.current?.click()}>Повторить</button>
                  </div>
                )} 
                {!file.failed && isLoading && (
                  <div className="progress">
                    <div style={{ width: `${progress}%` }} />
                  </div>
                )}
              </div>
              <button
                className="icon-button"
                aria-label="Убрать файл" disabled={isRunning}
                onClick={() => {
                  setFile(null)
                  setResult(null)
                }}
              >
                ✕
              </button>
            </div>
            {errorMessage && <div className="error-text">{errorMessage}</div>}
            </>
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
