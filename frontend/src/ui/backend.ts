const API = 'http://127.0.0.1:8000/api/v1'

export interface CatalogModel {
  id: string
  name: string
  task_type: string
  languages: string[]
  hf_repo_id?: string
  bundled: boolean
}

export async function getModelCatalog(): Promise<CatalogModel[]> {
  const [catalogResponse, healthResponse] = await Promise.all([request('/models'), request('/health')])
  const catalog: { items: Omit<CatalogModel, 'bundled'>[] } = await catalogResponse.json()
  const health: { bundled_models: string[] } = await healthResponse.json()
  return catalog.items.map(model => ({ ...model, bundled: health.bundled_models.includes(model.id) }))
}
const LABELS: Record<string, string> = {
  positive: 'Положительная', neutral: 'Нейтральная', negative: 'Отрицательная',
  PER: 'Люди', ORG: 'Организации', LOC: 'Места', MISC: 'Прочее', O: 'Без сущностей',
  joy: 'Радость', sadness: 'Грусть', anger: 'Гнев', fear: 'Страх', surprise: 'Удивление',
}
const labelName = (label: string) => LABELS[label] ?? label
const percent = (value: number) => value.toLocaleString('ru', { style: 'percent', maximumFractionDigits: 1 })

export interface ModelResult {
  modelId: string
  cards: { title: string; lines: string[] }[]
  download?: string
}

export interface AnalysisResult { groups: ModelResult[] }

interface Probe {
  model_id: string
  entities: { text: string; label: string; score: number }[]
  text: string
  primary_label: string
  confidence: number
  scores: { label: string; score: number }[]
  is_mock: boolean
  device: string
  latency_ms: number
}

interface Task {
  status: 'pending' | 'processing' | 'completed' | 'failed'
  error?: string
  processed_rows: number
  total_rows: number
  progress_percentage: number
  model_rows: number
  average_confidence: number
  label_counts: Record<string, number>
  examples: Record<string, { row: number; text: string; confidence: number }>
}

async function request(path: string, options?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(API + path, { ...options, signal: AbortSignal.timeout(30_000) })
  } catch {
    throw new Error('Локальный API недоступен. Подожди запуска приложения и повтори запрос.')
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Ошибка API: ${response.status}.`)
  }
  return response
}

function formatProbe(result: Probe): ModelResult {
  const isNer = result.model_id === 'ner-wikineural-multi'
  return { modelId: result.model_id, cards: [
    { title: isNer ? 'Именованные сущности' : 'Прогноз модели', lines: isNer
      ? (result.entities.length ? result.entities.map(entity => `${entity.text} · ${labelName(entity.label)} · ${percent(entity.score)}`) : ['Сущности не найдены'])
      : [`${labelName(result.primary_label)} · ${percent(result.confidence)}`] },
    { title: 'Вероятности классов', lines: result.scores.map(({ label, score }) => `${labelName(label)} · ${percent(score)}`) },
    { title: 'Исходный текст', lines: [result.text] },
    { title: 'Источник прогноза', lines: [result.is_mock ? 'Деморежим' : result.device] },
    { title: 'Время анализа', lines: [`${result.latency_ms} мс`] },
  ] }
}

export async function runAnalysis(modelIds: string[], input: string | File, updateProgress: (progress: number) => void): Promise<AnalysisResult> {
  if (typeof input === 'string') {
    const response = await request('/probe/multi', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: input, model_ids: modelIds }),
    })
    const body: { results: Probe[] } = await response.json()
    return { groups: body.results.map(formatProbe) }
  }
  const progress = modelIds.map(() => 0)
  const completed = await Promise.allSettled(modelIds.map((model, index) => runFileAnalysis(model, input, value => {
    progress[index] = value
    updateProgress(Math.round(progress.reduce((a, b) => a + b, 0) / progress.length))
  })))
  const groups = completed.map(item => {
    if (item.status === 'rejected') throw item.reason
    return item.value
  })
  return { groups }
}

async function runFileAnalysis(model: string, input: File, updateProgress: (progress: number) => void): Promise<ModelResult> {
  const form = new FormData()
  form.append('file', input)
  form.append('model_id', model)
  const created = await request('/files/process', { method: 'POST', body: form })
  const { task_id }: { task_id: string } = await created.json()
  const path = `/files/tasks/${encodeURIComponent(task_id)}`
  for (;;) {
    const response = await request(path)
    const status: Task = await response.json()
    updateProgress(status.progress_percentage)
    if (status.status === 'failed') throw new Error(status.error ?? 'Не удалось обработать файл.')
    if (status.status === 'completed') {
      const labels = Object.entries(status.label_counts).sort((a, b) => b[1] - a[1])
      return {
        modelId: model,
        download: API + path + '/download',
        cards: [
          { title: 'Распределение классов', lines: labels.map(([label, count]) => `${labelName(label)} · ${count.toLocaleString('ru')} (${percent(count / status.processed_rows)})`) },
          { title: 'Файл', lines: [input.name, `Обработано ${status.processed_rows.toLocaleString('ru')} из ${status.total_rows.toLocaleString('ru')} записей`] },
          { title: 'Примеры прогнозов', lines: labels.flatMap(([label]) => {
            const example = status.examples[label]
            return example ? [`${labelName(label)} · ${percent(example.confidence)} · Запись ${example.row}\n${example.text}`] : []
          }) },
          { title: 'Источник прогноза', lines: [`ONNX: ${status.model_rows.toLocaleString('ru')} записей`, `Деморежим: ${(status.processed_rows - status.model_rows).toLocaleString('ru')} записей`] },
          { title: 'Средняя уверенность', lines: [percent(status.average_confidence)] },
        ],
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 500))
  }
}
