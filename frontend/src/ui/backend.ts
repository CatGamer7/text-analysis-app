const API = 'http://127.0.0.1:8000/api/v1'

const MODEL_IDS: Record<string, string> = {
  sentiment: 'rubert-sentiment-conversational',
  emotion: 'rubert-emotion-ru',
}
const LABELS: Record<string, string> = {
  positive: 'Положительная', neutral: 'Нейтральная', negative: 'Отрицательная',
  joy: 'Радость', sadness: 'Грусть', anger: 'Гнев', fear: 'Страх', surprise: 'Удивление',
}
const labelName = (label: string) => LABELS[label] ?? label
const percent = (value: number) => value.toLocaleString('ru', { style: 'percent', maximumFractionDigits: 1 })

export interface AnalysisResult {
  cards: { title: string; lines: string[] }[]
  download?: string
}

interface Probe {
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

export async function runAnalysis(kind: string, input: string | File, updateProgress: (progress: number) => void): Promise<AnalysisResult> {
  const model = MODEL_IDS[kind]
  if (!model) throw new Error('Для поиска имён и названий в текущем API нет модели.')
  if (typeof input === 'string') {
    const response = await request(`/models/${model}/probe`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: input }),
    })
    const result: Probe = await response.json()
    return { cards: [
      { title: 'Прогноз модели', lines: [`${labelName(result.primary_label)} · ${percent(result.confidence)}`] },
      { title: 'Вероятности классов', lines: result.scores.map(({ label, score }) => `${labelName(label)} · ${percent(score)}`) },
      { title: 'Исходный текст', lines: [result.text] },
      { title: 'Источник прогноза', lines: [result.is_mock ? 'Деморежим' : 'RuBERT Tiny · CPU (ONNX)'] },
      { title: 'Время анализа', lines: [`${result.latency_ms} мс`] },
    ] }
  }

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
        download: API + path + '/download',
        cards: [
          { title: 'Распределение классов', lines: labels.map(([label, count]) => `${labelName(label)} · ${count.toLocaleString('ru')} (${percent(count / status.processed_rows)})`) },
          { title: 'Файл', lines: [input.name, `Обработано ${status.processed_rows.toLocaleString('ru')} из ${status.total_rows.toLocaleString('ru')} записей`] },
          { title: 'Примеры прогнозов', lines: labels.flatMap(([label]) => {
            const example = status.examples[label]
            return example ? [`${labelName(label)} · ${percent(example.confidence)} · Запись ${example.row}\n${example.text}`] : []
          }) },
          { title: 'Источник прогноза', lines: [`RuBERT Tiny (ONNX): ${status.model_rows.toLocaleString('ru')} записей`, `Деморежим: ${(status.processed_rows - status.model_rows).toLocaleString('ru')} записей`] },
          { title: 'Средняя уверенность', lines: [percent(status.average_confidence)] },
        ],
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 500))
  }
}
