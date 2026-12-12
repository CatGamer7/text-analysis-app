import { strFromU8, unzipSync } from 'fflate'

const stopWords = new Set('это как для что где или она они оно был уже ещё мне меня наш ваш его при без очень всё все свой this that with from have been your about will were then them'.split(' '))
const emotionPatterns = [
  ['Тревога', /тревож|тревог|волну|anxious|worry/iu],
  ['Радость', /рад|счаст|ура|happy|joy/iu],
  ['Грусть', /груст|печал|тоск|sad/iu],
  ['Страх', /боюсь|страш|страх|afraid|fear/iu],
  ['Гнев', /злюсь|злост|бесит|angry|anger/iu],
  ['Удивление', /удив|вау|surpris/iu],
] as const

export function analyse(text: string, model: string) {
  const sentences = text.match(/[^.!?\n]+[.!?]*/gu)?.map((line) => line.trim()).filter(Boolean) ?? [text]
  const terms = (input: string) => (input.toLocaleLowerCase().match(/[\p{L}]{3,}/gu) ?? [])
    .filter((word) => !stopWords.has(word))
  const counts = new Map<string, number>()
  for (const word of terms(text)) counts.set(word, (counts.get(word) ?? 0) + 1)
  const top = [...counts].sort((a, b) => b[1] - a[1]).slice(0, 5)
  const positive = text.match(/отличн|хорош|супер|любл|нравит|(?<!\p{L})рад(?!\p{L})|счаст|\bgood\b|\bgreat\b|\blove\b/giu)?.length ?? 0
  const negative = text.match(/плох|ужас|ненавиж|тревож|груст|\bbad\b|\bterrible\b|\bhate\b/giu)?.length ?? 0
  const sentiment = positive === negative ? 'Нейтральная' : positive > negative ? 'Положительная' : 'Отрицательная'
  const emotions = emotionPatterns.filter(([, pattern]) => pattern.test(text)).map(([label]) => label)
  const entities = new Set<string>()
  for (const sentence of sentences) {
    for (const match of sentence.matchAll(/(?<!\p{L})(?:\p{Lu}{2,}(?!\p{L})|\p{Lu}\p{Ll}+(?:[ \t]+\p{Lu}\p{Ll}+)*)/gu)) {
      if (match.index > sentence.search(/\p{L}/u) || match[0].includes(' ') || match[0] === match[0].toUpperCase()) entities.add(match[0])
    }
  }
  const related = new Set<string>()
  for (const sentence of sentences) {
    const words = new Set(terms(sentence))
    const topics = top.map(([word]) => word).filter((word) => words.has(word))
    if (topics.length >= 2) related.add(topics.slice(0, 2).join(' ↔ '))
  }
  const overview = model === 'emotion'
    ? { title: 'Найденные эмоции', lines: emotions.length ? emotions : ['Нет явных признаков эмоций'] }
    : model === 'ner'
      ? { title: 'Найденные имена и названия', lines: [...entities].slice(0, 8) }
      : { title: 'Тональность', lines: [sentiment] }
  return [
    { title: 'Основные темы', lines: top.map(([word]) => word) },
    overview,
    { title: 'Ключевые цитаты', lines: sentences.slice(0, 3).map((line) => line.slice(0, 240)) },
    { title: 'Связи между темами', lines: [...related].slice(0, 5) },
    { title: 'Частотность упоминаний', lines: top.map(([word, count]) => `${word} · ${count}`) },
  ]
}

export async function readDocument(file: File) {
  if (file.size > 5_000_000) throw new Error('Файл должен занимать не больше 5 МБ.')
  if (/\.(txt|csv)$/i.test(file.name)) return (await file.text()).trim()
  let expandedSize = 0
  const documents = unzipSync(new Uint8Array(await file.arrayBuffer()), {
    filter: ({ name, originalSize }) => {
      if (!/^(word\/document|xl\/sharedStrings|xl\/worksheets\/sheet\d+)\.xml$/.test(name)) return false
      expandedSize += originalSize
      if (expandedSize > 15_000_000) throw new Error('Документ слишком большой для анализа.')
      return true
    },
  })
  const parser = new DOMParser()
  const parse = (bytes: Uint8Array) => {
    const document = parser.parseFromString(strFromU8(bytes), 'application/xml')
    if (document.querySelector('parsererror')) throw new Error('Повреждённый документ.')
    return document
  }
  const content = (element: Element) => Array.from(element.getElementsByTagNameNS('*', 't'), (node) => node.textContent).join('')
  if (/\.docx$/i.test(file.name)) {
    const bytes = documents['word/document.xml']
    if (!bytes) throw new Error('Не удалось прочитать DOCX.')
    return Array.from(parse(bytes).getElementsByTagNameNS('*', 'p'), content).join('\n').trim()
  }
  const shared = documents['xl/sharedStrings.xml']
  const strings = shared ? Array.from(parse(shared).getElementsByTagNameNS('*', 'si'), content) : []
  const sheets = Object.entries(documents).filter(([name]) => name.startsWith('xl/worksheets/'))
  if (!sheets.length) throw new Error('Не удалось прочитать XLSX.')
  return sheets.flatMap(([, bytes]) => Array.from(parse(bytes).getElementsByTagNameNS('*', 'c'), (cell) => {
    const value = cell.getElementsByTagNameNS('*', 'v')[0]?.textContent ?? ''
    if (cell.getAttribute('t') === 's') return strings[Number(value)] ?? ''
    if (cell.getAttribute('t') === 'inlineStr') return content(cell)
    return value
  })).join('\n').trim()
}
