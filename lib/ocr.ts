import fs from 'node:fs'
import path from 'node:path'
import sharp from 'sharp'
import { createWorker } from 'tesseract.js'
import * as pdfjs from 'pdfjs-dist/legacy/build/pdf.mjs'
import { createCanvas } from '@napi-rs/canvas'

export interface ExtractedPage {
  pageNumber: number
  method: 'pdf-text' | 'ocr'
  text: string
}

export interface ExtractionResult {
  pages: ExtractedPage[]
  rawText: string
  engine: string
  pageCount: number
  confidence: number | null
  notes: string[]
  diagnostics?: ImageDiagnostics
  candidates?: OcrCandidate[]
  visionImage?: Buffer
  debugArtifacts?: Record<string, string>
}

export interface ImageDiagnostics {
  width: number
  height: number
  blur: number
  brightness: number
  contrast: number
  screenPatternScore: number
  skewAngle: number | null
  boundaryConfidence: number
  perspectiveConfidence: number
}

export interface OcrCandidate {
  variant: string
  psm: OcrPsm
  text: string
  confidence: number
  layoutScore: number
  score: number
}

const TESSDATA_LOCAL = path.join(process.cwd(), 'assets', 'tessdata')
const MAX_OCR_PAGES = 8
const MIN_DIGITAL_TEXT_CHARS = 40
const PDF_RENDER_SCALE = 3.5 // about 250 DPI, so small digits survive

/** A text layer is trusted only if it is readable and is not a thin caption over a scanned page. */
export function isReliablePageText(text: string, hasImage: boolean): boolean {
  const compact = text.replace(/\s+/g, '')
  if (compact.length < MIN_DIGITAL_TEXT_CHARS) return false
  const garbled = compact.match(/[\uFFFD\u0000-\u001F\uE000-\uF8FF]/g)?.length ?? 0
  if (garbled / compact.length > 0.02) return false
  const figures = compact.match(/[0-9०-९]+[.,][0-9०-९]{2}/g)?.length ?? 0
  return !hasImage || (compact.length >= 200 && figures >= 2)
}

/* ------------------------------------------------------------------ */
/* Shared Tesseract worker                                             */
/* ------------------------------------------------------------------ */

interface WorkerState {
  worker: Awaited<ReturnType<typeof createWorker>> | null
  chain: Promise<unknown>
}

declare global {
  // eslint-disable-next-line no-var
  var __psOcrWorker: WorkerState | undefined
}

function workerState(): WorkerState {
  if (!globalThis.__psOcrWorker) {
    globalThis.__psOcrWorker = { worker: null, chain: Promise.resolve() }
  }
  return globalThis.__psOcrWorker
}

async function getWorker() {
  const state = workerState()
  if (!state.worker) {
    const langPath = ['eng', 'nep'].every((lang) => fs.existsSync(path.join(TESSDATA_LOCAL, `${lang}.traineddata.gz`)))
      ? TESSDATA_LOCAL
      : 'https://tessdata.projectnaptha.com/4.0.0'
    state.worker = await createWorker(['eng', 'nep'], 1, {
      langPath,
      cachePath: path.join(process.cwd(), '.data', 'tess-cache'),
    })
  }
  return state.worker
}

/** Page segmentation modes: 6 reads table rows in order, 4 handles banners. */
export type OcrPsm = '3' | '4' | '6' | '11'

function scoreTextLayout(data: Awaited<ReturnType<Awaited<ReturnType<typeof createWorker>>['recognize']>>['data']): number {
  const lines = data.blocks?.flatMap((block) =>
    block.paragraphs.flatMap((paragraph) => paragraph.lines),
  ) ?? []
  const words = lines.flatMap((line, lineIndex) =>
    line.words
      .filter((word) => /[0-9०-९]/.test(word.text))
      .map((word) => ({ lineIndex, center: (word.bbox.x0 + word.bbox.x1) / 2 })),
  )
  const width = Math.max(1, ...lines.map((line) => line.bbox.x1))
  const columns = new Map<number, Set<number>>()
  for (const word of words) {
    const column = Math.round((word.center / width) * 32)
    const rows = columns.get(column) ?? new Set<number>()
    rows.add(word.lineIndex)
    columns.set(column, rows)
  }
  const repeatedColumns = [...columns.values()].filter((rows) => rows.size >= 2).length
  const numericRows = lines.filter((line) => line.words.filter((word) => /[0-9०-९]/.test(word.text)).length >= 2).length
  return Math.min(10, numericRows * 0.5 + repeatedColumns * 0.6 + Math.min(lines.length, 20) * 0.03)
}

async function ocrImage(buffer: Buffer, psm: OcrPsm): Promise<{ text: string; confidence: number; layoutScore: number }> {
  const state = workerState()
  const task = state.chain.then(async () => {
    try {
      const worker = await getWorker()
      await worker.setParameters({ tessedit_pageseg_mode: psm as never })
      const { data } = await worker.recognize(buffer, {}, { blocks: true })
      return {
        text: data.text ?? '',
        confidence: data.confidence ?? 0,
        layoutScore: scoreTextLayout(data),
      }
    } catch (error) {
      // A crashed worker cannot be reused; drop it so the next call starts clean.
      const broken = state.worker
      state.worker = null
      try {
        await broken?.terminate()
      } catch {
        // ignore termination errors
      }
      throw error
    }
  })
  state.chain = task.catch(() => undefined)
  return task
}

/* ------------------------------------------------------------------ */
/* Image preprocessing                                                 */
/* ------------------------------------------------------------------ */

/** 'plain' keeps every stroke and dot, as a second opinion on the cleaned image. */
export type ImageVariant = 'clean' | 'plain' | 'adaptive' | 'screen' | 'original'

async function preprocessImage(input: Buffer, variant: ImageVariant = 'clean'): Promise<Buffer> {
  const image = sharp(input, { failOn: 'none' }).rotate()
  const meta = await image.metadata()
  const width = meta.width ?? 0
  let pipeline = image.flatten({ background: '#ffffff' }).grayscale()
  if (width > 0 && width < 1600) {
    pipeline = pipeline.resize({ width: 1600 })
  } else if (width > 3200) {
    pipeline = pipeline.resize({ width: 2600 })
  }
  if (variant === 'original') return image.png().toBuffer()
  if (variant === 'plain') return pipeline.normalize().png().toBuffer()
  if (variant === 'adaptive') return adaptiveThreshold(await pipeline.normalize().toBuffer())
  if (variant === 'screen') return pipeline.normalize().median(1).sharpen({ sigma: 0.7 }).png().toBuffer()
  const { data, info } = await pipeline.toColourspace('b-w').raw().toBuffer({ resolveWithObject: true })

  // Lines are removed before sharpening, which would leave halos behind them.
  return sharp(removeRuledLines(data, info.width, info.height), {
    raw: { width: info.width, height: info.height, channels: 1 },
  })
    .linear(1.12, -8)
    .median(3)
    .sharpen({ sigma: 1.2 })
    .png()
    .toBuffer()
}

async function adaptiveThreshold(input: Buffer): Promise<Buffer> {
  const { data, info } = await sharp(input).greyscale().raw().toBuffer({ resolveWithObject: true })
  const { width, height } = info
  const stride = width + 1
  const integral = new Float64Array((width + 1) * (height + 1))
  for (let y = 1; y <= height; y += 1) {
    let rowSum = 0
    for (let x = 1; x <= width; x += 1) {
      rowSum += data[(y - 1) * width + x - 1]
      integral[y * stride + x] = integral[(y - 1) * stride + x] + rowSum
    }
  }

  const radius = Math.max(12, Math.round(width / 80))
  const output = Buffer.alloc(width * height)
  for (let y = 0; y < height; y += 1) {
    const top = Math.max(0, y - radius)
    const bottom = Math.min(height, y + radius + 1)
    for (let x = 0; x < width; x += 1) {
      const left = Math.max(0, x - radius)
      const right = Math.min(width, x + radius + 1)
      const sum =
        integral[bottom * stride + right] -
        integral[top * stride + right] -
        integral[bottom * stride + left] +
        integral[top * stride + left]
      const mean = sum / ((bottom - top) * (right - left))
      output[y * width + x] = data[y * width + x] < mean - 7 ? 0 : 255
    }
  }
  return sharp(output, { raw: { width, height, channels: 1 } }).png().toBuffer()
}

interface Point {
  x: number
  y: number
}

interface DocumentDetection {
  corners: [Point, Point, Point, Point] | null
  confidence: number
  skewAngle: number | null
}

function fitLine(points: Point[]): { slope: number; intercept: number; fit: number } | null {
  if (points.length < 20) return null
  const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length
  const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length
  let covariance = 0
  let variance = 0
  let total = 0
  for (const point of points) {
    covariance += (point.x - meanX) * (point.y - meanY)
    variance += (point.x - meanX) ** 2
    total += (point.y - meanY) ** 2
  }
  if (variance < 1) return null
  const slope = covariance / variance
  return {
    slope,
    intercept: meanY - slope * meanX,
    fit: total > 0 ? Math.max(0, 1 - (total - covariance * covariance / variance) / total) : 1,
  }
}

function intersect(
  first: { slope: number; intercept: number },
  second: { slope: number; intercept: number },
): Point | null {
  // First line is x = slope*y + intercept, second is y = slope*x + intercept.
  const denominator = 1 - first.slope * second.slope
  if (Math.abs(denominator) < 0.05) return null
  const x = (first.slope * second.intercept + first.intercept) / denominator
  return { x, y: second.slope * x + second.intercept }
}

async function detectDocument(input: Buffer): Promise<DocumentDetection> {
  const metadata = await sharp(input).metadata()
  const originalWidth = metadata.width ?? 0
  const originalHeight = metadata.height ?? 0
  const { data, info } = await sharp(input, { failOn: 'none' })
    .resize({ width: 512, height: 512, fit: 'inside', withoutEnlargement: true })
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true })
  const { width, height } = info
  const border: number[] = []
  for (let x = 0; x < width; x += 1) {
    border.push(data[x], data[(height - 1) * width + x])
  }
  for (let y = 1; y < height - 1; y += 1) {
    border.push(data[y * width], data[y * width + width - 1])
  }
  border.sort((a, b) => a - b)
  const background = border[Math.floor(border.length / 2)]
  const center = data[Math.floor(height / 2) * width + Math.floor(width / 2)]
  const contrast = Math.abs(center - background)
  if (contrast < 24) return { corners: null, confidence: 0, skewAngle: null }
  const isDocumentPixel = (value: number) => center > background ? value > background + 18 : value < background - 18
  const rowEdges: Array<{ y: number; left: number; right: number; count: number }> = []
  for (let y = 0; y < height; y += 1) {
    let left = width
    let right = -1
    let count = 0
    for (let x = 0; x < width; x += 1) {
      if (!isDocumentPixel(data[y * width + x])) continue
      left = Math.min(left, x)
      right = x
      count += 1
    }
    if (count >= width * 0.14) rowEdges.push({ y, left, right, count })
  }
  const columnEdges: Array<{ x: number; top: number; bottom: number; count: number }> = []
  for (let x = 0; x < width; x += 1) {
    let top = height
    let bottom = -1
    let count = 0
    for (let y = 0; y < height; y += 1) {
      if (!isDocumentPixel(data[y * width + x])) continue
      top = Math.min(top, y)
      bottom = y
      count += 1
    }
    if (count >= height * 0.14) columnEdges.push({ x, top, bottom, count })
  }
  const leftLine = fitLine(rowEdges.map(({ y, left }) => ({ x: y, y: left })))
  const rightLine = fitLine(rowEdges.map(({ y, right }) => ({ x: y, y: right })))
  const topLine = fitLine(columnEdges.map(({ x, top }) => ({ x, y: top })))
  const bottomLine = fitLine(columnEdges.map(({ x, bottom }) => ({ x, y: bottom })))
  if (!leftLine || !rightLine || !topLine || !bottomLine) {
    return { corners: null, confidence: 0, skewAngle: null }
  }
  const topLeft = intersect(leftLine, topLine)
  const topRight = intersect(rightLine, topLine)
  const bottomRight = intersect(rightLine, bottomLine)
  const bottomLeft = intersect(leftLine, bottomLine)
  if (!topLeft || !topRight || !bottomRight || !bottomLeft) {
    return { corners: null, confidence: 0, skewAngle: null }
  }
  const scaleX = originalWidth / width
  const scaleY = originalHeight / height
  const corners = [topLeft, topRight, bottomRight, bottomLeft].map((point) => ({
    x: point.x * scaleX,
    y: point.y * scaleY,
  })) as [Point, Point, Point, Point]
  const area = Math.abs(
    corners.reduce((sum, point, index) => {
      const next = corners[(index + 1) % corners.length]
      return sum + point.x * next.y - next.x * point.y
    }, 0) / 2,
  )
  const imageArea = originalWidth * originalHeight
  const areaRatio = area / imageArea
  const withinImage = corners.every(
    (point) =>
      point.x >= -originalWidth * 0.03 &&
      point.y >= -originalHeight * 0.03 &&
      point.x <= originalWidth * 1.03 &&
      point.y <= originalHeight * 1.03,
  )
  const topLength = Math.hypot(topRight.x - topLeft.x, topRight.y - topLeft.y)
  const bottomLength = Math.hypot(bottomRight.x - bottomLeft.x, bottomRight.y - bottomLeft.y)
  const sideLength = Math.hypot(bottomLeft.x - topLeft.x, bottomLeft.y - topLeft.y)
  const oppositeSideLength = Math.hypot(bottomRight.x - topRight.x, bottomRight.y - topRight.y)
  const aspect = topLength / Math.max(1, sideLength)
  const edgeRatio = Math.max(topLength, bottomLength, sideLength, oppositeSideLength) /
    Math.max(1, Math.min(topLength, bottomLength, sideLength, oppositeSideLength))
  const crossProducts = corners.map((point, index) => {
    const next = corners[(index + 1) % corners.length]
    const afterNext = corners[(index + 2) % corners.length]
    return (next.x - point.x) * (afterNext.y - next.y) - (next.y - point.y) * (afterNext.x - next.x)
  })
  const convex = crossProducts.every((value) => value > 0) || crossProducts.every((value) => value < 0)
  const confidence = Math.min(1, contrast / 80) *
    Math.min(leftLine.fit, rightLine.fit, topLine.fit, bottomLine.fit) *
    Math.min(1, rowEdges.length / (height * 0.35)) *
    Math.min(1, columnEdges.length / (width * 0.35))
  if (!withinImage || !convex || edgeRatio > 2.5 || areaRatio < 0.25 || areaRatio > 0.97 || aspect < 0.35 || aspect > 2.8 || confidence < 0.48) {
    return { corners: null, confidence: Math.max(0, Math.min(1, confidence)), skewAngle: null }
  }
  const skewAngle = Math.atan2(topRight.y - topLeft.y, topRight.x - topLeft.x) * 180 / Math.PI
  return { corners, confidence, skewAngle }
}

function solveLinearSystem(matrix: number[][], values: number[]): number[] | null {
  const size = values.length
  const rows = matrix.map((row, index) => [...row, values[index]])
  for (let column = 0; column < size; column += 1) {
    let pivot = column
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) pivot = row
    }
    if (Math.abs(rows[pivot][column]) < 1e-10) return null
    ;[rows[column], rows[pivot]] = [rows[pivot], rows[column]]
    const divisor = rows[column][column]
    for (let item = column; item <= size; item += 1) rows[column][item] /= divisor
    for (let row = 0; row < size; row += 1) {
      if (row === column) continue
      const factor = rows[row][column]
      for (let item = column; item <= size; item += 1) rows[row][item] -= factor * rows[column][item]
    }
  }
  return rows.map((row) => row[size])
}

async function warpPerspective(input: Buffer, corners: [Point, Point, Point, Point]): Promise<Buffer> {
  const [topLeft, topRight, bottomRight, bottomLeft] = corners
  const outputWidth = Math.round(
    (Math.hypot(topRight.x - topLeft.x, topRight.y - topLeft.y) +
      Math.hypot(bottomRight.x - bottomLeft.x, bottomRight.y - bottomLeft.y)) / 2,
  )
  const outputHeight = Math.round(
    (Math.hypot(bottomLeft.x - topLeft.x, bottomLeft.y - topLeft.y) +
      Math.hypot(bottomRight.x - topRight.x, bottomRight.y - topRight.y)) / 2,
  )
  if (outputWidth < 32 || outputHeight < 32 || outputWidth * outputHeight > 12_000_000) {
    throw new Error('Detected document geometry is outside safe correction limits.')
  }
  const destination = [
    { x: 0, y: 0 },
    { x: outputWidth - 1, y: 0 },
    { x: outputWidth - 1, y: outputHeight - 1 },
    { x: 0, y: outputHeight - 1 },
  ]
  const matrix: number[][] = []
  const values: number[] = []
  for (let index = 0; index < 4; index += 1) {
    const { x: u, y: v } = destination[index]
    const { x, y } = corners[index]
    matrix.push([u, v, 1, 0, 0, 0, -x * u, -x * v])
    values.push(x)
    matrix.push([0, 0, 0, u, v, 1, -y * u, -y * v])
    values.push(y)
  }
  const transform = solveLinearSystem(matrix, values)
  if (!transform) throw new Error('Could not solve document perspective transform.')
  const { data, info } = await sharp(input, { failOn: 'none' }).ensureAlpha().raw().toBuffer({ resolveWithObject: true })
  const output = Buffer.alloc(outputWidth * outputHeight * info.channels)
  for (let y = 0; y < outputHeight; y += 1) {
    for (let x = 0; x < outputWidth; x += 1) {
      const denominator = transform[6] * x + transform[7] * y + 1
      const sourceX = (transform[0] * x + transform[1] * y + transform[2]) / denominator
      const sourceY = (transform[3] * x + transform[4] * y + transform[5]) / denominator
      const x0 = Math.max(0, Math.min(info.width - 1, Math.floor(sourceX)))
      const y0 = Math.max(0, Math.min(info.height - 1, Math.floor(sourceY)))
      const x1 = Math.min(info.width - 1, x0 + 1)
      const y1 = Math.min(info.height - 1, y0 + 1)
      const dx = Math.max(0, Math.min(1, sourceX - x0))
      const dy = Math.max(0, Math.min(1, sourceY - y0))
      const destinationOffset = (y * outputWidth + x) * info.channels
      for (let channel = 0; channel < info.channels; channel += 1) {
        const topLeftValue = data[(y0 * info.width + x0) * info.channels + channel]
        const topRightValue = data[(y0 * info.width + x1) * info.channels + channel]
        const bottomLeftValue = data[(y1 * info.width + x0) * info.channels + channel]
        const bottomRightValue = data[(y1 * info.width + x1) * info.channels + channel]
        output[destinationOffset + channel] = Math.round(
          topLeftValue * (1 - dx) * (1 - dy) +
            topRightValue * dx * (1 - dy) +
            bottomLeftValue * (1 - dx) * dy +
            bottomRightValue * dx * dy,
        )
      }
    }
  }
  return sharp(output, { raw: { width: outputWidth, height: outputHeight, channels: info.channels } }).png().toBuffer()
}

async function cropDocument(input: Buffer, corners: [Point, Point, Point, Point] | null): Promise<Buffer> {
  if (!corners) return input
  const metadata = await sharp(input).metadata()
  const imageWidth = metadata.width ?? 0
  const imageHeight = metadata.height ?? 0
  const left = Math.max(0, Math.floor(Math.min(...corners.map((point) => point.x))))
  const top = Math.max(0, Math.floor(Math.min(...corners.map((point) => point.y))))
  const right = Math.min(imageWidth, Math.ceil(Math.max(...corners.map((point) => point.x))))
  const bottom = Math.min(imageHeight, Math.ceil(Math.max(...corners.map((point) => point.y))))
  if (right <= left || bottom <= top) return input
  return sharp(input).extract({ left, top, width: right - left, height: bottom - top }).png().toBuffer()
}

async function assessImage(input: Buffer, detection: DocumentDetection): Promise<ImageDiagnostics> {
  const metadata = await sharp(input).metadata()
  const { data, info } = await sharp(input, { failOn: 'none' })
    .resize({ width: 512, height: 512, fit: 'inside', withoutEnlargement: true })
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true })
  let sum = 0
  let sumSquares = 0
  let laplacianSum = 0
  let laplacianSquares = 0
  let periodicDot = 0
  let periodicFirstSquares = 0
  let periodicSecondSquares = 0
  let periodicSamples = 0
  let count = 0
  for (let y = 1; y < info.height - 1; y += 1) {
    for (let x = 1; x < info.width - 1; x += 1) {
      const index = y * info.width + x
      const value = data[index]
      sum += value
      sumSquares += value * value
      const laplacian = data[index - 1] + data[index + 1] + data[index - info.width] + data[index + info.width] - 4 * value
      laplacianSum += laplacian
      laplacianSquares += laplacian * laplacian
      count += 1
      if (x + 3 < info.width) {
        const first = data[index + 1] - value
        const second = data[index + 3] - data[index + 2]
        periodicDot += first * second
        periodicFirstSquares += first * first
        periodicSecondSquares += second * second
        periodicSamples += 1
      }
    }
  }

  const brightness = sum / Math.max(1, count)
  return {
    width: metadata.width ?? info.width,
    height: metadata.height ?? info.height,
    blur: Math.max(0, laplacianSquares / Math.max(1, count) - (laplacianSum / Math.max(1, count)) ** 2),
    brightness,
    contrast: Math.sqrt(Math.max(0, sumSquares / Math.max(1, count) - brightness ** 2)),
    screenPatternScore: Math.max(
      0,
      periodicDot / Math.sqrt(Math.max(1, periodicFirstSquares * periodicSecondSquares)),
    ),
    skewAngle: detection.skewAngle,
    boundaryConfidence: detection.confidence,
    perspectiveConfidence: detection.corners ? detection.confidence : 0,
  }
}

function scoreOcrText(text: string, confidence: number, layoutScore: number): number {
  const normalized = text.toLowerCase()
  const anchors = [
    /invoice|bill\s*(?:no|number)|बिल/,
    /date|pan|vat|tax|मिति/,
    /particular|description|item|product|विवरण/,
    /qty|quantity|rate|amount|परिमाण|दर|रकम/,
    /subtotal|sub\s*total|taxable|जम्मा/,
    /grand\s*total|total\s*amount|कुल/,
  ].filter((pattern) => pattern.test(normalized)).length
  const numericValues = text.match(/[0-9०-९]+(?:[.,][0-9०-९]+)?/g)?.length ?? 0
  const rows = text.split(/\r?\n/).filter((line) => /[0-9०-९]/.test(line) && line.trim().length > 8).length
  return confidence * 0.2 +
    Math.min(text.trim().length, 1200) / 1200 * 20 +
    anchors * 5 +
    Math.min(numericValues, 20) * 0.8 +
    Math.min(rows, 12) * 1.5 +
    layoutScore
}

async function saveDebugImages(
  filePath: string,
  original: Buffer,
  detected: DocumentDetection,
  cropped: Buffer,
  document: Buffer,
  variants: Record<string, Buffer>,
): Promise<Record<string, string>> {
  if (process.env.OCR_DEBUG !== '1') return {}
  const directory = path.join(process.cwd(), '.data', 'ocr-debug')
  await fs.promises.mkdir(directory, { recursive: true })
  const prefix = path.basename(filePath).replace(/[^a-zA-Z0-9._-]/g, '_')
  const artifacts: Record<string, string> = {}
  const save = async (label: string, buffer: Buffer) => {
    const target = path.join(directory, `${prefix}-${label}.png`)
    await fs.promises.writeFile(target, buffer)
    artifacts[label] = target
  }
  await save('original', original)
  let boundary = original
  if (detected.corners) {
    const metadata = await sharp(original).metadata()
    const points = detected.corners.map((point) => `${point.x},${point.y}`).join(' ')
    const svg = Buffer.from(
      `<svg width="${metadata.width}" height="${metadata.height}" xmlns="http://www.w3.org/2000/svg"><polygon points="${points}" fill="none" stroke="#ff1744" stroke-width="8"/></svg>`,
    )
    boundary = await sharp(original).composite([{ input: svg }]).png().toBuffer()
  }
  await save('boundaries', boundary)
  await save('cropped', cropped)
  await save('perspective-corrected', document)
  for (const [label, buffer] of Object.entries(variants)) await save(label, buffer)
  return artifacts
}

async function extractSingleImage(buffer: Buffer, psm: OcrPsm, variant: ImageVariant): Promise<ExtractionResult> {
  const prepared = await preprocessImage(buffer, variant)
  const result = await ocrImage(prepared, psm)
  const text = result.text.trim()
  return {
    pages: [{ pageNumber: 1, method: 'ocr', text }],
    rawText: text,
    engine: 'sharp + tesseract.js',
    pageCount: 1,
    confidence: result.confidence,
    notes: text.length === 0 ? ['No text could be recognised in this image.'] : [],
  }
}

/**
 * Whitens long, thin horizontal and vertical strokes (table borders and the
 * boxes around VAT/PAN digits), which otherwise make Tesseract drop table rows
 * or read box edges as characters. Thick letterhead strokes are kept.
 */
function removeRuledLines(pixels: Buffer, width: number, height: number): Buffer {
  const out = Buffer.from(pixels)
  const minLength = Math.round(width / 40)
  const size = Math.round(width / 320) + 1
  const dark = (index: number) => pixels[index] < 200

  // Marks every dark square of `size` pixels: only thick strokes contain one.
  const thick = new Uint8Array(pixels.length)
  const run = new Uint16Array(width)
  for (let y = 0; y < height; y += 1) {
    let columns = 0
    for (let x = 0; x < width; x += 1) {
      run[x] = dark(y * width + x) ? run[x] + 1 : 0
      columns = run[x] >= size ? columns + 1 : 0
      if (columns < size) continue
      for (let dy = 0; dy < size; dy += 1) {
        const row = (y - dy) * width
        thick.fill(1, row + x - size + 1, row + x + 1)
      }
    }
  }

  // Also clears one pixel around the stroke to remove its soft edges.
  const erase = (x: number, y: number) => {
    for (let ny = Math.max(0, y - 1); ny <= Math.min(height - 1, y + 1); ny += 1) {
      for (let nx = Math.max(0, x - 1); nx <= Math.min(width - 1, x + 1); nx += 1) {
        if (!thick[ny * width + nx]) out[ny * width + nx] = 255
      }
    }
  }

  const scan = (lanes: number, length: number, toXY: (lane: number, i: number) => [number, number]) => {
    for (let lane = 0; lane < lanes; lane += 1) {
      let start = 0
      for (let i = 0; i <= length; i += 1) {
        if (i < length) {
          const [x, y] = toXY(lane, i)
          if (dark(y * width + x)) continue
        }
        if (i - start >= minLength) {
          for (let k = start; k < i; k += 1) {
            const [x, y] = toXY(lane, k)
            if (!thick[y * width + x]) erase(x, y)
          }
        }
        start = i + 1
      }
    }
  }

  scan(height, width, (y, x) => [x, y]) // horizontal lines
  scan(width, height, (x, y) => [x, y]) // vertical lines
  return out
}

/* ------------------------------------------------------------------ */
/* PDF helpers                                                         */
/* ------------------------------------------------------------------ */

interface PdfTextItem {
  str?: string
  transform?: number[]
}

/**
 * Rebuilds visual lines from PDF text items using their baseline transform so
 * that invoice tables keep row structure instead of running together.
 */
function pdfItemsToLines(items: PdfTextItem[]): string {
  const rows: Array<{ y: number; x: number; str: string }> = []
  for (const item of items) {
    if (typeof item.str !== 'string' || item.str.trim() === '') continue
    const transform = item.transform ?? [1, 0, 0, 1, 0, 0]
    rows.push({ y: Math.round(transform[5]), x: transform[4] ?? 0, str: item.str })
  }
  rows.sort((a, b) => (Math.abs(a.y - b.y) > 3 ? b.y - a.y : a.x - b.x))
  const lines: string[] = []
  let currentY: number | null = null
  let current: string[] = []
  for (const row of rows) {
    if (currentY === null || Math.abs(row.y - currentY) <= 3) {
      if (currentY === null) currentY = row.y
      current.push(row.str)
    } else {
      lines.push(current.join(' ').replace(/\s+/g, ' ').trim())
      current = [row.str]
      currentY = row.y
    }
  }
  if (current.length > 0) lines.push(current.join(' ').replace(/\s+/g, ' ').trim())
  return lines.filter(Boolean).join('\n')
}

async function extractFromPdf(buffer: Buffer, psm: OcrPsm, variant: ImageVariant): Promise<ExtractionResult> {
  const loadingTask = pdfjs.getDocument({
    data: new Uint8Array(buffer),
    useSystemFonts: true,
    disableFontFace: true,
  })
  const pdf = await loadingTask.promise
  const pages: ExtractedPage[] = []
  const notes: string[] = []
  let confidence: number | null = null
  const ocrCount = { value: 0 }

  try {
    for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber += 1) {
      const page = await pdf.getPage(pageNumber)
      const content = await page.getTextContent()
      const digitalText = pdfItemsToLines(content.items as PdfTextItem[])
      const operators = await page.getOperatorList()
      const hasImage = operators.fnArray.includes(pdfjs.OPS.paintImageXObject)

      if (isReliablePageText(digitalText, hasImage)) {
        pages.push({ pageNumber, method: 'pdf-text', text: digitalText })
      } else if (ocrCount.value >= MAX_OCR_PAGES) {
        pages.push({ pageNumber, method: 'ocr', text: '' })
      } else {
        ocrCount.value += 1
        const viewport = page.getViewport({ scale: PDF_RENDER_SCALE })
        const canvas = createCanvas(Math.ceil(viewport.width), Math.ceil(viewport.height))
        const context = canvas.getContext('2d')
        await page.render({ canvas: canvas as unknown as HTMLCanvasElement, canvasContext: context as unknown as CanvasRenderingContext2D, viewport }).promise
        const png = canvas.toBuffer('image/png')
        const result = await ocrImage(await preprocessImage(png, variant), psm)
        pages.push({ pageNumber, method: 'ocr', text: result.text.trim() })
        confidence = confidence === null ? result.confidence : Math.min(confidence, result.confidence)
      }
      page.cleanup()
    }
  } finally {
    await loadingTask.destroy()
  }

  if (ocrCount.value >= MAX_OCR_PAGES && pdf.numPages > MAX_OCR_PAGES) {
    notes.push(`Only the first ${MAX_OCR_PAGES} scanned pages were OCR processed.`)
  }
  const rawText = pages
    .filter((p) => p.text)
    .map((p) => (pages.length > 1 ? `--- Page ${p.pageNumber} ---\n${p.text}` : p.text))
    .join('\n\n')
  return {
    pages,
    rawText,
    engine: ocrCount.value > 0 ? 'pdfjs + tesseract.js' : 'pdfjs (embedded text)',
    pageCount: pdf.numPages,
    confidence,
    notes,
  }
}

async function extractFromImage(buffer: Buffer, filePath: string): Promise<ExtractionResult> {
  const original = await sharp(buffer, { failOn: 'none' }).rotate().png().toBuffer()
  const detection = await detectDocument(original)
  const diagnostics = await assessImage(original, detection)
  const notes: string[] = []
  const cropped = await cropDocument(original, detection.corners)
  let document: Buffer = original
  if (detection.corners && detection.confidence >= 0.58) {
    try {
      document = await warpPerspective(original, detection.corners)
    } catch (error) {
      notes.push(`Document perspective correction was skipped: ${error instanceof Error ? error.message : 'unknown error'}`)
      console.warn('[ocr] Perspective correction skipped:', error)
    }
  } else {
    notes.push('Document boundaries were not confidently detected; the original image was retained.')
  }

  const configs: Array<{ source: 'original' | 'corrected' | 'rotated'; variant: ImageVariant; psm: OcrPsm }> = [
    { source: 'original', variant: 'original', psm: '3' },
    { source: 'original', variant: 'original', psm: '6' },
    { source: 'corrected', variant: 'plain', psm: '4' },
    { source: 'corrected', variant: 'plain', psm: '6' },
  ]
  if (
    diagnostics.brightness < 95 ||
    diagnostics.brightness > 220 ||
    diagnostics.contrast < 65
  ) {
    configs.push(
      { source: 'corrected', variant: 'adaptive', psm: '6' },
      { source: 'corrected', variant: 'adaptive', psm: '11' },
    )
  }
  if (diagnostics.screenPatternScore > 0.3) {
    configs.push({ source: 'corrected', variant: 'screen', psm: '6' })
  }
  if (diagnostics.blur < 180 || diagnostics.boundaryConfidence > 0.72) {
    configs.push({ source: 'corrected', variant: 'clean', psm: '6' })
  }
  if (diagnostics.contrast < 55) {
    configs.push(
      { source: 'rotated', variant: 'plain', psm: '3' },
      { source: 'rotated', variant: 'plain', psm: '6' },
    )
  }
  const rotated = diagnostics.contrast < 55 ? await sharp(original).rotate(90).png().toBuffer() : original
  const prepared = new Map<string, Buffer>()
  const candidates: OcrCandidate[] = []
  const debugVariants: Record<string, Buffer> = {}
  for (const config of configs) {
    const source = config.source === 'original' ? original : config.source === 'rotated' ? rotated : document
    const key = `${config.source}-${config.variant}`
    let image = prepared.get(key)
    if (!image) {
      image = await preprocessImage(source, config.variant)
      prepared.set(key, image)
      if (config.variant !== 'original') {
        const label = config.variant === 'plain'
          ? 'enhanced-grayscale'
          : config.variant === 'clean'
            ? 'sharpened'
            : config.variant === 'screen'
              ? 'screen-filtered'
              : 'thresholded'
        debugVariants[label] = image
      }
    }
    const result = await ocrImage(image, config.psm)
    const text = result.text.trim()
    candidates.push({
      variant: `${config.source}-${config.variant}`,
      psm: config.psm,
      text,
      confidence: result.confidence,
      layoutScore: result.layoutScore,
      score: scoreOcrText(text, result.confidence, result.layoutScore),
    })
  }
  const best = candidates.reduce((selected, candidate) => candidate.score > selected.score ? candidate : selected)
  const bestOriginal = candidates
    .filter((candidate) => candidate.variant === 'original-original')
    .reduce((selected, candidate) => candidate.score > selected.score ? candidate : selected)
  const bestCorrected = candidates
    .filter((candidate) => candidate.variant.startsWith('corrected-'))
    .reduce((selected, candidate) => candidate.score > selected.score ? candidate : selected)
  const visionImage =
    detection.corners && detection.confidence >= 0.58 && bestCorrected.score >= bestOriginal.score - 3
      ? document
      : original
  const text = best.text
  if (process.env.OCR_DEBUG === '1') {
    if (!debugVariants['enhanced-grayscale']) debugVariants['enhanced-grayscale'] = await preprocessImage(document, 'plain')
    if (!debugVariants.sharpened) debugVariants.sharpened = await preprocessImage(document, 'clean')
    if (!debugVariants.thresholded) debugVariants.thresholded = await preprocessImage(document, 'adaptive')
    if (diagnostics.screenPatternScore > 0.3 && !debugVariants['screen-filtered']) {
      debugVariants['screen-filtered'] = await preprocessImage(document, 'screen')
    }
  }
  let debugArtifacts: Record<string, string> = {}
  try {
    debugArtifacts = await saveDebugImages(filePath, original, detection, cropped, document, debugVariants)
  } catch (error) {
    console.error('[ocr] Debug image export failed:', error)
    notes.push(`Debug image export failed: ${error instanceof Error ? error.message : 'unknown error'}`)
  }
  return {
    pages: [{ pageNumber: 1, method: 'ocr', text }],
    rawText: text,
    engine: 'sharp + tesseract.js (multi-variant)',
    pageCount: 1,
    confidence: best.confidence,
    notes: text.length === 0 ? [...notes, 'No text could be recognised in this image.'] : notes,
    diagnostics,
    candidates,
    visionImage,
    debugArtifacts,
  }
}

export async function extractDocument(
  filePath: string,
  mime: string,
  options: { psm?: OcrPsm; variant?: ImageVariant } = {},
): Promise<ExtractionResult> {
  const buffer = fs.readFileSync(filePath)
  const psm = options.psm ?? '6'
  const variant = options.variant ?? 'clean'
  if (mime === 'application/pdf') {
    try {
      return await extractFromPdf(buffer, psm, variant)
    } catch (error) {
      throw new Error(
        `Could not read the PDF document: ${error instanceof Error ? error.message : 'unknown error'}`,
      )
    }
  }
  if (mime === 'image/jpeg' || mime === 'image/png') {
    if (options.psm || options.variant) return extractSingleImage(buffer, psm, variant)
    return extractFromImage(buffer, filePath)
  }
  throw new Error(`Unsupported file type: ${mime}`)
}
