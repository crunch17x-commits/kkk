import assert from 'node:assert/strict'
import test from 'node:test'
import { parseInvoiceText } from '../lib/parsing/invoice-parser'
import { reconcileVisionDraft } from '../lib/parsing/vision-draft'

const rows = 'Description Qty Rate Amount\nAa item 2 10.00 20.00\nBb item 1 30.00 30.00\nSubtotal 50.00\nGrand Total 50.00'
const field = <T>(value: T) => ({ value, confidence: 1, source: 'VISION' as const })

test('a partial Gemini result does not erase OCR rows or totals', () => {
  const merged = reconcileVisionDraft(parseInvoiceText(rows), {
    documentType: 'PRINTED', supplier: {}, invoice: {}, totals: {}, warnings: [],
    items: [{ description: field('Aa item') }],
  })
  assert.equal(merged.items.length, 2)
  assert.equal(merged.subtotal_minor, 5000)
  assert.equal(merged.grand_total_minor, 5000)
})

test('column order follows the header and missing figures stay missing', () => {
  const swapped = parseInvoiceText('Particulars Rate Qty Amount\nSoap 25.00 4 100.00').items[0]
  assert.deepEqual([swapped.quantity, swapped.unit_price_minor], [4, 2500])
  const bare = parseInvoiceText('Particulars Qty Rate Amount\nSoap 600').items[0]
  assert.deepEqual([bare.quantity, bare.unit_price_minor], [0, 0])
})

test('Nepali headers and digits are parsed', () => {
  const draft = parseInvoiceText('विवरण परिमाण दर रकम\nचामल १० १००.०० १०००.००\nजम्मा १०००.००')
  assert.equal(draft.items[0].quantity, 10)
  assert.equal(draft.grand_total_minor, 100000)
})
