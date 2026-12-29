import { itemsError } from './reconcile'
import { minorOrNull, toMinor } from '../money'
import type { ParsedInvoiceDraft } from '../types'
import type { GeminiExtraction } from '../vision'

export function fieldValue(field: unknown): unknown {
  if (!field || typeof field !== 'object') return null
  return (field as { value?: unknown }).value ?? null
}

const text = (field: unknown) => fieldValue(field) as string | null
const num = (field: unknown) => fieldValue(field) as number | null

/** Turns "083/3/30" or "29-03-083" into YYYY-MM-DD. The calendar (BS or AD) is left as written. */
export function normalizeBillDate(value: string | null): string | null {
  if (!value) return null
  const latin = value.replace(/[०-९]/g, (d) => String(d.charCodeAt(0) - 0x0966)).trim()
  const parts = latin.split(/[-/.\s]+/)
  if (parts.length !== 3 || !parts.every((part) => /^\d+$/.test(part))) return null
  const yearFirst = parts[0].length >= 3
  const [y, month, d] = yearFirst ? parts : [...parts].reverse()
  const day = d
  if (y.length < 3) return null
  const year = y.length === 3 ? `2${y}` : y
  if (Number(month) < 1 || Number(month) > 12 || Number(day) < 1 || Number(day) > 32) return null
  return `${year}-${month.padStart(2, '0')}-${day.padStart(2, '0')}`
}

export function reconcileVisionDraft(draft: ParsedInvoiceDraft, vision: GeminiExtraction,
  /** False when OCR confidence is so low that its figures should not be used as fallbacks. */
  ocrReliable = true,
): ParsedInvoiceDraft {
  const notes = [...draft.notes]
  const items = vision.items.flatMap((item) => {
    const name = text(item.description)
    const amount = num(item.amount)
    const rate = num(item.unitPrice)
    if (!name && amount === null && rate === null) return []

    // 0 means "not read": validation blocks a zero quantity and flags a zero price.
    const quantity = num(item.quantity) ?? 0
    const discount = num(item.discount) ?? 0
    const unitPrice = rate ?? (amount !== null && quantity > 0 ? (amount + discount) / quantity : 0)
    const label = name ?? 'an item'
    if (num(item.quantity) === null) notes.push(`Quantity for "${label}" is missing; enter it from the bill.`)
    if (rate === null) notes.push(quantity > 0 && amount !== null ? `Rate for "${label}" was calculated from the amount.` : `Rate for "${label}" is missing.`)
    const unsure = Object.entries(item).filter(([, f]) => f && f.value !== null && f.confidence < 0.6).map(([key]) => key)
    if (unsure.length) notes.push(`Low confidence for "${label}": ${unsure.join(', ')}.`)

    const unitPriceMinor = toMinor(unitPrice)
    const discountMinor = toMinor(discount)
    return [{
      product_name: name ?? 'Uncertain item description',
      quantity,
      unit: text(item.unit),
      unit_price_minor: unitPriceMinor,
      discount_minor: discountMinor,
      tax_rate: num(item.taxRate) ?? 0,
      net_minor: quantity > 0 ? Math.max(0, Math.round(quantity * unitPriceMinor) - discountMinor) : toMinor(amount),
    }]
  })

  notes.push(...vision.warnings)
  const total = (value: unknown, previous: number | null) =>
    minorOrNull(value as number | null) ?? (ocrReliable ? previous : null)
  const totals = {
    subtotal_minor: total(num(vision.totals.subtotal), draft.subtotal_minor),
    discount_total_minor: total(num(vision.totals.discountTotal), draft.discount_total_minor),
    tax_total_minor: total(num(vision.totals.vatAmount), draft.tax_total_minor),
    grand_total_minor: total(num(vision.totals.grandTotal), draft.grand_total_minor),
  }
  // A shorter Vision list replaces a reliable OCR list only if it matches the printed totals better.
  const useVision =
    items.length > 0 &&
    (!ocrReliable || items.length >= draft.items.length || itemsError(items, totals) + 0.005 < itemsError(draft.items, totals))
  if (useVision) notes.push('Line items were extracted with Gemini Vision.')
  else if (items.length > 0) notes.push(`Gemini returned ${items.length} rows and OCR ${draft.items.length}; OCR rows were kept. Check them.`)
  const date = text(vision.invoice.date)

  return {
    ...draft,
    invoice_number: text(vision.invoice.invoiceNumber) ?? draft.invoice_number,
    invoice_date: normalizeBillDate(date) ?? draft.invoice_date,
    supplier_name: text(vision.supplier.name) ?? draft.supplier_name,
    supplier_tax_number: text(vision.supplier.panNumber) ?? draft.supplier_tax_number,
    supplier_address: text(vision.supplier.address) ?? draft.supplier_address,
    currency: text(vision.currency) ?? draft.currency,
    ...totals,
    detected_tax_rate: null,
    items: useVision ? items : draft.items,
    notes,
  }
}
