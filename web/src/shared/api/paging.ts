/**
 * Not the shape to copy: `performance.md` forbids reading a whole collection,
 * so a new caller pages or searches on the server. The caps stop a backend that
 * ignores `skip` from looping forever.
 */

import { apiFetch } from "@/shared/api/client"

/**
 * The largest `limit` every route walked here accepts (`le=1000` on each). Above
 * it they answer 422 rather than clamping, so raising this alone turns every one
 * of these reads into a validation error: the gateway has to move first.
 */
const PAGE_SIZE = 1000
const MAX_PAGES = 100

interface Paged<T> {
  data: T[]
  count: number
}

async function walk<Page, T>(
  path: string,
  params: Record<string, string> | undefined,
  rowsOf: (page: Page) => T[],
): Promise<T[]> {
  // Appended after the paging pair rather than merged with it, so every
  // existing caller's URL is unchanged.
  const extra = params ? `&${new URLSearchParams(params)}` : ""
  const all: T[] = []
  for (let page = 0; page < MAX_PAGES; page += 1) {
    const body = await apiFetch<Page>(
      `${path}?skip=${page * PAGE_SIZE}&limit=${PAGE_SIZE}${extra}`,
    )
    const rows = rowsOf(body)
    all.push(...rows)
    // A short page is the last page. Equality would loop forever against a
    // backend that answers a full page past the end.
    if (rows.length < PAGE_SIZE) break
  }
  return all
}

/** Every row behind a route that answers the `{ data, count }` envelope. */
export function fetchAllPaged<T>(
  path: string,
  params?: Record<string, string>,
): Promise<T[]> {
  return walk<Paged<T>, T>(path, params, (body) => body.data)
}

/** Every row behind a route that answers a bare array. */
export function fetchAllRows<T>(
  path: string,
  params?: Record<string, string>,
): Promise<T[]> {
  return walk<T[], T>(path, params, (rows) => rows)
}
