import { heightAt, type Point } from "./paths"

const LETTER = 6.7
const TALL = 14

export interface Spot {
  left: number
  /** Where the words stand. */
  foot: number
}

/** Over the bar where no line runs through the words, or beside it, or nowhere. */
export function nameSpot(
  text: string,
  bar: { left: number; width: number; top: number },
  lines: readonly (readonly Point[])[],
  /** What the words may not touch, from left to right. */
  bounds: { from: number; to: number; now: number },
  /** The other bars, which stand beside this one. */
  others: readonly { left: number; width: number; top: number }[] = [],
): Spot | undefined {
  const wide = text.length * LETTER
  const over = Math.max(
    bounds.from,
    Math.min(bar.left + (bar.width - wide) / 2, bounds.to - wide),
  )
  // Short of the line that marks now, but still over its bar.
  const short = Math.min(over, bounds.now - 5 - wide)
  const isOver = short + wide >= bar.left + bar.width / 2
  const spots: Spot[] = [
    { left: isOver && bar.left < bounds.now ? short : over, foot: bar.top - 7 },
    { left: bar.left + bar.width + 7, foot: bar.top + 9 },
    { left: bar.left - 7 - wide, foot: bar.top + 9 },
  ]
  return spots.find(({ left, foot }) => {
    if (left < bounds.from || left + wide > bounds.to) return false
    if (left < bounds.now + 4 && left + wide > bounds.now - 4) return false
    const isOnBar = others.some(
      (one) =>
        one.left < left + wide + 3 &&
        one.left + one.width > left - 3 &&
        one.top < foot + 3,
    )
    if (isOnBar) return false
    return lines.every((line) => {
      if (line.length === 0) return true
      const last = Math.min(left + wide + 3, line[line.length - 1][0])
      const first = Math.max(left - 3, line[0][0])
      let before = heightAt(line, first)
      for (let x = first; x <= last; x += 3) {
        const y = heightAt(line, x)
        // A steep line can pass from under the words to over them between two looks.
        if (Math.max(y, before) > foot - TALL && Math.min(y, before) < foot + 4)
          return false
        before = y
      }
      return true
    })
  })
}
