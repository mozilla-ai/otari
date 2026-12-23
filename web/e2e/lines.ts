import type { Page } from "@playwright/test"

/** Names the line spec opens a page by. */
export const LINES = {
  hostedProvider: "lines-hosted",
  policy: "lines-policy",
  workspace: "Lines workspace",
} as const

/**
 * How lines behave, measured on the rendered page. The rules are in
 * web/design/lines.md; each problem names the one it breaks.
 */
export interface LineProblem {
  rule: "reach" | "once" | "rank" | "gutter"
  /** Distance from the top of the page, in CSS pixels. */
  y: number
  what: string
}

export async function lineProblems(page: Page): Promise<LineProblem[]> {
  return page.evaluate(measure)
}

/** One problem per line, for an assertion message. */
export function describeProblems(problems: LineProblem[]): string {
  return problems
    .map(({ rule, y, what }) => `  ${rule} at y=${y}: ${what}`)
    .join("\n")
}

/** Runs in the browser, so it can close over nothing outside itself. */
function measure(): LineProblem[] {
  interface Line {
    left: number
    right: number
    y: number
    ink: string
    /** Its pieces are not all one ink. */
    isMixed: boolean
    /** Drawn by a box closed on four sides. */
    framed: boolean
    el: Element
  }
  interface Upright {
    x: number
    top: number
    bottom: number
    framed: boolean
    el: Element
  }

  const PANELS =
    "[data-side-panel], [role=dialog], [role=alertdialog], [data-slot=shell-bands]"
  // Drawn by a control, a chart, code or a tree, which are not page structure.
  const NOT_LINES =
    "svg, input, textarea, select, pre, code, [role=combobox], [role=radiogroup], [role=group], [role=tree], .recharts-wrapper, [role=img], [data-lines=ignore]"

  const RECORDS =
    "tr, li, .otari-collection:not(.otari-kpis) > :not(.otari-collection, .table__scroll-container, ul, ol, dl)"

  const inkOf = (token: string, under: Element): string => {
    const probe = document.createElement("i")
    probe.style.color = `var(${token})`
    under.append(probe)
    const ink = getComputedStyle(probe).color
    probe.remove()
    return ink
  }

  const problems: LineProblem[] = []
  const page = document.querySelector("main")
  if (!page) return [{ rule: "reach", y: 0, what: "the page has no <main>" }]

  const scopes = [page, ...document.querySelectorAll(PANELS)].filter(
    (el) => el.getBoundingClientRect().width > 0,
  )
  for (const scope of scopes) measureScope(scope as HTMLElement)
  return problems

  function measureScope(scope: HTMLElement) {
    const isPage = scope === page
    const bounds = scope.getBoundingClientRect()
    const leftWall = bounds.left
    const rightWall = bounds.left + scope.clientWidth
    const strong = inkOf("--color-border", scope)
    const faint = inkOf("--color-border-subtle", scope)

    const mine = (el: Element) => !isPage || !el.closest(PANELS)
    const seen = (el: Element) =>
      el.checkVisibility({ visibilityProperty: true })
    const report = (rule: LineProblem["rule"], y: number, what: string) =>
      problems.push({
        rule,
        y: Math.round(y - bounds.top + scope.scrollTop),
        what,
      })
    const name = (el: Element) => {
      // biome-ignore lint/performance/useDomNodeTextContent: it keeps the spaces between blocks
      const text = (el as HTMLElement).innerText?.trim().replace(/\s+/g, " ")
      return `<${el.tagName.toLowerCase()}> ${text ? `"${text.slice(0, 40)}"` : `.${(el.getAttribute("class") ?? "").slice(0, 60)}`}`
    }

    // What a scroller lets through: a wide table's row is cut by its own box.
    const clip = (el: Node): [number, number] => {
      let left = leftWall
      let right = rightWall
      for (
        let up = el.parentElement;
        up && up !== scope;
        up = up.parentElement
      ) {
        if (getComputedStyle(up).overflowX === "visible") continue
        const box = up.getBoundingClientRect()
        left = Math.max(left, box.left)
        right = Math.min(right, box.right)
      }
      return [left, right]
    }

    const pieces: Line[] = []
    const strays: { el: Element; side: "Top" | "Bottom" }[] = []
    const uprights: Upright[] = []
    const frames: { el: Element; box: DOMRect }[] = []
    for (const el of scope.querySelectorAll("*")) {
      if (!mine(el) || el.closest(NOT_LINES) || !seen(el)) continue
      const style = getComputedStyle(el)
      if (style.display === "contents") continue
      // The browser never paints a row group's border in a table with separate borders.
      if (
        el.matches("thead, tbody, tfoot, tr") &&
        getComputedStyle(el.closest("table") as Element).borderCollapse ===
          "separate"
      )
        continue
      const isDrawn = (side: "Top" | "Bottom" | "Left" | "Right") =>
        style[`border${side}Width`] === "1px" &&
        style[`border${side}Style`] !== "none" &&
        !/^rgba.*, 0\)$|\/ 0\)$/.test(style[`border${side}Color`])
      const isOurs = (side: "Top" | "Bottom" | "Left" | "Right") =>
        [strong, faint].includes(style[`border${side}Color`])
      const paints = (side: "Top" | "Bottom" | "Left" | "Right") =>
        isDrawn(side) && isOurs(side)
      // A box closed in another color is a control or a warning, not a line.
      if (!(isDrawn("Left") && isDrawn("Right")))
        for (const side of ["Top", "Bottom"] as const)
          if (isDrawn(side) && !isOurs(side)) strays.push({ el, side })
      const [top, bottom, left, right] = [
        paints("Top"),
        paints("Bottom"),
        paints("Left"),
        paints("Right"),
      ]
      if (!top && !bottom && !left && !right) continue
      const box = el.getBoundingClientRect()
      const [from, to] = clip(el)
      const x0 = Math.max(box.left, from)
      const x1 = Math.min(box.right, to)
      if (x1 - x0 < 1) continue
      const framed = top && bottom && left && right
      if (framed && box.width < 40) continue
      if (left && right) frames.push({ el, box })
      if (top)
        pieces.push({
          left: x0,
          right: x1,
          y: box.top,
          ink: style.borderTopColor,
          isMixed: false,
          framed,
          el,
        })
      if (bottom)
        pieces.push({
          left: x0,
          right: x1,
          y: box.bottom - 1,
          ink: style.borderBottomColor,
          isMixed: false,
          framed,
          el,
        })
      if (left && box.left >= from - 1)
        uprights.push({
          x: box.left,
          top: box.top,
          bottom: box.bottom,
          framed,
          el,
        })
      if (right && box.right <= to + 1)
        uprights.push({
          x: box.right - 1,
          top: box.top,
          bottom: box.bottom,
          framed,
          el,
        })
    }

    // A row of cells draws one line.
    const lines: Line[] = []
    for (const piece of pieces.sort((a, b) => a.y - b.y || a.left - b.left)) {
      const joined = lines.findLast(
        (line) =>
          Math.abs(line.y - piece.y) < 0.6 &&
          line.framed === piece.framed &&
          piece.left <= line.right + 1.5 &&
          piece.right >= line.left - 1.5,
      )
      if (joined) {
        joined.left = Math.min(joined.left, piece.left)
        joined.right = Math.max(joined.right, piece.right)
        joined.isMixed ||= joined.ink !== piece.ink
      } else lines.push({ ...piece })
    }
    const inView = (y: number) =>
      isPage || (y > bounds.top - 2 && y < bounds.bottom - 2)

    reach()
    once()
    rank()
    gutter()
    start()

    /** Both ends of every line touch a wall, or a line that crosses it. */
    function reach() {
      const lands = (x: number, y: number) =>
        Math.abs(x - leftWall) <= 1.5 ||
        Math.abs(x - rightWall) <= 1.5 ||
        uprights.some(
          (up) =>
            Math.abs(up.x - x) <= 1.6 &&
            y >= up.top - 1.5 &&
            y <= up.bottom + 1.5,
        )
      for (const line of lines) {
        if (line.framed || line.right - line.left < 24 || !inView(line.y))
          continue
        const short = [
          lands(line.left, line.y)
            ? null
            : `${Math.round(line.left - leftWall)}px short on the left`,
          lands(line.right, line.y)
            ? null
            : `${Math.round(rightWall - line.right)}px short on the right`,
        ].filter(Boolean)
        if (short.length)
          report(
            "reach",
            line.y,
            `${name(line.el)} draws a line ${short.join(", ")}`,
          )
      }
      const meets = (x: number, y: number) =>
        Math.abs(y - bounds.top) <= 1.5 ||
        y >= bounds.bottom - 2 ||
        lines.some(
          (line) =>
            Math.abs(line.y - y) <= 2 &&
            x >= line.left - 1.5 &&
            x <= line.right + 1.5,
        )
      for (const up of uprights) {
        if (up.framed || up.bottom - up.top < 24 || !inView(up.top)) continue
        if (!meets(up.x, up.top) || !meets(up.x, up.bottom))
          report(
            "reach",
            up.top,
            `${name(up.el)} draws a vertical line that ends in mid-air`,
          )
      }
    }

    /** No two lines on one boundary: something readable sits between any pair. */
    function once() {
      const content: DOMRect[] = []
      const texts = document.createTreeWalker(scope, NodeFilter.SHOW_TEXT)
      while (texts.nextNode()) {
        const node = texts.currentNode as Text
        if (!node.data.trim() || !mine(node.parentElement as Element)) continue
        const range = document.createRange()
        range.selectNodeContents(node)
        content.push(range.getBoundingClientRect())
      }
      for (const el of scope.querySelectorAll(
        "svg, img, canvas, button, input, .animate-pulse",
      ))
        if (mine(el)) content.push(el.getBoundingClientRect())

      lines.forEach((upper, index) => {
        if (!inView(upper.y)) return
        for (const lower of lines.slice(index + 1)) {
          const apart = lower.y - upper.y
          if (apart > 72) break
          const left = Math.max(upper.left, lower.left)
          const right = Math.min(upper.right, lower.right)
          if (right - left < 40 || (upper.framed && lower.framed)) continue
          const isEmpty = !content.some(
            (box) =>
              box.width > 2 &&
              box.bottom > upper.y + 1 &&
              box.top < lower.y - 1 &&
              box.right > left &&
              box.left < right,
          )
          if (apart > 0.5 ? isEmpty : upper.el !== lower.el)
            report(
              "once",
              upper.y,
              `${name(upper.el)} and ${name(lower.el)} draw the same boundary, ${Math.round(apart)}px apart`,
            )
          break
        }
      })
    }

    function isScrolling(el: Element) {
      for (let up = el.parentElement; up && up !== scope; up = up.parentElement)
        if (
          up.scrollWidth > up.clientWidth + 1 &&
          /auto|scroll/.test(getComputedStyle(up).overflowX)
        )
          return true
      return false
    }

    /** Nothing readable sits between a wall and the gutter. */
    function gutter() {
      const gutters = new Map<Element, number>()
      const gutterOf = (container: Element) => {
        const known = gutters.get(container)
        if (known !== undefined) return known
        const probe = document.createElement("i")
        probe.style.cssText = "display:block;height:0;width:var(--gutter)"
        container.append(probe)
        const { width } = probe.getBoundingClientRect()
        probe.remove()
        gutters.set(container, width)
        return width
      }
      const ofScope = gutterOf(scope.querySelector(".otari-page") ?? scope)

      const found: { el: Element; box: DOMRect; what: string }[] = []
      const texts = document.createTreeWalker(scope, NodeFilter.SHOW_TEXT)
      while (texts.nextNode()) {
        const node = texts.currentNode as Text
        const text = node.data.trim()
        if (!text) continue
        const range = document.createRange()
        range.selectNodeContents(node)
        found.push({
          el: node.parentElement as Element,
          box: range.getBoundingClientRect(),
          what: `"${text.slice(0, 40)}"`,
        })
      }
      // An icon rather than its button, whose own padding may reach past it.
      for (const el of scope.querySelectorAll("svg, img, input, textarea"))
        found.push({ el, box: el.getBoundingClientRect(), what: name(el) })

      const seenAt = new Set<number>()
      for (const { el, box, what } of found) {
        if (!mine(el) || !seen(el) || !inView(box.top)) continue
        if (el.closest(".sr-only, .recharts-wrapper, [data-lines=ignore]"))
          continue
        // Content wider than its scroller is the scroller's to cut.
        if (box.width < 2 || isScrolling(el)) continue
        // Cut with an ellipsis, text ends where the box that cuts it does.
        const [from, to] = clip(el.firstChild ?? el)
        // A frame has walls of its own.
        const frame = el.closest(".otari-frame")
        const walls = frame?.getBoundingClientRect()
        const owed = frame ? gutterOf(frame) : ofScope
        const left = Math.round(
          Math.max(box.left, from) - (walls?.left ?? leftWall),
        )
        const right = Math.round(
          (walls?.right ?? rightWall) - Math.min(box.right, to),
        )
        const at = Math.round(box.top)
        if ((left >= owed - 1 && right >= owed - 1) || seenAt.has(at)) continue
        seenAt.add(at)
        report(
          "gutter",
          box.top,
          `${what} sits ${Math.min(left, right)}px from the wall, inside the ${Math.round(owed)}px gutter`,
        )
      }
    }

    /** In a narrow column in the middle of the page, as the empty playground's. */
    function isCentered(el: Element) {
      for (
        let up: Element | null = el;
        up && up !== scope;
        up = up.parentElement
      ) {
        const box = up.getBoundingClientRect()
        const margins = [box.left - leftWall, rightWall - box.right]
        if (
          Math.abs(margins[0] - margins[1]) < 3 &&
          box.width < (rightWall - leftWall) * 0.8
        )
          return true
      }
      return false
    }

    /** A heading, and the first words of a row, start on the gutter. */
    function start() {
      const marks = [
        ...scope.querySelectorAll("svg, img, button, input, [aria-hidden]"),
      ].map((el) => el.getBoundingClientRect())
      for (const el of scope.querySelectorAll(
        "h1, h2, h3, th:first-child, td:first-child",
      )) {
        if (!mine(el) || !seen(el) || el.closest(".sr-only") || isScrolling(el))
          continue
        const texts = document.createTreeWalker(el, NodeFilter.SHOW_TEXT)
        const first = texts.nextNode()
        if (!first) continue
        const style = getComputedStyle(first.parentElement as Element)
        if ([style.textAlign, style.justifyContent].includes("center")) continue
        const range = document.createRange()
        range.selectNodeContents(first)
        const box = range.getBoundingClientRect()
        if (box.width < 2 || !inView(box.top)) continue
        if (isCentered(el)) continue
        const wall = Math.max(
          leftWall,
          ...uprights
            .filter(
              (up) =>
                up.x < box.left && up.top <= box.top && up.bottom >= box.bottom,
            )
            .map((up) => up.x),
        )
        // An icon, an avatar or a back button starts the line instead.
        const isLed = marks.some(
          (mark) =>
            mark.width > 2 &&
            mark.left >= wall &&
            mark.right <= box.left + 1 &&
            mark.top < box.bottom &&
            mark.bottom > box.top,
        )
        if (isLed) continue
        const probe = document.createElement("i")
        probe.style.cssText = "position:absolute;width:var(--gutter)"
        el.append(probe)
        const owed = probe.getBoundingClientRect().width
        probe.remove()
        if (Math.abs(box.left - wall - owed) > 2)
          report(
            "gutter",
            box.top,
            `${name(el)} starts ${Math.round(box.left - wall)}px from the wall, not on the ${Math.round(owed)}px gutter`,
          )
      }
    }

    /** The outermost list a record is in: a table can be one of its records. */
    function collection(el: Element) {
      let found = el.closest(".otari-collection")
      for (
        let up = found;
        up;
        up = up.parentElement?.closest(".otari-collection") ?? null
      )
        found = up
      return found ?? el.closest("table, ul, ol, section")
    }

    /** Strong between sections and closing a collection, faint inside a section. */
    function rank() {
      const parts = [
        ...scope.querySelectorAll(
          `header:has(h1), nav, h2, h3, .otari-toolbar, .otari-pagination, .recharts-wrapper, ${RECORDS}`,
        ),
      ]
        .filter(
          (el) => mine(el) && seen(el) && el.getBoundingClientRect().height > 2,
        )
        .map((el) => ({
          el,
          box: el.getBoundingClientRect(),
          isRecord: el.matches(RECORDS),
          opens: el.matches(".otari-toolbar, h2, h3"),
        }))
      for (const { el, side } of strays) {
        const box = el.getBoundingClientRect()
        const y = side === "Top" ? box.top : box.bottom - 1
        if (box.width >= 200 && inView(y))
          report(
            "rank",
            y,
            `${name(el)} draws a line that is neither border-border nor border-border-subtle`,
          )
      }
      for (const line of lines) {
        if (line.framed || line.right - line.left < 200 || !inView(line.y))
          continue
        if (line.isMixed)
          report("rank", line.y, `${name(line.el)} draws one line in two inks`)
        const beside = parts.filter(
          ({ box }) => box.right > line.left + 2 && box.left < line.right - 2,
        )
        const above = beside
          .filter(({ box }) => box.bottom <= line.y + 3)
          .sort((a, b) => b.box.bottom - a.box.bottom)[0]
        const below = beside
          .filter(({ box }) => box.top >= line.y - 3)
          .sort((a, b) => a.box.top - b.box.top)[0]
        if (!above || !(below || above.isRecord)) continue
        // Between two plain rows of a frame, neither of which is a part here.
        const frame = frames
          .filter(({ el }) => el !== line.el && el.contains(line.el))
          .sort((a, b) => a.box.width - b.box.width)[0]
        if (
          frame &&
          !(
            frame.el.contains(above.el) &&
            (!below || frame.el.contains(below.el))
          )
        )
          continue
        const isInside =
          below?.isRecord &&
          (above.opens
            ? above.el.closest(".otari-section") ===
              below.el.closest(".otari-section")
            : above.isRecord && collection(above.el) === collection(below.el))
        const want = isInside ? faint : strong
        if (line.ink !== want)
          report(
            "rank",
            line.y,
            `${name(line.el)} should be ${isInside ? "border-border-subtle, inside its section" : "border-border, between two sections or closing a collection"}`,
          )
      }
    }
  }
}
