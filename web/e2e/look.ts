import { rmSync } from "node:fs"

/** The one page a run saves pictures of (web/design/check.md). */
export const LOOK = process.env.LOOK

const slug = (text: string) =>
  text.replaceAll(/\W+/g, "-").replaceAll(/^-|-$/g, "")

const folder = `look/${slug(LOOK?.replace(/\$$/, "splat") ?? "") || "overview"}`

export const picturePath = (name: string) => `${folder}/${slug(name)}.png`

/** A picture from an earlier run must never pass for one of this run's. */
export default function emptyFolder() {
  if (LOOK) rmSync(folder, { recursive: true, force: true })
}
