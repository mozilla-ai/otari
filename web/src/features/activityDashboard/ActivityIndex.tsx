import { useEffect } from "react"
import { Home } from "@/features/home/Home"
import { swapActivity, useNewActivity } from "./newActivity"

/** Where a letter types, or picks what begins with it. */
const TAKES_LETTERS =
  "input:not([type=radio], [type=checkbox]), textarea, select, [contenteditable], [aria-haspopup], [role=listbox], [role=menu], [role=dialog]"

function onKeyDown(event: KeyboardEvent) {
  if (event.key.toLowerCase() !== "n" || event.repeat) return
  if (event.metaKey || event.ctrlKey || event.altKey) return
  if (event.target instanceof Element && event.target.closest(TAKES_LETTERS))
    return
  void swapActivity()
}

/** Activity. N swaps it for the new page, which nothing on screen mentions yet. */
export function ActivityIndex() {
  const NewActivity = useNewActivity()
  useEffect(() => {
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [])
  return NewActivity ? <NewActivity /> : <Home />
}
