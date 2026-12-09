import { readFileSync } from "node:fs"
import { join } from "node:path"

import { describe, expect, it } from "vitest"

/**
 * Gate on one rule: a function here that answers in words a person reads must
 * consult `signsInWithAProvider`, or say why it does not.
 *
 * `PasswordFormShape` publishes four booleans rather than the case the caller is
 * in, so every reader re-derives the same precedence ladder. Two readers today
 * leave out the provider rung and would answer "Set a password" for an account
 * the gateway refuses one. Neither is reachable, because `canSetPassword` gates
 * the control and the dialog alike, but the safety lives in a different function
 * and no type obliges a reader to consult it. A fifth reader that forgets ships
 * the wrong word with nothing failing.
 *
 * Nothing else reaches this. The flag is optional in a destructured parameter,
 * so omitting it is neither a type error nor a lint finding, and no test asserts
 * copy for a state its own fixture cannot reach.
 *
 * The bucket only shrinks. An entry naming a function that is gone, or one that
 * has started reading the flag, fails until the entry goes too, so a retired
 * exemption cannot sit here pre-authorizing the next reader.
 */
const MODULE = join(process.cwd(), "src/features/account/passwordForm.ts")

/** Exported functions that answer in copy and deliberately leave the rung out. */
const EXEMPT: Record<string, string> = {
  passwordDialogDescription:
    "Reached only inside canSetPassword, which refuses a provider account before the dialog mounts.",
  passwordAction:
    "Labels the trigger and the submit, both inside canSetPassword, so a provider account never renders one.",
}

/** `export function name(...): string {`, which is every copy-answering export. */
const COPY_EXPORT = /export function (\w+)\(([^)]*)\): string \{/g

interface CopyFunction {
  name: string
  body: string
}

function copyFunctions(source: string): CopyFunction[] {
  const found: CopyFunction[] = []
  for (const match of source.matchAll(COPY_EXPORT)) {
    const start = match.index
    const next = source.indexOf("\nexport ", start + 1)
    found.push({
      name: match[1],
      body: source.slice(start, next === -1 ? undefined : next),
    })
  }
  return found
}

describe("the password form's copy reads the provider rung", () => {
  const source = readFileSync(MODULE, "utf8")
  const functions = copyFunctions(source)

  it("finds the copy-answering exports at all, so a silent zero cannot pass", () => {
    expect(functions.map((f) => f.name)).toContain("passwordSummary")
  })

  it("classifies every copy-answering export", () => {
    const unclassified = functions
      .filter((f) => !f.body.includes("signsInWithAProvider"))
      .map((f) => f.name)
      .filter((name) => !(name in EXEMPT))

    expect(unclassified).toEqual([])
  })

  it("holds no exemption for a function that is gone or now reads the flag", () => {
    const stale = Object.keys(EXEMPT).filter((name) => {
      const found = functions.find((f) => f.name === name)
      return found === undefined || found.body.includes("signsInWithAProvider")
    })

    expect(stale).toEqual([])
  })
})
