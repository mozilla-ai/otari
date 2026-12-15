import { useMemo, useState } from "react"

import type { GuardrailParameterSpec } from "@/client"
import {
  buildValidateKwargs,
  type ParameterErrors,
  type ParameterValues,
  parameterErrors,
  parseExtraJson,
  type SeededParameters,
  sameArguments,
  seedParameters,
} from "@/features/guardrails/guardrailParameters"

function sameValue(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true
  if (
    a === null ||
    b === null ||
    typeof a !== "object" ||
    typeof b !== "object"
  ) {
    return false
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    return (
      Array.isArray(a) &&
      Array.isArray(b) &&
      a.length === b.length &&
      a.every((item, index) => sameValue(item, b[index]))
    )
  }
  const aRecord = a as Record<string, unknown>
  const bRecord = b as Record<string, unknown>
  const aKeys = Object.keys(aRecord)
  const bKeys = Object.keys(bRecord)
  return (
    aKeys.length === bKeys.length &&
    aKeys.every(
      (key) =>
        Object.hasOwn(bRecord, key) && sameValue(aRecord[key], bRecord[key]),
    )
  )
}

/**
 * The parameter half of one guardrail form: the typed values, the raw editor
 * beside them, and the messages a submit produced.
 *
 * One hook for every form that edits a guardrail's parameters, which is what
 * keeps the seeding rule in one place: each form seeds from a different source
 * but must re-seed when the schema arrives, and a catalog that loads a moment
 * after the form does is the ordinary case rather than the edge one.
 */
export function useGuardrailParameterForm(
  specs: GuardrailParameterSpec[],
  stored: Record<string, unknown> | null | undefined,
  /** From `profileIdentity`, which says what counts as a different profile. */
  identity: string,
) {
  const normalizedStored = stored ?? null
  const [seedSource, setSeedSource] = useState(() => ({
    identity,
    specs,
    stored: normalizedStored,
    seeded: seedParameters(specs, normalizedStored),
  }))
  const [state, setState] = useState<SeededParameters>(() => seedSource.seeded)
  const [issues, setIssues] = useState<ParameterErrors>({})
  const [rawError, setRawError] = useState<string | undefined>(undefined)

  // Re-seed only when the profile identity changes or the schema/stored values
  // actually change, so a refetch returning equal objects never wipes in-progress input.
  if (
    identity !== seedSource.identity ||
    !sameValue(specs, seedSource.specs) ||
    !sameValue(normalizedStored, seedSource.stored)
  ) {
    const seeded = seedParameters(specs, normalizedStored)
    setSeedSource({ identity, specs, stored: normalizedStored, seeded })
    setState(seeded)
    setIssues({})
    setRawError(undefined)
  }

  // What the form sends untouched. It is not quite what is stored: a blank
  // optional parameter is left out, and each one is given its declared type.
  const untouched = useMemo(
    () =>
      buildValidateKwargs(
        seedSource.specs,
        seedSource.seeded.values,
        seedSource.seeded.extraJson,
      ),
    [seedSource],
  )
  const built = buildValidateKwargs(specs, state.values, state.extraJson)

  return {
    values: state.values,
    extraJson: state.extraJson,
    issues,
    rawError,
    setValue: (name: string, next: ParameterValues[string]) =>
      setState((current) => ({
        ...current,
        values: { ...current.values, [name]: next },
      })),
    setExtraJson: (next: string) =>
      setState((current) => ({ ...current, extraJson: next })),
    /**
     * Validate on submit and report whether the entry may be sent. Messages
     * appear here rather than on the first keystroke, which is what the forms
     * guide asks for.
     */
    check: (): boolean => {
      const found = parameterErrors(specs, state.values)
      const raw = parseExtraJson(state.extraJson).error
      setIssues(found)
      setRawError(raw)
      return raw === undefined && Object.keys(found).length === 0
    },
    build: () => buildValidateKwargs(specs, state.values, state.extraJson),
    /** Whether the parameters differ from what the form held when it was seeded. */
    isChanged: !sameArguments(built, untouched),
  }
}
