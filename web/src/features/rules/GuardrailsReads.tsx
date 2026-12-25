import { useModeration } from "@/features/rules/useModeration"
import { useRules } from "@/features/rules/useRules"

/** What Guardrails opens on. */
export default function GuardrailsReads() {
  const { isManager } = useRules()
  useModeration(isManager)
  return null
}
