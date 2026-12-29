import { useQuery } from "@tanstack/react-query"

import type { DecisionModels } from "@/client"
import { apiFetch } from "@/shared/api/client"
import { DECISION_MODELS } from "@/shared/api/queryKeys"

export function useDecisionModels(enabled = true) {
  return useQuery({
    queryKey: [DECISION_MODELS, "list"],
    queryFn: () => apiFetch<DecisionModels>("/routing/decision-models"),
    staleTime: 30_000,
    enabled,
  })
}
