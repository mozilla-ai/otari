import { useQuery } from "@tanstack/react-query"

import type { DecisionModels } from "@/client"
import { apiFetch } from "@/shared/api/client"
import { DECISION_MODELS } from "@/shared/api/queryKeys"

// The decision models a policy's smart routing may ask
// (`/routing/decision-models`). Names only: no key and no price travel, because
// this is the chooser a policy form reads rather than the admin surface.
//
// Any management caller may read it, unlike `/routing/recommenders`: an
// organization's owner or admin writes policies too and administers nothing, so
// gating the list the way the admin page is gated would leave their form with
// nothing to offer. The field allows free text besides, so a refused read costs
// the suggestions rather than the form.
export function useDecisionModels(enabled = true) {
  return useQuery({
    queryKey: [DECISION_MODELS, "list"],
    queryFn: () => apiFetch<DecisionModels>("/routing/decision-models"),
    staleTime: 30_000,
    enabled,
  })
}
