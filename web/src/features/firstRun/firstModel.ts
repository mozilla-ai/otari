import type { ModelObject } from "@/client"

export interface FirstModel {
  id: string
  name: string
}

/**
 * The model the first request names: the first chat model the gateway lists.
 * A plain request cannot reach a `private_only` one, though it is listed.
 */
export function pickFirstModel(
  models: readonly ModelObject[],
): FirstModel | undefined {
  const reachable = models.filter((candidate) => !candidate.private_only)
  const model =
    reachable.find((candidate) => (candidate.type ?? "chat") === "chat") ??
    reachable[0]
  return model
    ? {
        id: model.id,
        name: model.name ?? model.id.split("/").pop() ?? model.id,
      }
    : undefined
}
