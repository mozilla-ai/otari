import type { ModelObject } from "@/client"

export interface FirstModel {
  id: string
  name: string
}

/**
 * The model the first request names: the first chat model the gateway lists,
 * which is the one the dashboard's own setup sheet uses. A gateway lists only
 * what the caller may call, so any model it returns can answer.
 */
export function pickFirstModel(
  models: readonly ModelObject[],
): FirstModel | undefined {
  const model =
    models.find((candidate) => (candidate.type ?? "chat") === "chat") ??
    models[0]
  return model
    ? {
        id: model.id,
        name: model.name ?? model.id.split("/").pop() ?? model.id,
      }
    : undefined
}
