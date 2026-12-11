import { Link } from "@tanstack/react-router"
import { FiChevronRight } from "react-icons/fi"
import type { ImportPlan, ImportResult, RemainingItem } from "@/client"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import { OPENROUTER_MANAGEMENT_KEYS_URL } from "./importEntry"
import { maskedTail, providerKeyName } from "./planFormat"

/** A remaining row by what the plan showed it as: `OpenAI ••••3f9a`. */
function remainingName(item: RemainingItem, plan: ImportPlan): string {
  const planItem = plan.items.find(({ id }) => id === item.item_id)
  return planItem?.provider_key ? providerKeyName(planItem) : item.title
}

/** A remaining row as the link that finishes it. */
function remainingLink(
  item: RemainingItem,
  plan: ImportPlan,
): { text: string; to: "/organization/provider-keys" | "/keys" } {
  const name = remainingName(item, plan)
  switch (item.reason) {
    case "secret_not_provided":
      return { text: `Add ${name}`, to: "/organization/provider-keys" }
    case "needs_settings":
      return {
        text: `Set up ${name} (it needs more than a key)`,
        to: "/organization/provider-keys",
      }
    case "failed":
      return item.kind === "budget"
        ? { text: `Set the spend limit ${name}`, to: "/keys" }
        : { text: `Add ${name} again`, to: "/organization/provider-keys" }
  }
}

const ROW_CLASS = "border-t border-border first:border-t-0"

/**
 * Why an entry failed, in plain words. The gateway's own messages are written
 * for a person; a provider's refusal of a pasted key is not (it can carry a
 * request id or the provider's raw payload), so that one is said here.
 */
function failureReason(message: string, name: string): string {
  if (message === "") return "It couldn't be stored."
  if (message.startsWith("The connection test failed"))
    return `${name} didn't accept the key. Check it and add it again.`
  return message
}

/** Whether the import left anything to finish, or a management key to revoke. */
export function hasFinishMoving(plan: ImportPlan, result: ImportResult) {
  return (
    plan.token.kind === "management" ||
    result.remaining.length > 0 ||
    result.fallback.outcome === "failed" ||
    result.results.some((entry) => entry.outcome === "failed" && entry.message)
  )
}

/**
 * What the import did not finish on its own, under the Finish moving
 * disclosure. Once a call has passed through the new keys none of it is needed
 * to switch, so it leads with what each step is for; before that it is how the
 * keys reach a model.
 */
export function FinishMoving({
  plan,
  result,
  hasWorkingRoute,
  openRouterKey,
}: {
  plan: ImportPlan
  result: ImportResult
  /** A test call has passed, so nothing here is needed to switch. */
  hasWorkingRoute: boolean
  /** The OpenRouter key requests can go through (`""` when unlabeled), or absent. */
  openRouterKey?: string
}) {
  const failed = new Map(
    result.results
      .filter((entry) => entry.outcome === "failed")
      .map((entry) => [entry.item_id, entry.message ?? ""]),
  )
  const remainingIds = new Set(result.remaining.map((item) => item.item_id))
  // A failure with no row of its own to finish it from.
  const loose = result.results.filter(
    (entry) =>
      entry.outcome === "failed" &&
      entry.message &&
      !remainingIds.has(entry.item_id),
  )
  const routeFailed =
    result.fallback.outcome === "failed" ? (result.fallback.message ?? "") : ""
  const hasList =
    result.remaining.length > 0 || loose.length > 0 || routeFailed !== ""
  const lead = hasWorkingRoute
    ? openRouterKey !== undefined
      ? "Add your own provider keys so calls go straight to the provider and stop using OpenRouter credit."
      : "Add your own provider keys so calls go straight to each provider."
    : "Add these so your new keys can reach their models."
  return (
    <div className="flex flex-col gap-3">
      {hasList ? (
        <>
          {result.remaining.length > 0 ? (
            <p className="text-caption">{lead}</p>
          ) : null}
          <ul className="flex flex-col border-y border-border">
            {result.remaining.map((item) => {
              const link = remainingLink(item, plan)
              const message = failed.get(item.item_id)
              return (
                <li key={item.item_id} className={`${ROW_CLASS} py-1`}>
                  <Link
                    to={link.to}
                    className="flex min-h-11 items-center justify-between gap-2 text-body text-link underline hover:text-link-hover"
                  >
                    {link.text}
                    <FiChevronRight aria-hidden className="size-4 shrink-0" />
                  </Link>
                  {message !== undefined ? (
                    <p className="pb-2 text-caption text-danger">
                      {failureReason(message, remainingName(item, plan))}
                    </p>
                  ) : null}
                </li>
              )
            })}
            {loose.map((entry) => (
              <li
                key={`failed-${entry.item_id}`}
                className={`${ROW_CLASS} py-2 text-body text-danger`}
              >
                {failureReason(entry.message ?? "", "The provider")}
              </li>
            ))}
            {routeFailed ? (
              <li className={`${ROW_CLASS} py-2 text-body text-danger`}>
                {`OpenRouter wasn't connected for requests: ${routeFailed}`}
              </li>
            ) : null}
          </ul>
        </>
      ) : null}
      {plan.token.kind === "management" ? (
        <div className="flex flex-col gap-1">
          <p className="text-caption">
            {`You can revoke management key ${maskedTail(plan.token.label)} at OpenRouter; Otari has already discarded its copy. `}
            <DocsLink
              href={OPENROUTER_MANAGEMENT_KEYS_URL}
              className="max-md:min-h-11"
            >
              Management keys at OpenRouter
            </DocsLink>
          </p>
          {openRouterKey === undefined ? null : (
            <p className="text-caption">
              {openRouterKey
                ? `Keep key ${maskedTail(openRouterKey)} active: Otari sends requests with it.`
                : "Keep the key Otari uses for routing active."}
            </p>
          )}
        </div>
      ) : null}
    </div>
  )
}
