import { CodeBlock } from "@/design-system/content/CodeBlock"
import { checksLabel } from "@/features/guardrails/guardrailRows"
import { OrganizationGuardrailsLink } from "@/features/guardrails/OrganizationGuardrailsLink"
import { useIsOrganizationManager } from "@/features/organization/access"
import { routerLabelOf, selectorText } from "./PolicyCells"
import { PolicyGroup } from "./PolicyGroup"
import {
  buildInitialPool,
  computeShares,
  DECISIONS_BACKEND,
  findBudgetConditions,
  findCriteria,
  findDecisionModel,
  findFallthroughTarget,
  findRouterBackend,
  findWeights,
  type RoutingRow,
  WEIGHTED_BACKEND,
} from "./policyModel"

function NoneSet() {
  return <p className="text-sm text-muted">None</p>
}

/**
 * A policy this page will not edit, section by section, with the stored spec
 * in full beneath: the sections cover what the dashboard models, and the spec
 * is the whole of it.
 */
export function PolicyReadOnly({ row }: { row: RoutingRow }) {
  // The Guardrails page is an organization owner's or admin's, so nobody else
  // is pointed at it.
  const isManager = useIsOrganizationManager()
  const { spec } = row
  const pool = buildInitialPool(spec)
  const target = findFallthroughTarget(spec)
  const backend = findRouterBackend(spec)
  const shares =
    backend === WEIGHTED_BACKEND
      ? computeShares(pool.map((selector) => findWeights(spec)[selector] ?? 0))
      : []
  const decisionModel = findDecisionModel(spec)
  const criteria = findCriteria(spec)
  const backups = spec.on_failure ?? []
  const tierDowns = findBudgetConditions(spec)
  const hasUnworded =
    spec.select.filter((entry) => entry.when).length > tierDowns.length
  const guardrails = spec.guardrails ?? []

  return (
    <>
      <PolicyGroup title="Main selection" isReadOnly>
        {pool.length === 0 ? (
          <p className="text-sm text-foreground">{selectorText(target)}</p>
        ) : (
          <div className="flex flex-col gap-2">
            <p className="text-caption">{routerLabelOf(spec)} router</p>
            {backend === DECISIONS_BACKEND && decisionModel !== "" ? (
              <p className="text-sm text-foreground">
                <code>{decisionModel}</code> picks one of these for each task.
                {criteria === "" ? null : <> Criteria: {criteria}</>}
              </p>
            ) : null}
            <ol className="flex flex-col gap-1 text-sm text-foreground">
              {pool.map((selector, index) => (
                <li key={selector}>
                  {selectorText(selector)}
                  {shares.length > 0 ? (
                    <span className="text-muted">
                      {" "}
                      · {Math.round(shares[index] ?? 0)}%
                    </span>
                  ) : null}
                  {selector === target ? (
                    <span className="text-muted"> · default</span>
                  ) : null}
                </li>
              ))}
            </ol>
          </div>
        )}
      </PolicyGroup>
      <PolicyGroup title="Fallback chain" isReadOnly>
        {backups.length === 0 ? (
          <NoneSet />
        ) : (
          <ol className="flex list-decimal flex-col gap-1 pl-5 text-sm text-foreground">
            {backups.map((selector, index) => (
              <li key={`${index}:${selector}`}>{selectorText(selector)}</li>
            ))}
          </ol>
        )}
      </PolicyGroup>
      <PolicyGroup title="Budget tier-down" isReadOnly>
        {tierDowns.length === 0 && !hasUnworded ? <NoneSet /> : null}
        {tierDowns.length > 0 ? (
          <ul className="flex flex-col gap-1 text-sm text-foreground">
            {tierDowns.map((tier) => (
              <li key={`${tier.threshold}:${tier.target}`}>
                From {tier.threshold}% of budget: {selectorText(tier.target)}
              </li>
            ))}
          </ul>
        ) : null}
        {hasUnworded ? (
          <p className="text-sm text-muted">
            {tierDowns.length > 0 ? "Also set" : "Set"} by a condition this page
            cannot show. See Stored spec below.
          </p>
        ) : null}
      </PolicyGroup>
      <PolicyGroup title="Guardrails" isReadOnly>
        {guardrails.length === 0 ? (
          <NoneSet />
        ) : (
          <ul className="flex flex-col gap-1 text-sm text-foreground">
            {guardrails.map((guardrail) => (
              <li key={guardrail.profile}>
                {guardrail.profile} ({guardrail.mode}, checks{" "}
                {checksLabel(guardrail).toLowerCase()}, if the service is down:{" "}
                {guardrail.on_unavailable ?? "block"})
              </li>
            ))}
          </ul>
        )}
        {isManager ? (
          <p className="text-caption">
            Profiles and the service are managed on the{" "}
            <OrganizationGuardrailsLink className="text-link hover:underline">
              Guardrails page
            </OrganizationGuardrailsLink>
            .
          </p>
        ) : null}
      </PolicyGroup>
      <PolicyGroup title="Stored spec" isReadOnly>
        <CodeBlock label="json" value={JSON.stringify(spec, null, 2)} />
      </PolicyGroup>
    </>
  )
}
