import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { Toggle } from "@/design-system/forms/Toggle"
import { SettingsGroup } from "@/design-system/layout/SettingsGroup"
import {
  useMaintenanceMode,
  useSetMaintenanceMode,
} from "@/shared/api/settings"

/**
 * The sign-in freeze: stop new dashboard sessions while the gateway redeploys.
 *
 * Deliberately not one of the config rows above it on this page. Those project
 * `GatewayConfig` fields and are applied to the worker that served the save;
 * this is deployment state with no config field behind it, read from its stored
 * row on every sign-in attempt so a deployment running more than one replica
 * freezes all of them at once. The wording says what it does and, just as
 * importantly, what it does not: an operator about to flip this needs to know
 * their own session survives it and that the API keeps serving.
 */
export function MaintenanceModeCard() {
  const maintenance = useMaintenanceMode()
  const setMaintenance = useSetMaintenanceMode()

  const data = maintenance.data
  const enabled = data?.enabled ?? false
  // Nothing is claimed about the freeze until the server has answered. Showing
  // an "off" switch while the request is in flight would state the opposite of
  // the truth on exactly the deployment an operator is checking on.
  const loading = maintenance.isPending && !data

  return (
    <SettingsGroup title="Maintenance mode">
      <div className="otari-gutter flex flex-col gap-4 py-4">
        <ErrorBanner error={maintenance.error ?? setMaintenance.error} />
        {data || loading ? (
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0">
              <p className="text-body">Freeze new dashboard sign-ins</p>
              {data ? (
                <p className="mt-1 max-w-3xl text-caption">
                  {enabled
                    ? "Nobody can start a new dashboard session. Sessions already open keep working, and the API and management endpoints still answer the master key, so you can turn this back off from here or with your key."
                    : "Turn this on before a redeploy so nobody signs in mid-migration. Sessions already open keep working, and it does not touch the API: keys and completions carry on serving. Keep your master key to hand: it is what lifts the freeze once your own session is gone."}
                </p>
              ) : loading ? (
                // The caption's three lines at the desk's measure, each a
                // caption line box tall, so the answer lands in the same space.
                <span
                  role="status"
                  aria-label="Loading maintenance mode…"
                  className="mt-1 flex max-w-3xl flex-col"
                >
                  {["w-full", "w-11/12", "w-1/2"].map((width) => (
                    <span
                      key={width}
                      className="flex h-[1.1875rem] items-center"
                    >
                      <Skeleton className={`h-3 ${width}`} />
                    </span>
                  ))}
                </span>
              ) : null}
            </div>
            {/* No switch until the answer: an "off" switch over a frozen
              deployment states the opposite of the truth. The box it will
              take is held instead. */}
            {data ? (
              <Toggle
                isSelected={enabled}
                onChange={(next) => setMaintenance.mutate(next)}
                label="Freeze new dashboard sign-ins"
                isDisabled={setMaintenance.isPending}
              />
            ) : loading ? (
              <Skeleton className="h-6 w-11 shrink-0" />
            ) : null}
          </div>
        ) : null}
      </div>
    </SettingsGroup>
  )
}
