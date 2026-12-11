import { useRef } from "react"
import { Button } from "@/design-system/actions/Button"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { SettingRow } from "@/design-system/layout/SettingRow"
import { SettingsGroup } from "@/design-system/layout/SettingsGroup"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import { ProviderMark } from "@/shared/components/marks/BrandMark"
import { docsSourceHref } from "@/shared/helpers/docs"
import { useUrlState } from "@/shared/helpers/urlState"
import { FROM_FIRST_RUN } from "./importEntry"
import { IMPORT_SOURCES } from "./importSources"

const IMPORT_GUIDE_HREF = docsSourceHref("migrate-from-openrouter.md")

const URL_DEFAULTS = { source: "", from: "" }

/**
 * Import: the sources an organization can bring its keys from, one row each.
 * A row's Import opens that source's dialog, which holds the whole journey;
 * the open dialog is the `source` search parameter, so a link can open it.
 */
export function ImportHubPage() {
  const url = useUrlState(URL_DEFAULTS)
  const openSource = IMPORT_SOURCES.find(
    (source) => source.id === url.get("source"),
  )
  const triggers = useRef(new Map<string, HTMLButtonElement>())

  const close = (id: string) => {
    url.patch({ source: "", from: "" })
    // Back to the row that opened it, once the dialog has let go of focus.
    requestAnimationFrame(() => triggers.current.get(id)?.focus())
  }

  return (
    <div className="flex flex-col">
      <PageIntro
        title="Import"
        detail={
          <>
            Bring your keys and limits from another gateway. Nothing is created
            until you confirm.{" "}
            <DocsLink href={IMPORT_GUIDE_HREF}>Migration guide</DocsLink>
          </>
        }
      />
      <SettingsGroup>
        {IMPORT_SOURCES.map((source) => (
          <SettingRow
            key={source.id}
            label={
              <span className="flex items-center gap-2">
                <ProviderMark providerId={source.id} label={source.name} />
                {source.name}
              </span>
            }
            help={source.summary}
            control={
              <Button
                ref={(element: HTMLButtonElement | null) => {
                  if (element) triggers.current.set(source.id, element)
                  else triggers.current.delete(source.id)
                }}
                aria-label={`Import from ${source.name}`}
                onPress={() => url.patch({ source: source.id })}
              >
                Import
              </Button>
            }
          />
        ))}
      </SettingsGroup>
      {openSource ? (
        <openSource.Dialog
          onClose={() => close(openSource.id)}
          fromFirstRun={url.get("from") === FROM_FIRST_RUN}
        />
      ) : null}
    </div>
  )
}
