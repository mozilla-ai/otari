import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { CopyableValue } from "@/design-system/actions/CopyField"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { Section } from "@/design-system/layout/Section"
import {
  useDeleteOrganization,
  useOrganizationContext,
  useUpdateOrganization,
} from "@/shared/api/organizations"
import { useToast } from "@/shared/hooks/useToast"

import { RenameOrganizationDialog } from "./RenameOrganizationDialog"
import { canManage } from "./roles"

// The organization this deployment is, and the two things an operator does to
// it: rename it, and delete it while it has no usage.
//
// Creating an organization and moving between them live in the scope switcher
// above the rail, not here: they are about which organization you are looking
// at, where this page is about the one you are in. The roster is its own page
// (Members), which is how otari.ai splits the same surface.

// First boot's organization, which the gateway refuses to delete
// (`DEFAULT_ORGANIZATION_SLUG` in `provisioning_service.py`).
const DEFAULT_ORGANIZATION_SLUG = "default"

/**
 * The values read rather than edit: a name in an open input is one stray
 * keystroke from being changed, so the rename is a dialog away.
 */
function OrganizationDetails({
  name,
  slug,
  canEdit,
  onRename,
}: {
  name: string
  slug: string
  canEdit: boolean
  onRename: () => void
}) {
  return (
    <Section aria-labelledby="organization-details-title">
      <h2 id="organization-details-title" className="text-title">
        Details
      </h2>
      <dl className="grid items-baseline gap-x-6 gap-y-3 sm:grid-cols-[10rem_1fr]">
        <dt className="text-muted">Organization name</dt>
        <dd className="text-emphasis">{name}</dd>
        <dt className="text-muted">Slug</dt>
        <dd className="flex flex-col gap-1">
          <CopyableValue value={slug} label="organization slug">
            <code className="text-xs text-muted">{slug}</code>
          </CopyableValue>
          <span className="text-caption text-subtle">
            Set when the organization is provisioned. It does not follow a
            rename.
          </span>
        </dd>
      </dl>
      {canEdit ? (
        <div className="flex justify-end">
          <Button variant="primary" onPress={onRename}>
            Change organization name
          </Button>
        </div>
      ) : null}
    </Section>
  )
}

/**
 * Its own band below the details, so the delete is never the button beside the
 * rename. Says up front what the gateway will refuse, since a used organization
 * is the common case and the refusal otherwise arrives only after the confirm.
 */
function DeleteOrganizationSection({ onDelete }: { onDelete: () => void }) {
  return (
    <Section aria-labelledby="delete-organization-title">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex min-w-0 flex-col gap-1">
          <h2 id="delete-organization-title" className="text-title">
            Delete organization
          </h2>
          <p className="text-muted">
            Only an organization with no usage, API keys, aliases or routing
            policies can be deleted.
          </p>
        </div>
        <Button variant="ghost" className="shrink-0" onPress={onDelete}>
          Delete organization
        </Button>
      </div>
    </Section>
  )
}

export function OrganizationGeneralPage() {
  const context = useOrganizationContext()
  const update = useUpdateOrganization()
  const remove = useDeleteOrganization()
  const toast = useToast()
  const [isRenaming, setIsRenaming] = useState(false)
  const [isDeleting, setIsDeleting] = useState(false)
  // Held from the open, because a delete that lands moves the context to the
  // next organization while the dialog is still animating out.
  const [deletingName, setDeletingName] = useState("")
  // Bumped on every open and used as the dialog's key, so the draft is seeded
  // on the way in rather than reset on the way out.
  const [renameCount, setRenameCount] = useState(0)

  if (context.isLoading) {
    return <PageLoading label="Loading organization…" />
  }
  if (context.error || !context.data) {
    return (
      <PageStack>
        <PageIntro title="Organization" />
        <ErrorBanner error={context.error ?? new Error("No organization.")} />
      </PageStack>
    )
  }

  const { organization, role } = context.data
  const canEdit = canManage(context.data)

  return (
    <PageStack>
      <PageIntro title="Organization" />

      {canEdit ? null : (
        <InfoBanner>
          You are a {role} in {organization.name}. Only owners and admins can
          change it.
        </InfoBanner>
      )}

      <OrganizationDetails
        name={organization.name}
        slug={organization.slug}
        canEdit={canEdit}
        onRename={() => {
          // A rejected attempt must not be waiting in the dialog the next time
          // it opens.
          update.reset()
          setRenameCount((count) => count + 1)
          setIsRenaming(true)
        }}
      />

      {canEdit && organization.slug !== DEFAULT_ORGANIZATION_SLUG ? (
        <DeleteOrganizationSection
          onDelete={() => {
            remove.reset()
            setDeletingName(organization.name)
            setIsDeleting(true)
          }}
        />
      ) : null}

      <ConfirmDialog
        isOpen={isDeleting}
        onOpenChange={setIsDeleting}
        heading="Delete organization"
        body={`${deletingName} is deleted with its workspaces, memberships and settings, and you move to your next organization. This cannot be undone.`}
        confirmLabel="Delete organization"
        isPending={remove.isPending}
        error={remove.error}
        onConfirm={() =>
          remove.mutate(undefined, {
            onSuccess: () => {
              setIsDeleting(false)
              toast.show({
                title: "Organization deleted",
                description: deletingName,
              })
            },
          })
        }
      />

      <RenameOrganizationDialog
        key={renameCount}
        isOpen={isRenaming}
        onOpenChange={setIsRenaming}
        currentName={organization.name}
        isPending={update.isPending}
        error={update.error}
        onSubmit={(name) =>
          update.mutate({ name }, { onSuccess: () => setIsRenaming(false) })
        }
      />
    </PageStack>
  )
}
