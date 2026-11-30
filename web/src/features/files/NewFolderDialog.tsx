import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { Dialog, DialogSection } from "@/design-system/feedback/Dialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Field } from "@/design-system/forms/Field"
import { useSaveWorkspaceFile } from "@/shared/api/workspaceFiles"
import { cleanFolder, FOLDER_KEEPER, FOLDER_KEEPER_TEXT } from "./fileTree"

// A folder is a path, so a new one is held by a keeper file until it has
// files of its own, and stays when its last file goes.

export function NewFolderDialog({
  workspaceId,
  parent,
  shared = false,
  onCreate,
  onOpenChange,
}: {
  workspaceId: string
  parent: string
  /** The workspace's shared tree rather than the person's own. */
  shared?: boolean
  onCreate: (folder: string) => void
  onOpenChange: (isOpen: boolean) => void
}) {
  const [name, setName] = useState("")
  const save = useSaveWorkspaceFile(workspaceId, shared)
  const folder = cleanFolder(name.trim())
  const created = parent === "" ? folder : `${parent}/${folder}`
  const create = () =>
    save.mutate(
      { path: `${created}/${FOLDER_KEEPER}`, content: FOLDER_KEEPER_TEXT },
      { onSuccess: () => onCreate(created) },
    )

  return (
    <Dialog
      isOpen
      onOpenChange={onOpenChange}
      size="sm"
      title="New folder"
      description={`In ${parent === "" ? "the top folder" : `${parent}/`}.`}
      actions={
        <>
          <Button
            isDisabled={save.isPending}
            onPress={() => onOpenChange(false)}
          >
            Cancel
          </Button>
          <Button
            variant="primary"
            isDisabled={folder === ""}
            isPending={save.isPending}
            onPress={create}
          >
            Create
          </Button>
        </>
      }
    >
      <DialogSection className="gap-4">
        <ErrorBanner error={save.error} />
        <Field
          label="Name"
          value={name}
          onChange={setName}
          placeholder="notes"
          autoFocus
        />
      </DialogSection>
    </Dialog>
  )
}
