import type { WorkspaceFileEntry } from "@/client"

/** A folder inside the one being shown, with what it holds at any depth. */
export interface FolderEntry {
  kind: "folder"
  name: string
  path: string
  files: number
  created_at: string
  updated_at: string
}

export interface FileRow {
  kind: "file"
  name: string
  entry: WorkspaceFileEntry
}

export type FolderRow = FolderEntry | FileRow

/**
 * The file that keeps an otherwise empty folder in the tree. Folders are only
 * paths, so a folder with nothing else in it is held by this one; the
 * dashboard never lists it.
 */
export const FOLDER_KEEPER = ".keep"
export const FOLDER_KEEPER_TEXT = "Keeps this folder in Otari Files.\n"

export function isFolderKeeper(path: string): boolean {
  return path === FOLDER_KEEPER || path.endsWith(`/${FOLDER_KEEPER}`)
}

/** "skills/peteskill" from a messy `?dir=`: no leading, trailing or doubled slashes. */
export function cleanFolder(raw: string): string {
  return raw
    .split("/")
    .filter((part) => part !== "")
    .join("/")
}

/** The folder a path sits in, "" at the top. */
export function parentOf(path: string): string {
  const slash = path.lastIndexOf("/")
  return slash === -1 ? "" : path.slice(0, slash)
}

/**
 * What `folder` holds one level down: its folders first, then its files, each
 * in name order.
 */
export function listFolder(
  files: WorkspaceFileEntry[],
  folder: string,
): FolderRow[] {
  const prefix = folder === "" ? "" : `${folder}/`
  const folders = new Map<string, FolderEntry>()
  const here: FileRow[] = []
  for (const entry of files) {
    if (!entry.path.startsWith(prefix)) continue
    const rest = entry.path.slice(prefix.length)
    const slash = rest.indexOf("/")
    if (slash === -1) {
      if (rest !== FOLDER_KEEPER) here.push({ kind: "file", name: rest, entry })
      continue
    }
    const name = rest.slice(0, slash)
    const known = folders.get(name)
    folders.set(name, {
      kind: "folder",
      name,
      path: `${prefix}${name}`,
      files: (known?.files ?? 0) + (isFolderKeeper(entry.path) ? 0 : 1),
      created_at:
        known && known.created_at < entry.created_at
          ? known.created_at
          : entry.created_at,
      updated_at:
        known && known.updated_at > entry.updated_at
          ? known.updated_at
          : entry.updated_at,
    })
  }
  const byName = (a: { name: string }, b: { name: string }) =>
    a.name.localeCompare(b.name)
  return [...[...folders.values()].sort(byName), ...here.sort(byName)]
}

/** Each step of the breadcrumb to `folder`, from the top. */
export function crumbsOf(folder: string): { name: string; path: string }[] {
  const parts = folder === "" ? [] : folder.split("/")
  return parts.map((name, index) => ({
    name,
    path: parts.slice(0, index + 1).join("/"),
  }))
}

/** Every folder that holds a file, at any depth, with "" for the top, in name order. */
export function allFolders(files: WorkspaceFileEntry[]): string[] {
  const folders = new Set<string>([""])
  for (const entry of files) {
    for (
      let folder = parentOf(entry.path);
      folder !== "";
      folder = parentOf(folder)
    ) {
      folders.add(folder)
    }
  }
  return [...folders].sort((a, b) => a.localeCompare(b))
}
