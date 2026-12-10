// Otari Files as the dashboard sees it: the signed-in person's own files in the
// selected workspace, or with `shared` the workspace's shared files, addressed
// by path. The same files an agent reaches with an API key, so a list here can
// change between two reads without the page doing anything.
//
// `undefined` is "no workspace selected yet", which every read declines to run on.

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import type {
  WorkspaceFileEntry,
  WorkspaceFileList,
  WorkspaceFileText,
} from "@/client"
import { apiFetch, apiStream, longRequestSignal } from "@/shared/api/client"
import { WORKSPACE_FILES, workspaceMeta } from "@/shared/api/queryKeys"

const ROOT = "/workspace-files"

/** The query string naming the tree: the workspace, and whether it is the shared one. */
function treeQuery(workspaceId: string, shared: boolean): string {
  const query = `workspace_id=${encodeURIComponent(workspaceId)}`
  return shared ? `${query}&shared=true` : query
}

function contentPath(
  workspaceId: string,
  shared: boolean,
  path: string,
  route: "content" | "raw" = "content",
): string {
  return `${ROOT}/${route}?${treeQuery(workspaceId, shared)}&path=${encodeURIComponent(path)}`
}

/** The file's bytes, for a download of a file the editor cannot show. */
export async function fetchWorkspaceFileBlob(
  workspaceId: string,
  path: string,
  shared = false,
): Promise<Blob> {
  const response = await apiStream(
    contentPath(workspaceId, shared, path, "raw"),
  )
  return response.blob()
}

/** Fetches a file's bytes for a download; the caller saves the blob. */
export function useDownloadWorkspaceFile(
  workspaceId: string | undefined,
  shared = false,
) {
  return useMutation({
    mutationFn: (path: string) =>
      fetchWorkspaceFileBlob(workspaceId as string, path, shared),
  })
}

// The page builds folders from the whole tree, so it follows the pages up to a
// bound; past it the list says it has more, and the page says so.
const PAGE_SIZE = 1000
const MAX_PAGES = 20

async function fetchWholeTree(
  workspaceId: string,
  shared: boolean,
): Promise<WorkspaceFileList> {
  const base = `${ROOT}?${treeQuery(workspaceId, shared)}&limit=${PAGE_SIZE}`
  let page = await apiFetch<WorkspaceFileList>(base)
  const data = [...page.data]
  for (
    let pages = 1;
    page.has_more && page.next_cursor && pages < MAX_PAGES;
    pages++
  ) {
    page = await apiFetch<WorkspaceFileList>(
      `${base}&cursor=${encodeURIComponent(page.next_cursor)}`,
    )
    data.push(...page.data)
  }
  return { ...page, data }
}

export function useWorkspaceFiles(
  workspaceId: string | undefined,
  shared = false,
) {
  return useQuery({
    queryKey: [WORKSPACE_FILES, workspaceId, shared, "list"],
    meta: workspaceMeta(workspaceId),
    queryFn: () => fetchWholeTree(workspaceId as string, shared),
    enabled: workspaceId !== undefined,
    staleTime: 10_000,
  })
}

export function useWorkspaceFileText(
  workspaceId: string | undefined,
  path: string,
  shared = false,
) {
  return useQuery({
    queryKey: [WORKSPACE_FILES, workspaceId, shared, "text", path],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceFileText>(
        contentPath(workspaceId as string, shared, path),
      ),
    enabled: workspaceId !== undefined && path !== "",
    staleTime: 0,
  })
}

export function useSaveWorkspaceFile(
  workspaceId: string | undefined,
  shared = false,
) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ path, content }: { path: string; content: string }) =>
      apiFetch<WorkspaceFileEntry>(
        contentPath(workspaceId as string, shared, path),
        {
          method: "PUT",
          body: JSON.stringify({ content }),
        },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACE_FILES, workspaceId],
      })
    },
  })
}

export function useDeleteWorkspaceFile(
  workspaceId: string | undefined,
  shared = false,
) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (path: string) =>
      apiFetch<void>(contentPath(workspaceId as string, shared, path), {
        method: "DELETE",
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACE_FILES, workspaceId],
      })
    },
  })
}

export function useUploadWorkspaceFiles(
  workspaceId: string | undefined,
  shared = false,
) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (uploads: { path: string; file: File }[]) =>
      Promise.all(
        uploads.map(({ path, file }) =>
          apiFetch<WorkspaceFileEntry>(
            contentPath(workspaceId as string, shared, path, "raw"),
            {
              method: "PUT",
              body: file,
              // A file's upload time scales with its size, not with one hop.
              signal: longRequestSignal(),
              headers: {
                "Content-Type": file.type || "application/octet-stream",
              },
            },
          ),
        ),
      ),
    onSettled: () => {
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACE_FILES, workspaceId],
      })
    },
  })
}

export function useMoveWorkspaceFile(
  workspaceId: string | undefined,
  shared = false,
) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (move: { path: string; to: string }) =>
      apiFetch<WorkspaceFileEntry>(
        `${ROOT}/move?${treeQuery(workspaceId as string, shared)}`,
        { method: "POST", body: JSON.stringify(move) },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACE_FILES, workspaceId],
      })
    },
  })
}

/** Removes a folder and every file under it, keeper included. */
export function useDeleteWorkspaceFolder(
  workspaceId: string | undefined,
  shared = false,
) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (path: string) =>
      apiFetch<void>(
        `${ROOT}/folder?${treeQuery(workspaceId as string, shared)}&path=${encodeURIComponent(path)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACE_FILES, workspaceId],
      })
    },
  })
}
