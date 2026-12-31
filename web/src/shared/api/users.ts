import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import type { UpdateUserRequest, User } from "@/client"
import { apiFetch } from "@/shared/api/client"
import { fetchAllRows } from "@/shared/api/paging"
import { BUDGETS, ORGANIZATION_MEMBERS, USERS } from "@/shared/api/queryKeys"

const fetchAllUsers = () => fetchAllRows<User>("/users")

// Gated for the same reason as `useBudgets` above.
export function useUsers(enabled = true) {
  return useQuery({
    queryKey: [USERS],
    queryFn: fetchAllUsers,
    staleTime: 60_000,
    enabled,
  })
}

// A user write also changes a budget's usage rollup, and what the organization
// roster reads off the user row.
function invalidateUserViews(
  queryClient: ReturnType<typeof useQueryClient>,
): void {
  void queryClient.invalidateQueries({ queryKey: [USERS] })
  void queryClient.invalidateQueries({ queryKey: [BUDGETS] })
  void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
}

export function useUpdateUser() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: UpdateUserRequest }) =>
      apiFetch<User>(`/users/${encodeURIComponent(id)}`, {
        method: "PATCH",
        body: JSON.stringify(body),
      }),
    onSuccess: () => invalidateUserViews(queryClient),
  })
}
