import type { ApiKey, User } from "@/client"

/**
 * `GET /users` lists every tenant's people, so an owner picker fed it directly
 * would offer another organization's people.
 */
export function organizationUsers(
  users: User[],
  memberLabels: ReadonlyMap<string, string>,
  organizationKeys: readonly Pick<ApiKey, "user_id">[],
): User[] {
  const owners = new Set(
    organizationKeys.flatMap((key) => (key.user_id ? [key.user_id] : [])),
  )
  return users.filter(
    (user) => memberLabels.has(user.user_id) || owners.has(user.user_id),
  )
}
