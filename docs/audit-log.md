# Audit log

Otari records who changed a key, budget, guardrail, member, policy or other
security setting, when, and what the setting was before and after. Each change
is written in the same database transaction as the change itself, so a change
that fails leaves no event, and no change is saved without one.

## What is recorded

| Area | Rows |
| --- | --- |
| API keys | `api_keys` (name, owner, expiry, active, scopes, model and tool allow-lists, budgets), `api_key_federation_rules` |
| Budgets | `budgets`, `scoped_budgets` (spend ceilings), `workspace_budget_defaults` |
| Guardrails | `organization_guardrails`, `organization_guardrail_definitions`, `organization_guardrail_workspaces` |
| People | `organization_member` (role, status), `workspace_member`, `invitation`, `organization_domain` |
| Organization and workspaces | `organization` (name, SSO required, break glass), `workspace` (trace content settings), `oidc_connection` |
| Providers and routing | `org_provider_keys`, `workspace_provider_policies`, `routing_policies`, `model_aliases`, `workspace_mcp_servers` |

Each event says:

- **Who:** `actor.kind` is how the change was authenticated: `session` (a
  dashboard sign-in), `master_key`, `api_key`, or `system` (a background worker
  or the `config.yml` sync at startup). `actor.user_id` and `actor.email` name
  the person, and `actor.key_id` the API key. The email is read from the
  account when you list events, so it is empty once the account is deleted.
- **What:** `resource_type` (the table), `resource_id` (the row), `action`
  (`create`, `update` or `delete`), and `changes`, with the old and new value of
  each audited column the change touched. A deleted row lists the values it had.
- **When and where:** `occurred_at`, `organization_id`, `workspace_id`, and the
  `trace_id` of the request that made the change.

A secret is never stored. A key's hash, a provider key or a guardrail
credential reads `"<set>"` or `null`, so a rotation shows as
`{"old": "<set>", "new": "<set>"}`.

Counters that change on every request, such as spend and last-used times, are
not recorded.

## Read the log

Organization owners and admins read their organization's events, signed in
to the dashboard or with a
[personal access token](read-otari-from-your-agent.md#create-an-access-token):

```bash
curl "https://otari.example.com/api/v1/organizations/me/audit-events?resource_type=api_keys&limit=50" \
  -H "Authorization: Bearer $OTARI_ACCESS_TOKEN"
```

Events come newest first. Pass the response's `next_cursor` as `cursor` for the
next, older page. Narrow the list with `workspace_id`, `resource_type`,
`resource_id`, `actor_user_id`, `since` and `until`.

`GET /api/v1/organizations/me/audit-events/export` takes the same filters and
returns every matching event as CSV, with `changes` as a JSON column.

The deployment operator reads every organization's events, and deployment-wide
ones such as a budget no organization owns, at `GET /api/v1/admin/audit-events`
and `GET /api/v1/admin/audit-events/export`.

## Retention

Events are deleted `audit_retention_days` after the change (400 by default, set
with `OTARI_AUDIT_RETENTION_DAYS`). An event outlives the organization, person
and row it names until then.

## Limits

The log records changes made through Otari. A change made directly in the
database, and rows the database deletes by cascade (such as a workspace's
guardrail links when the workspace is deleted), are not recorded.
