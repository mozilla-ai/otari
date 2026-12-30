---
description: Create, switch, organize, and delete workspaces in the dashboard.
---

# Manage workspaces

For background on what workspaces are and how they fit into the organization, see [Organizations and workspaces](workspaces.md).

## Create a workspace

1. From the main dashboard, open the account menu in the bottom-left corner and choose **Settings**, then **Organization** → **Workspaces**.
2. Click **Create workspace**.
3. Give it a name, an optional description, and create it.

![The New workspace dialog, with a name and a description filled in.](assets/screenshots/manage-workspaces-create.png)

Workspaces inherit all provider keys available at the organization level. If a provider has multiple keys, you can choose which one a specific workspace should use, and which of its models the workspace can call.

To select which provider keys a workspace can use, open the workspace from the list and select its **Model & provider access** tab (for the workspace selected in the switcher, it is under **Workspace** in **Settings**); see [Control workspace access](model-providers.md#control-workspace-access).

## Manage a workspace

From the main dashboard, select the workspace in the top-left corner. It lists the workspaces you are a member of. Organization owners and admins are members of every workspace.

The sidebar of a workspace has **Activity**, **Traces**, **People**, **Guardrails**, **Routing**, **Models**, **Tools**, **MCP servers** and **API keys**, with **Create API key** above them. **People** lists the workspace's members and invitations, and is where people are added to it and their workspace role is set; see [Add people to a workspace](members.md#add-people-to-a-workspace).

Open the account menu in the bottom-left corner and choose **Settings**, then use the **Organization** group in the sidebar to move between different areas (the search field above the groups finds any setting you can open; see [Find a setting](run-the-dashboard.md#find-a-setting)):

* **Members & roles**: to invite members, set their organization role, and see every workspace each person is in.
* **Spend & budgets**: to define how much can be spent and over what period. To enforce the budget, you need to create a **spend ceiling** that applies it to an organization or workspace.
* **Providers**: to manage provider-key access. All workspaces within the organization can use the credentials for connecting to model providers, but you can also choose which provider keys a workspace can use (see **Create a workspace**, above).
* **Guardrails**: to check the content users send to a model. Each guardrail can be applied to specific workspaces and configured to either block requests that meet its conditions or record them for monitoring without blocking them.

## Organize workspaces by environment

For naming conventions and team patterns, see [How teams use workspaces](workspaces.md#how-teams-use-workspaces).

## Delete a workspace

1. From the main dashboard, open the account menu in the bottom-left corner and choose **Settings**, then **Organization** → **Workspaces**.
2. Open the menu at the end of the workspace you want to delete, choose **Delete**, and confirm the deletion.

![The Workspaces page, listing the organization's workspaces with a Delete action on each.](assets/screenshots/manage-workspaces-list.png)

A workspace that still holds API keys, aliases, routing policies, or usage cannot be deleted, and neither can the organization's last workspace; see [Constraints worth knowing](workspaces.md#constraints-worth-knowing).

Move any apps that still use this workspace before you delete it.
