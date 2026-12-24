# Page recipes

Copy the structure of the page a recipe names. Where that page and these docs disagree, the docs win.

```text
What is the page for?
 ├── A set of records to scan           -> Table page
 ├── Settings to change                 -> Settings page
 ├── One record, opened from a list     -> Detail page
 ├── Reading a record without leaving the list -> PeekPanel, over the table page
 ├── Numbers about a period             -> Table page, with a KpiStrip above the toolbar
 └── Making or editing one thing        -> not a page. A FormDialog over the list
```

## Table page

Copy `src/features/agentRecommenders/AgentRecommendersPage.tsx`. With search and filters, copy
`src/features/keys/KeysPage.tsx`.

```tsx
<PageStack>
  <PageIntro
    title="Webhooks"
    action={<Button variant="primary" onPress={openCreate}>Add webhook</Button>}
  />
  <ErrorBanner error={webhooks.error} />
  {isEmpty ? (
    <EmptyState
      title="No webhooks yet"
      description="A webhook sends each event you pick to a URL of yours."
      actionLabel="Add webhook"
      onAction={openCreate}
    />
  ) : (
    <DataTable
      ariaLabel="Webhooks"
      columns={columns}
      rows={rows}
      getRowKey={(row) => row.id}
      isLoading={webhooks.isLoading}
      mobileLayout="cards"
    />
  )}
</PageStack>
```

```tsx
const columns: DataTableColumn<Webhook>[] = [
  {
    id: "url",
    header: "URL",
    isRowHeader: true,
    cell: (row) => (
      <span className="block max-w-80 truncate text-foreground" title={row.url}>
        {row.url}
      </span>
    ),
  },
  { id: "state", header: "State", cell: (row) => <WebhookStateMark state={row.state} /> },
  {
    id: "last",
    header: "Last delivery",
    align: "end",
    cell: (row) => (
      <span className="text-mono-caption text-muted">{formatRelative(row.last_delivery_at)}</span>
    ),
  },
  {
    id: "actions",
    header: "Actions",
    align: "end",
    cell: (row) => (
      <RowActionRow>
        <RowAction icon={FiEdit2} label="Edit…" onPress={() => setEditing(row)} />
        <RowAction icon={FiTrash2} label="Delete…" isDestructive onPress={() => setPendingDelete(row)} />
      </RowActionRow>
    ),
  },
]
```

Add only what the page needs, in this order:

| Part | Add it when | Never |
| --- | --- | --- |
| `InfoBanner` | A standing condition changes what to do | To explain the page |
| `KpiStrip` | 3 to 5 figures were asked for, and the rows do not already show them | For 1 or 2 figures, or above a list of 10 rows |
| `Toolbar` | The list can pass 25 rows, or a filter was asked for | Above a list that fits on one screen |
| `BulkActionBar` | One act on many rows is a real job | "In case it is useful" |
| `TablePagination` | The endpoint pages | Below 25 rows in total |

Two collections on one page are two `Band`s, each with its own table and its own action.

## Settings page

Copy `src/features/tools/ToolsGuardrailsPage.tsx`.

```tsx
<PageStack>
  <PageIntro title="Notifications" />
  <SettingsGroup title="Spend" isBounded>
    <SettingRow
      label="Email me when a budget runs out"
      control={<Toggle label="Email me when a budget runs out" isSelected={isOn} onChange={save} />}
    />
  </SettingsGroup>
</PageStack>
```

- Independent settings save themselves, through `useAutosave`: a toggle and a select on change, a
  text field on blur or Enter. No Save button, and no "Saved".
- Settings that only make sense together get one `primary` Save, last in their group. Never one
  Save for the page: it cannot say what it is about to write.
- `help` is a consequence the label does not carry. Most rows have none.

## Detail page

Copy `src/features/rules/RulePage.tsx`.

```tsx
<PageStack>
  <BackLink to="/guardrails" label="Guardrails" />
  <PageIntro title={rule.name} action={<Button onPress={openEdit}>Change spend limit</Button>} />
  <ErrorBanner error={error} />
  <Section>{/* 3 to 6 facts, each a text-overline label over its value */}</Section>
  <Band title="People">…</Band>
</PageStack>
```

- The title is the record's own name, never "Webhook details".
- Its action is `ghost`, unless the page exists to do one thing.
- A missing record renders `EmptyState` and a `BackLink`, never a blank page.

## Create and edit

Copy `src/features/budgets/OrganizationBudgetDialog.tsx`. One component serves both, and
[dialogs.md](dialogs.md) has its rules.

```tsx
<FormDialog
  isOpen={isOpen}
  onOpenChange={onOpenChange}
  title={isEdit ? "Edit webhook" : "New webhook"}
  submitLabel={isEdit ? "Save" : "Add webhook"}
  onSubmit={submit}
  isPending={write.isPending}
  isDirty={isDirty}
  error={write.error}
>
  <Field label="URL" value={url} onChange={setUrl} autoFocus shouldReserveMessage={false} />
</FormDialog>
```
