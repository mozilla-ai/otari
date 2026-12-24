# Feedback

Every message names what happened, what it means for the reader, and the one control that helps.

## Which one?

```text
Did a request fail?
 ├── The whole page          -> PageError
 ├── In a dialog             -> that dialog's `error`
 ├── One setting's save      -> that SettingRow's `error`
 └── Anything else           -> ErrorBanner, above the data it concerns
Is a standing condition changing what the reader should do?
 ├── Something is wrong or about to be -> InfoBanner tone="warning"
 └── A mode, such as read-only         -> InfoBanner tone="info"
Is there nothing to show?
 ├── None was ever created   -> EmptyState
 └── A filter or range emptied it -> EmptyMessage
Is it loading?
 ├── The whole route         -> PageLoading
 ├── A table                 -> DataTable's isLoading
 └── A block of known size   -> Skeleton
Did an action succeed?
 ├── The page shows the result -> nothing
 └── It is out of sight, or one call undoes it -> a toast, through useToast
```

## ErrorBanner and PageError

`error` takes the value you caught, typed `unknown`, never a string. With no error it renders nothing,
so never wrap it in a condition.

```tsx
// Correct
<ErrorBanner error={keys.error} />

// Incorrect: a provider's own words can carry a secret or an internal name
<InfoBanner tone="warning">{error.response.data.detail}</InfoBanner>
```

**Never render a raw `detail`, a stack trace or a provider's message.** `ErrorBanner` runs
`errorMessage()`, which is the sanitized path. That is security, not style.

`PageError` takes `children`, a sentence on what to do next, and one `action`.

## InfoBanner

`tone` is `info` (the default) or `warning`. Nothing else exists. For a condition that is true now and
would change what the reader does. Never for how the page works.

```tsx
// Correct
<InfoBanner tone="warning">
  Data platform has spent 92% of its budget. Its requests stop in about two days.
</InfoBanner>

// Incorrect: true every day, for everyone
<InfoBanner>Webhooks let you receive events in your own systems.</InfoBanner>
```

## EmptyState and EmptyMessage

`EmptyState` is for a page or band where none was ever created. It says what the thing is and offers
the page's own create action. It takes `actionLabel` and `onAction`, never a button. No box, no line,
no illustration. The page's own create button stays in its heading row, and both open one dialog. While it shows, hide the toolbar and the numbers: a search over nothing is noise.

```tsx
// Correct
<EmptyState
  title="No API keys yet"
  description="An application signs in to the gateway with a key."
  actionLabel="Create API key"
  onAction={openCreate}
/>

// Incorrect: says what the reader can see, and offers no way out
<EmptyMessage>No data.</EmptyMessage>
```

`EmptyMessage` is one line where rows would be: `No keys match this filter.` It is the table's
`emptyContent`. When a person cannot create one, say who can and leave the button out.

## Loading

**What loads stands where the loaded thing will stand**, so nothing moves when it lands.

- `DataTable`: `isLoading`. Add `loadingRows` when you know how many are coming.
- `Skeleton`: a box, `className` gives its width and height and nothing else. Never more than one per
  thing being waited for.
- `PageLoading`: `label` says what: `Loading API keys…`.
- **Test for data, not for the request**: show loading while `isLoading`, never while `isFetching`,
  or every background refresh blanks the page.

```tsx
// Correct: the heading holds, the rows wait
<Band title="People"><DataTable isLoading={people.isLoading} … /></Band>

// Incorrect: the whole band appears late and pushes the page down
{people.isLoading ? <Spinner /> : <Band title="People">…</Band>}
```

## Toast

A confirmation that leaves after 5 seconds. Show one only when **the reader cannot see the result
where they are**, or when it carries Undo.

```tsx
// Correct
toast.show({ title: "API key disabled", actionLabel: "Undo", onAction: enable })

// Incorrect: a failure that leaves in five seconds is one nobody read
toast.show({ title: "Could not save", description: errorMessage(error) })
```

- **Never a failure.** That belongs where the work was.
- **Never for a row that appeared, changed or left** in the list on screen, a switch, or a dialog
  whose effect is behind it. The change is the confirmation.
- Undo only when one existing call puts the same object back. Doing the undo shows nothing.
- Call `useToast().show()`. Never render `Toast` yourself.
- Read the name you need into a constant before the mutation: the delete dialog clears its target in
  the same `onSuccess`.
