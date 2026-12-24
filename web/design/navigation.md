# Switching, filtering and disclosing

```text
Does it change route?
 ├── To a new destination                 -> a rail row (rail.md)
 └── To a sibling view with its own address -> ViewTabs
Does it change what the page is about, on one address?
 └── TabRow of Tab
Does it pick one of 4 or fewer values?    -> Segmented
Does it narrow the list on screen?
 ├── 5 or more values                     -> FilterSelect
 └── Several values at once               -> FilterMultiComboBox
Does it hide detail most people skip?
 ├── Inside a settings group              -> DisclosureRow
 └── Anywhere else                        -> Disclosure
```

## TabRow

Tabs are sibling surfaces: Overview, Members, Domains. The selected tab has a fill and no underline. Never a
tab for one value of a filter, and never a single tab.

```tsx
// Correct
<TabRow>
  <Tab isActive={tab === "members"} onPress={() => setTab("members")}>Members</Tab>
  <Tab isActive={tab === "domains"} onPress={() => setTab("domains")}>Domains</Tab>
</TabRow>

// Incorrect: a time range is a value, not a surface. Use Segmented
<TabRow>{ranges.map((r) => <Tab key={r} …>{r}</Tab>)}</TabRow>
```

- A row too long for a phone scrolls, and fades on the edge that has more. Pass `wraps` only when the tabs
  are the few answers to one question, where a hidden one reads as no answer.
- A count beside a label keeps a real space in the text: `Gates{" "}<span>1 blocked</span>`. Without it a
  screen reader says "Gates1".

## Segmented

One value of a closed set of four or fewer, all visible. `size` is `sm` (the default) beside 32px controls and
`md` beside 36px ones. Nothing else exists.

```tsx
// Correct
<Segmented label="Time range" value={range} onChange={setRange} options={RANGES} />

// Incorrect: seven segments wrap on a phone
<Segmented label="State" options={SEVEN_STATES} … />
```

`FilterSelect` takes a visible `label`, or an `ariaLabel` when the options already say what they are. Never
neither.

## FilterChips

Goes inside `Toolbar`. Its `children` are the filter controls, and it draws the chips they produce. `start` holds
the search, `end` the refresh.

```tsx
// Correct
<Toolbar>
  <FilterChips
    start={<SearchField label="Search requests" value={query} onChange={setQuery} />}
    end={<RefreshButton onRefresh={refetch} updatedAt={updatedAt} />}
    chips={[{ key: "provider", label: "Provider", value: "OpenAI", onClear: clearProvider }]}
  >
    <FilterSelect label="Provider" value={provider} onChange={setProvider} options={providers} />
  </FilterChips>
</Toolbar>

// Incorrect: names the value without its dimension, so nobody can tell why the list is short
chips={[{ key: "provider", label: "", value: "OpenAI", … }]}
```

- Pass `onClearAll` once there are two chips.
- Three filters or fewer. A fourth one is a sign that the search should do the job.
- Filter state lives in the address (`src/shared/helpers/urlState.ts`), so a reload and a shared link keep it.

## Disclosure

The heading is the button, and it says what opens: `Advanced limits`, never `More`. Never hide what is required,
broken or being decided. `DisclosureRow` takes `trailing` for a count, so the reader knows what is inside
without opening it.
