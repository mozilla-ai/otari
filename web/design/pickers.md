# Pickers

For a set too long for a `Select`. Which control, and the rules every field shares, are in
[forms.md](forms.md).

## ComboBoxField

One value, found by typing. Past about 15 options use this, and below that use a `Select`.

- **`value` is the option's `value`.** The input shows its `label`.
- **It filters nothing.** Match and cap the list yourself, from `onQueryChange`, and say when you cut
  it: "Showing 50 of 300".
- **`hint`** is a muted second line that tells two equal labels apart, such as an id. Never a second
  description of the label.
- **`allowsCustomValue`** is for a list that is a shortcut and not a limit. Say in `description` what
  happens to text that matches nothing.
- **Say which empty it is.** `noMatchesMessage` is about what was typed, `emptyMessage` about a source
  with nothing in it, and `isSourceEmpty` picks between them.

```tsx
// Correct
<ComboBoxField
  label="Model"
  value={model}
  onChange={setModel}
  options={matches}
  onQueryChange={setQuery}
  isSourceEmpty={models.length === 0}
  emptyMessage="Add a provider key to see its models."
  noMatchesMessage="No model matches."
/>

// Incorrect: 300 options to scroll, and no way to type
<Select label="Model" value={model} onChange={setModel} options={all} />
```

`ModelComboBox` and `UserComboBox` are this field for a model and a person. Use them before building
another.

## MultiSelect

Many values in a form. In a toolbar use `FilterMultiComboBox`.

- Chips sit under the search, so the control never moves while someone picks.
- A picked option stays in the list, checked, and the order never changes.
- `countNoun` is a pair, `{ one: "person", other: "people" }`, or "1 people" ships.
- `maxVisible` caps what is drawn, never what is searched.

```tsx
// Correct
<MultiSelect
  label="Members"
  value={ids}
  onChange={setIds}
  options={people}
  countNoun={{ one: "person", other: "people" }}
/>

// Incorrect: 40 checkboxes push the submit off the screen
{people.map((p) => <Checkbox key={p.id} …>{p.label}</Checkbox>)}
```

For a set of five or fewer that never grows, a column of `Checkbox`es shows them all at once, and is
better.
