# Forms and controls

## Which control?

```text
Is it text, a number or a date?
 ├── A secret being typed   -> SecretField. A secret handed out is a CopyField (actions.md)
 ├── More than one line     -> TextArea
 ├── Filters a list         -> SearchField
 └── Anything else          -> Field
Is it on or off?
 ├── Takes effect at once   -> Toggle
 └── Part of a form with a submit -> Checkbox
Is it one of a set?
 ├── It filters a list      -> Segmented for 4 or fewer, FilterSelect past that
 ├── Too long to scroll, or open-ended -> ComboBoxField (pickers.md)
 ├── 5 or fewer, and they need explaining -> RadioGroup
 └── Anything else          -> Select
Is it many of a set?
 ├── In a form              -> MultiSelect (pickers.md)
 └── In a toolbar           -> FilterMultiComboBox
```

`Select` and `FilterSelect` are not interchangeable. A form control wears its label above and speaks an
error. A filter wears its label beside and never does.

## Field

```tsx
// Correct
<Field
  label="Name"
  value={name}
  onChange={setName}
  placeholder="checkout-service"
  description="Lowercase, hyphens, no spaces."
  isInvalid={Boolean(error)}
  errorMessage={error}
/>

// Incorrect: the placeholder is the label, so the field is nameless once someone types
<Input placeholder="Name" value={name} onChange={setName} />
```

- **The label is always visible.** A placeholder is an example, never a label or an instruction.
- **A `description` changes what someone types**: a format, a limit, a consequence. Never
  "Enter the name of your key".
- **`shouldReserveMessage` is on by default** and holds one line, so an error does not move the form. Set
  it to `false` on a field with no `description`, in a dialog too, in a table row and in a toolbar. An error there
  opens a line of its own, which beats a permanent hole.
- An error replaces the description. It says how to fix it: `No spaces. Use a hyphen.`
- **Mark required the same way across a form.** `isRequired` on every field that is, a group included,
  or on none when all of them are. Never type a `*`: the control draws it.
- `onChange` hands you the value, never an event.
- `Field` has no `type` for an email or a URL. Use the default, as `FederationRulesDialog` does. Several addresses go in
  one `TextArea`, as `Invite member` does.

## Signatures

Every form control says the same things the same way: `label`, `value`, `onChange`, `description`,
`isRequired`, `isDisabled`, `isInvalid`, `errorMessage`, `shouldReserveMessage`. `Toggle` and `Checkbox` say
`isSelected` for `value`. A new control uses these names. `FilterSelect` is a filter and says `disabled`.

## Validation timing

In a form, validate on submit. Never on a keystroke: it tells someone they are wrong before they have finished.

On a page that saves itself, blur and Enter commit, and only when the value changed. A save that
worked says nothing. One that was refused keeps the value and puts the message in the row through
`SettingRow`'s `error`. `useAutosave` holds that state, one per control.

## Toggle and Checkbox

`Toggle` acts now. `Checkbox` waits for a submit. Swapping them lies about when it happens.

```tsx
// Correct: a setting that saves itself
<SettingRow label="Allow passkeys"
  control={<Toggle label="Allow passkeys" isSelected={isOn} onChange={save} />} />

// Incorrect: a switch that does nothing until Save
<Toggle label="Allow passkeys" isSelected={draft} onChange={setDraft} />
<Button variant="primary" onPress={save}>Save</Button>
```

- `Toggle`'s `label` is its accessible name and is not drawn. The `SettingRow` draws it.
- `Checkbox` draws its children. When the same words repeat on a page, pass an `ariaLabel` that
  contains them.
- Say what on means: `Allow passkeys`. Never `Disable passkeys`, where off is a double negative.

## Field height

A field is **36px**, **32px** in a dense place, and **44px** below `md`. **No call site sets a height.**
The container decides:

| Place | Component that sets it |
| --- | --- |
| `.otari-toolbar` | `Toolbar` |
| `.otari-pagination` | `TablePagination` |
| `.otari-settings` | `SettingsGroup`, only with `isBounded` |

A new dense place declares `--field-height` and `--field-padding-block` in `design-system.css`. It never
restyles `.input` through a descendant rule, which no control inside could then override.

Text in a field is 16px on touch, set globally. iOS zooms the page into anything smaller.

## Control rows

In a row of controls laid out `items-end`, a field's box includes the message line it reserves. So a
button beside it holds the same line, through `FieldAction`.

```tsx
// Correct
<FieldAction><Button onPress={remove}>Remove</Button></FieldAction>

// Incorrect: a guessed number, wrong when the caption changes
<Button className="pb-2" onPress={remove}>Remove</Button>
```

When a field's own message can wrap, such as one input with a submit beside it, put the button inside
the field next to the input, and let the message run under both. `PasskeysCard` is the page to copy.

## Order

Fields go in the order someone thinks: what it is, what it applies to, then limits. Everything with a
good default goes last, inside a `Disclosure` when there are three or more.
