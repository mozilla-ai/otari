# Motion and accessibility

## Durations

| Value | For |
| --- | --- |
| 100ms, ease-out | A control's color change (a button, a chip) |
| 150ms, ease-smooth | A rail row, a disclosure chevron, a knob's travel |
| 250ms, ease-out-fluid | A drawer or overlay sliding in |
| 0 | Everything, under `prefers-reduced-motion` |

**Every transition is guarded.** Write `motion-reduce:transition-none` beside every
`transition-*`. A vestibular disorder is not an edge case, and the guard costs one
utility.

**A dashboard page has no motion of its own.** The components bring what there is. Anything that loops,
bounces, fades in on load or staggers is decoration, and is not added.

Exceptions, each of which reports something real and has its reduced-motion form:

| Motion | Runs only while | Reduced motion |
| --- | --- | --- |
| The arc on a waiting frame (`isScanning`), and the first-run sheet's orb | The product waits for an answer that has not come | Holds still |
| The wave that carries the first-run sheet to its payoff | Once, when the first request lands | The two faces swap |
| The star's pop on the GitHub prompt | Once, under half a second | It fills, and the panel fades |

A new one has to pass both tests: it runs only while something real is happening, and it says nothing the text
beside it does not.

## Press

`scale(0.98)` and a color step, from the component. A full-width control does not scale: it is too wide to
move that far.

## Focus

```css
outline: 2px solid var(--focus-ring-ink, var(--color-focus));
outline-offset: 2px;
```

Applied by a base rule on `:focus-visible`, so you get it for free. Two places need
the utility form (`focus-visible:otari-focus-ring`) because they reach into vendor
DOM: HeroUI's `.button` carries `outline-none`, and a checkbox's visual box is a
sibling of the element that actually takes focus.

A control filled with the accent or a status color takes the theme's ink for its ring. Everything else keeps
`--color-focus`.

**Never remove a focus ring.** Never replace it with a box-shadow.

## Disabled

`opacity: 0.4`, product-wide, from `--disabled-opacity`. A disabled control has to
read as denied rather than merely quiet. The cursor is `not-allowed`.

Show a control disabled rather than hiding it when its absence would be confusing,
and only when it carries its own reason nearby.

## Cost

**Animate `transform` and `opacity`.** They are the two the compositor runs on its own,
without layout and without paint, which is what makes them smooth on a phone.

Never `width`, `height`, `top` or `max-height`: each runs layout on every frame. Two exceptions exist and say
why in their rule: `.otari-detail-reveal` and `.otari-scan-border::after`.

Never leave `will-change` on an element at rest. Each one holds a layer in memory.

## Touch

**44px is the floor, everywhere.** Express it as `min-h-11` (or a 44x44 flex box for
an icon-only control), not as padding, so a longer label grows the target instead of
breaking it.

The phone floor in `globals.css` reaches `[data-slot="button"]` and `.button`, the
class `buttonVariants()` gives a link or trigger drawn as a button, so a new one is
44px without a per-site `max-md:min-h-11`.

Two ways a small visual keeps a large target:
- An icon glyph is 16px inside a 44x44 flex container.
- A 24px toggle track grows its hit area with a `before:` pseudo-element
  (`before:-inset-y-2.5`), absolutely positioned so the row does not move.

`DismissChip`'s remove button is drawn 24px and reaches 44px on a coarse pointer
the way the toggle does, with a `before:` bleed (`pointer-coarse:before:-inset-2.5`).
Two bleeds in a wrapped row overlap unless the rows are 44px apart, so every row that
holds these chips sets `pointer-coarse:gap-y-5` (24px + 20px). A new host of the chip
does the same, or a press near a seam dismisses the neighboring filter. A fine pointer
sees neither change.

Hover is never the only channel. A hover state that carries information alone does
not exist on a phone: pair it with a fill *and* an ink change, as the rail rows do.
A hover rule written in plain CSS goes inside `@media (hover: hover)`, or a tap
leaves it applied until the next tap elsewhere; Tailwind's `hover:` already is.

The platform's own touch chrome is off once, in `globals.css`: no double-tap
delay on a control, no long-press selection of a button's label, and no vertical
overscroll on the document. HeroUI already clears the tap highlight. A field
does not take focus by itself on a touch screen (`allowsFieldAutoFocus`, applied
by the field primitives), because that raises the keyboard over a dialog its
reader has not yet seen.

## Names

- Every icon-only control takes an `aria-label`.
- Every chart takes an `ariaLabel`; a chart without one is a picture.
- Every `Meter` takes an `ariaLabel`, because a bar has no text.
- A status is never color alone. `SeverityMark` ships a word beside the mark.
- `DataTable` takes a required `ariaLabel`, because "Table" is not a name.

## Cursor

`button`, `summary`, `[role="button"]`, `[role="switch"]` and `[role="tab"]` take
`cursor: pointer` from one base rule, keyed on what the element is rather than on a
class a call site has to remember. A disabled one takes `not-allowed`.
