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

**Two animations run indefinitely on the first-run sheet**: the arc sweeping its
own border (`Dialog`'s `isScanning`) and the orb in the listening panel pinned
above its footer. The same arc, in danger ink, sweeps the boot screen's card for
as long as the dashboard keeps asking a gateway that has not answered
(`BootFrame`'s `isScanning`). They are the shape of the exception rather than
licence to add more, and what makes them one exception rather than several is
that none outlives the wait. Each runs only while the product is watching for an
answer that has not arrived, stops when it does, and carries nothing that is not
also in the text beside it.

They stop differently under `prefers-reduced-motion`, because they are different
machinery. The arc is CSS, so it holds still on its last frame. The orb is a
canvas the stylesheet cannot reach, so `SetupOrb` reads the preference itself
and passes `paused`. Anything else that would animate forever is decoration. See
[feedback.md](feedback.md).

**One transition answers the wait, on the same surface.** When the request the
sheet is watching for arrives, a wave rises from the listening panel and carries
the sheet into its payoff in the same frame (`setupTransition`, on the vendored
`distortion-waves`). It plays once, because the event it reports happens once.
The wave has 1.5s to get ready, or the payoff appears without it, and the payoff
takes input as soon as the front has crossed it, while the color is still
leaving its edges. Under `prefers-reduced-motion` the two faces swap at once and
the wave's code is never loaded.

**One moment answers the star, once.** Pressing Star on the GitHub prompt fills
the star, springs it from 1 to 1.3 and back through 0.95, grows a thin accent
ring out of it, and throws six short rays 14px outward (`starPop`). It is
decoration, not a wait, so it runs once, for less than half a second, and the
panel holds a beat after it before leaving. The ring and rays live in a fixed,
`aria-hidden`, `pointer-events-none` layer on `body`, because the rail clips its
own overflow and the panel unmounts under them. The moment is held while the
dashboard tab is hidden, since GitHub opens in a new tab, and plays once when the
tab is visible again. Under `prefers-reduced-motion` there is no movement: the
star fills and the panel fades over 150ms.

## Press

`scale(0.98)` at every size. One value, not a ladder: the ladder deepened with
size, so a wider button displaced further on a deeper value (0.57px at `sm`,
2.78px at `lg`, per edge). A full-width control does not press at all.

The pressed color step is what makes a flat transform enough. If a variant loses
its press color, the transform ladder has to come back with it.

## Focus

```css
outline: 2px solid var(--focus-ring-ink, var(--color-focus));
outline-offset: 2px;
```

Applied by a base rule on `:focus-visible`, so you get it for free. Two places need
the utility form (`focus-visible:otari-focus-ring`) because they reach into vendor
DOM: HeroUI's `.button` carries `outline-none`, and a checkbox's visual box is a
sibling of the element that actually takes focus.

The ring's ink is chosen by **the ground being ringed**, not by a list of
components: a control whose own fill is an accent or a status color takes the
theme's ink, everything else keeps `--color-focus`. Naming fills rather than
components is the point, because a list of variants goes stale silently the next
time someone builds a filled thing.

**Never remove a focus ring.** Never replace it with a box-shadow.

## Disabled

`opacity: 0.4`, product-wide, from `--disabled-opacity`. A disabled control has to
read as denied rather than merely quiet. The cursor is `not-allowed`.

Show a control disabled rather than hiding it when its absence would be confusing,
and only when it carries its own reason nearby.

## Cost

**Animate `transform` and `opacity`.** They are the two the compositor runs on its own,
without layout and without paint, which is what makes them smooth on a phone.

A property that changes geometry (`width`, `height`, `top`, `max-height`,
`grid-template-rows`) runs layout on every frame of the animation. That is sometimes the only
way to get the behavior, and then it is a decision with a reason in the rule's comment rather
than a default. Two in the tree, both deliberate:

- `.otari-detail-reveal` animates a grid track from `0fr` to `1fr` for 180ms, because the
  panel has to slide out from under its row without distorting its content or needing a magic
  `max-height`. No transform does that.
- `.otari-scan-border::after` interpolates `--scan-angle` into a conic gradient, which is a
  repaint per frame. `@property --scan-angle` is what makes it animate at all. It is bounded
  to one element at a time: an open dialog, or the boot screen's card before the app mounts.

**`will-change` is a loan, not a decoration.** It buys a compositor layer for an element that
is about to animate, and a layer costs memory for as long as the declaration is there. Add it
when an animation is about to start and take it off when it stops; a permanent `will-change`
is a permanent layer, and enough of them are slower than none. There are none in the tree
today, which is the right number until something is measured.

**Every animation answers `prefers-reduced-motion`.** Not customary here, required: the three
rules above all have an entry in the reduce block at the end of `design-system.css`, and the
scan arc's entry is the model for stopping motion without removing meaning.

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
