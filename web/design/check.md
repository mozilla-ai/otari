# Look at it

A page that passes every test can still look wrong. Open the pictures before you say it is done.

## See your page

```sh
LOOK=/people pnpm --dir web run e2e:look
```

It builds the dashboard, starts a gateway with sample data, opens that one route and writes
pictures to `web/look/<route>/`: with rows, empty and loading, at 390, 820, 1440 and 2200, in
light and dark. It also runs the line check. `LOOK` is the route as its file spells it, so a
detail page is `LOOK='/people/$personId'`. It builds once per run; to repeat without a build:

```sh
LOOK=/people pnpm --dir web exec playwright test --project=lines --grep "lines (on a page|in an? )"
```

- **Never keep mock data inside the app.** Every picture then shows its rows, so empty and loading prove nothing.
  Write the real hook in `src/shared/api/`. When the API is not built yet, put its answer, as a list, in `MOCKED` in
  `web/e2e/lines.spec.ts`, and every state works.
- `/workspaces` and `/settings` show their rows in the empty and loading pictures too: the rail reads the same address.
- **Changing a page that exists? Run it first**, then `mv web/look/people web/look/people-before`. The next run
  empties the folder.
- A page with no sample rows: add them in `web/e2e/lines.setup.ts`.
- A dialog or a side panel: add it to `OPENED` in `web/e2e/lines.spec.ts`. Its pictures come with
  its route's.
- In a spec, match a heading with `exact: true`: `Alerts` also matches `No alerts yet`.
- One component in every state: `pnpm --dir web run storybook`.

Open at least four: `with-rows-1440-light`, `with-rows-390-light`, `with-rows-1440-dark` and
`empty-1440-light`.

## What to look for

Answer each from the picture, never from the code. Fix every "no".

**In two seconds**

1. Can you say what the page is for, and what needs attention, without reading a sentence?
2. Is there one filled button per band, and is it the thing the band is for?
3. Is the title the largest text? (A `text-mono-figure` is the one exception.)

**What to cut**

4. Is every fact there once? Read each heading against the label under it.
5. Does every number answer something the request asked?
6. Cover each element in turn. If nobody would miss it, delete it.

**Rows**

7. Are all rows the same height, one line or a uniform two, with no word broken in the middle?
8. Do numbers align on the right, and does each lane start on one vertical edge?
9. Is color only on rows that need a person?

**Edges**

10. At 390, does everything fit without a sideways scroll, and does every control stand 44px tall?
11. Empty: does it say what the thing is, and offer the one action?
12. Loading: does it stand where the loaded page will, so nothing jumps?
13. Dark: is every line still visible, and is no surface white?
14. Put a 60-character name and a 200-character URL in a row. Does it still hold?

## Then the checks

```sh
make lint-web
pnpm --dir web run typecheck
pnpm --dir web test
```

Attach `with-rows-1440-light`, `with-rows-390-light` and one dark picture to the pull request.
When you changed a page that existed, attach the same pictures from before.
