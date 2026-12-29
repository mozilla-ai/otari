import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it } from "vitest"
import { MessageBubble } from "./MessageBubble"

const MODEL = "openai:gpt-4o"
const FACTORIALS = String.raw`| Prime | Factorial |
| --- | --- |
| 11 | \(11! = 39{,}916{,}800\) |

\[
\begin{aligned}
2 + 6 &= 8 \\
8 + 120 &= 128
\end{aligned}
\]

\[\boxed{39{,}921{,}968}\]`

it("renders inline table math and display equations in provider reasoning", async () => {
  const user = userEvent.setup()
  render(
    <MessageBubble
      model={MODEL}
      turn={{ role: "assistant", content: "Answer", reasoning: FACTORIALS }}
    />,
  )

  await user.click(screen.getByRole("button", { name: "Reasoning" }))

  const [, factorial] = within(
    screen.getByRole("row", { name: /^11 / }),
  ).getAllByRole("cell")
  const [inline, aligned, boxed] = screen.getAllByRole("math")
  expect(within(factorial).getByRole("math")).toBe(inline)
  expect(inline.getAttribute("display")).toBeNull()
  expect(aligned.getAttribute("display")).toBe("block")
  expect(boxed.getAttribute("display")).toBe("block")
})

it("finishes streamed answer math and keeps code and dollar amounts literal", () => {
  const partial = String.raw`Answer: \(x^2`
  const { rerender } = render(
    <MessageBubble
      model={MODEL}
      turn={{ role: "assistant", content: partial }}
      isStreaming
    />,
  )
  expect(screen.queryByRole("math")).not.toBeInTheDocument()

  const answer = [
    partial + String.raw`\)`,
    "Prices range from $5 to $10.",
    "```text",
    String.raw`\(x^2\)`,
    "```",
    "",
    "$$",
    "y^2",
    "$$",
  ].join("\n")
  rerender(
    <MessageBubble
      model={MODEL}
      turn={{ role: "assistant", content: answer }}
    />,
  )

  const [inline, display] = screen.getAllByRole("math")
  expect(inline.getAttribute("display")).toBeNull()
  expect(display.getAttribute("display")).toBe("block")
  expect(screen.getByText(/Prices range from \$5 to \$10\./)).toBeVisible()
  expect(
    screen.getByText(String.raw`\(x^2\)`, { selector: "code" }),
  ).toBeVisible()
  expect(screen.getByRole("button", { name: "Copy text" })).toBeVisible()
})

it.each(["Use $$ in a shell: echo $$ prints PID", "Costs $$5 and $$10"])(
  "keeps dollar signs literal in %s",
  (content) => {
    render(
      <MessageBubble model={MODEL} turn={{ role: "assistant", content }} />,
    )

    expect(screen.getByText(content)).toBeVisible()
    expect(screen.queryByRole("math")).not.toBeInTheDocument()
  },
)

it("renders absolute values in a table without splitting the cells", () => {
  const content = String.raw`| Expression | Result |
| --- | --- |
| \(\lvert -2\rvert\) | 2 |`
  render(<MessageBubble model={MODEL} turn={{ role: "assistant", content }} />)

  const [, row] = screen.getAllByRole("row")
  const cells = within(row).getAllByRole("cell")
  expect(cells).toHaveLength(2)
  expect(within(cells[0]).getByRole("math")).toBe(screen.getByRole("math"))
  expect(cells[1]).toHaveTextContent(/^2$/)
})
