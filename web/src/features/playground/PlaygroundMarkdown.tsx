import "katex/dist/katex.min.css"
import type { Components, Options } from "react-markdown"
import rehypeKatex from "rehype-katex"
import remarkMath from "remark-math-extended"
import { Markdown } from "@/design-system/content/Markdown"

// Preserve ordinary currency in model responses.
const remarkPlugins: NonNullable<Options["remarkPlugins"]> = [
  [remarkMath, { singleDollarTextMath: false }],
]
const rehypePlugins: NonNullable<Options["rehypePlugins"]> = [rehypeKatex]

export function PlaygroundMarkdown({
  children,
  components,
}: {
  children: string
  components?: Components
}) {
  return (
    <Markdown
      className="[&_.katex-display]:relative [&_.katex-display]:overflow-x-auto"
      components={components}
      remarkPlugins={remarkPlugins}
      rehypePlugins={rehypePlugins}
    >
      {children}
    </Markdown>
  )
}
