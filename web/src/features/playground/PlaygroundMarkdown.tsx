import "katex/dist/katex.min.css"
import type { Components, Options } from "react-markdown"
import rehypeKatex from "rehype-katex"
import remarkMath from "remark-math-extended"
import { Markdown } from "@/design-system/content/Markdown"

const remarkPlaygroundMath: NonNullable<Options["remarkPlugins"]>[number] =
  function () {
    remarkMath.call(this)
    // Keep dollar fences for display math and leave dollar signs in prose literal.
    const data = this.data() as {
      micromarkExtensions?: { text?: Record<number, unknown> }[]
    }
    const syntax = data.micromarkExtensions?.at(-1)
    if (syntax?.text) delete syntax.text["$".charCodeAt(0)]
  }

const remarkPlugins: NonNullable<Options["remarkPlugins"]> = [
  remarkPlaygroundMath,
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
      className="
        [&_.katex-display]:relative [&_.katex-display]:overflow-x-auto [&_.katex-display]:overscroll-x-contain
        [&_.katex-display]:overflow-y-hidden [&_.katex-display]:py-2
        [&_:not(.katex-display)>.katex]:relative [&_:not(.katex-display)>.katex]:inline-block
        [&_:not(.katex-display)>.katex]:max-w-full [&_:not(.katex-display)>.katex]:overflow-x-auto [&_:not(.katex-display)>.katex]:overscroll-x-contain
        [&_:not(.katex-display)>.katex]:overflow-y-hidden [&_:not(.katex-display)>.katex]:align-middle
      "
      components={components}
      remarkPlugins={remarkPlugins}
      rehypePlugins={rehypePlugins}
    >
      {children}
    </Markdown>
  )
}
