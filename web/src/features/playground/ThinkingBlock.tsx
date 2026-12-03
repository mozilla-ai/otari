import { Disclosure } from "@/design-system/navigation/Disclosure"
import { PlaygroundMarkdown } from "./PlaygroundMarkdown"

/** Provider reasoning is a titled section in the flat transcript, matching Disclosure. */
export function ThinkingBlock({ content }: { content: string }) {
  return (
    <Disclosure heading="Reasoning">
      <PlaygroundMarkdown>{content}</PlaygroundMarkdown>
    </Disclosure>
  )
}
