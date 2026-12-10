/**
 * A `getByText` matcher for text that may be split across child elements, as
 * `MiddleTruncate` splits it: the innermost element whose whole text is `text`.
 */
export function fullText(text: string) {
  return (_content: string, element: Element | null) =>
    element?.textContent === text &&
    !Array.from(element.children).some((child) => child.textContent === text)
}
