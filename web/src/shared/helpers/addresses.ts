// Addresses pasted as a list, separated by commas, semicolons or whitespace,
// deduplicated without regard to case.
export function parseAddresses(text: string): string[] {
  const seen = new Set<string>()
  return text.split(/[\s,;]+/).filter((address) => {
    const key = address.toLowerCase()
    if (address === "" || seen.has(key)) return false
    seen.add(key)
    return true
  })
}

/**
 * The pieces of a pasted list of recipients. `Jane Doe <jane@x.com>`, as a mail
 * client writes one, is its address alone; any other text is split like
 * `parseAddresses`, so a piece may not be an address. A bare address beside a
 * bracketed one, as in `bob@x.com Jane Doe <jane@x.com>`, is a piece too.
 */
export function splitRecipients(text: string): string[] {
  if (!/<[^<>\s]+>/.test(text)) return parseAddresses(text)
  // A quoted name or a comment may hold a comma or an address of its own.
  const pieces = text
    .replace(/"[^"]*"|\([^()]*\)/g, " ")
    .split(/[,;\n]+/)
    .flatMap((one) => {
      const bracketed = [...one.matchAll(/<([^<>\s]+)>/g)].map(
        ([, address]) => address,
      )
      if (bracketed.length === 0) return [one]
      // Some mail clients repeat the address as the name, in single quotes.
      const bare = one
        .replace(/<[^<>\s]+>/g, " ")
        .split(/\s+/)
        .map((piece) => piece.replace(/^'(.*)'$/, "$1"))
      return [...bracketed, ...bare.filter(looksLikeAddress)]
    })
  return parseAddresses(pieces.join(" "))
}

// A space, an invisible character, or a character that only a display name, comment, quoted text, list or domain literal needs.
const NOT_IN_A_PLAIN_ADDRESS = /[\p{C}\p{Z}"(),:;<>[\\\]]/u

/**
 * Whether the server could accept this as an address: a plain address with one
 * `@`, and a dot inside the domain with no empty label. The same shape
 * `normalized_address` checks, so a form can name a bad address before the
 * server answers with a 422.
 */
export function looksLikeAddress(address: string): boolean {
  // `=?` starts an encoded word.
  if (NOT_IN_A_PLAIN_ADDRESS.test(address) || address.includes("=?")) {
    return false
  }
  const [local, domain, ...rest] = address.split("@")
  if (!local || domain === undefined || rest.length > 0) return false
  // The mail transport does not request SMTPUTF8, so the server refuses a
  // non-ASCII local part.
  if (/[^ -~]/.test(local)) return false
  const labels = domain.split(".")
  return labels.length > 1 && labels.every((label) => label !== "")
}
