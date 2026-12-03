import { FiLock } from "react-icons/fi"

// Shown on hover; a request's detail panel says the rest (the enclave, when
// it was verified, and where to check it).
export const TEE_MARKER_LABEL =
  "Ran in a trusted execution environment (TEE): encrypted for a hardware enclave Otari verified, so Otari could not read its content"

/** Marks a request served inside an attested enclave, on Activity and in a session's tree. */
export function TeeMarker() {
  return (
    <span
      role="img"
      className="inline-flex shrink-0 items-center gap-1.5 text-mono-overline text-muted"
      title={TEE_MARKER_LABEL}
      aria-label="TEE: attested enclave"
    >
      <FiLock aria-hidden className="size-3 shrink-0 text-success" />
      <span>TEE</span>
    </span>
  )
}
