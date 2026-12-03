import { useId } from "react"
import { FiExternalLink, FiLock } from "react-icons/fi"

import type { UsageEntry } from "@/client"
import { formatDateTime } from "@/shared/helpers/format"
import { DetailField } from "./DetailField"

type Attestation = NonNullable<UsageEntry["enclave_attestation"]>

const LINK =
  "inline-flex min-h-11 items-center gap-1 text-sm text-link hover:text-link-hover md:min-h-0"

// Tinfoil names the platform by the predicate type of its hardware report.
export function enclavePlatform(measurementType: string): string {
  if (measurementType.includes("/sev-snp-")) return "AMD SEV-SNP"
  if (measurementType.includes("/tdx-")) return "Intel TDX"
  return measurementType
}

// A request relayed to a Tinfoil enclave: the attestation Otari checked the
// enclave's TLS key against before sending it. The links go where anyone can
// check the same facts without trusting Otari: the release's signature on
// Sigstore and the source it was built from.
export function EnclaveAttestation({
  attestation,
}: {
  attestation: Attestation
}) {
  const headingId = useId()
  const links = [
    {
      href: `https://search.sigstore.dev/?hash=${encodeURIComponent(attestation.release_digest)}`,
      label: "Release on Sigstore",
    },
    {
      href: `https://github.com/${attestation.config_repo}`,
      label: "Source on GitHub",
    },
  ]
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        <span
          id={headingId}
          className="flex items-center gap-1.5 text-overline"
        >
          <FiLock aria-hidden className="size-3 shrink-0 text-success" />
          TEE · attested enclave
        </span>
        <span className="text-sm text-foreground">
          This request ran in a trusted execution environment (TEE), a hardware
          enclave, and was encrypted for it, so Otari could not read its
          content. Before relaying it, Otari verified the enclave's attestation
          and checked that the TLS key it presented is the one the attestation
          names.
        </span>
      </div>
      <div className="grid gap-x-6 gap-y-3 @xs:grid-cols-2 @3xl:grid-cols-4">
        <DetailField label="Enclave">{attestation.host}</DetailField>
        <DetailField label="Platform">
          {enclavePlatform(attestation.measurement_type)}
        </DetailField>
        <DetailField label="Code">
          {attestation.config_repo}
          {attestation.release_tag ? ` ${attestation.release_tag}` : ""}
        </DetailField>
        <DetailField label="Verified">
          {formatDateTime(attestation.verified_at)}
        </DetailField>
        <DetailField
          label="Release digest"
          copyValue={attestation.release_digest}
          isId
        >
          {attestation.release_digest}
        </DetailField>
        <DetailField
          label="Measurement"
          copyValue={attestation.measurement}
          isId
        >
          {attestation.measurement}
        </DetailField>
        <DetailField
          label="TLS key"
          copyValue={attestation.tls_public_key}
          copyLabel="TLS key fingerprint"
          isId
        >
          {attestation.tls_public_key}
        </DetailField>
        <DetailField label="Verifier">{attestation.verifier}</DetailField>
      </div>
      <span className="flex flex-wrap items-center gap-x-4 gap-y-1">
        {links.map((link) => (
          <a
            key={link.label}
            href={link.href}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={`${link.label} (opens in a new tab)`}
            className={LINK}
          >
            {link.label}
            <FiExternalLink aria-hidden className="size-3.5 shrink-0" />
          </a>
        ))}
      </span>
    </section>
  )
}
