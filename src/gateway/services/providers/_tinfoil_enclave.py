"""Check that the Tinfoil enclave on the other end of a connection is one Tinfoil attested.

The client verifies the enclave it encrypts to, and that is what keeps a prompt
private; nothing here changes it. This check is Otari's own, made before it sends
the deployment's Tinfoil key down a connection: the TLS key the server presented
must be the key a verified attestation names for that host. That keeps the key
from a server that only holds a certificate for the name, and gives every relayed
request a record of which attested code served it.

Verification is Tinfoil's SDK's, from the attestation bundle Tinfoil publishes for
the host: the code measurement signed in Sigstore by the router's repository, the
hardware report signed by AMD or Intel, the two compared, and the enclave's TLS
certificate bound to the report.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from cryptography import x509
from cryptography.hazmat.primitives import serialization

BUNDLE_URL = "https://atc.tinfoil.sh"
CONFIG_REPO = "tinfoilsh/confidential-model-router"


class EnclaveVerificationError(Exception):
    """The enclave could not be verified, or the server was not the enclave its attestation names."""


@dataclass(frozen=True)
class EnclaveEvidence:
    """What a verified attestation says about the enclave behind one host."""

    host: str
    tls_public_key: str
    """SHA-256 of the DER public key the enclave's TLS certificate carries, as hex."""
    hpke_public_key: str
    """The key clients encrypt requests to."""
    measurement_type: str
    """Tinfoil's predicate type for the hardware report, naming the platform (AMD SEV-SNP or Intel TDX)."""
    measurement: str
    """The enclave's measurement fingerprint, which matched the code's."""
    release_digest: str
    """The digest of the release Sigstore attests the router's repository built."""
    release_tag: str | None
    config_repo: str
    verified_at: str
    verifier: str

    def record(self) -> dict[str, str | None]:
        """The evidence as a usage row stores it."""
        return asdict(self)


def tls_public_key_fingerprint(certificate_der: bytes) -> str:
    """The fingerprint Tinfoil's attestation names a TLS key by: SHA-256 of its DER SubjectPublicKeyInfo."""
    public_key = x509.load_der_x509_certificate(certificate_der).public_key()
    spki = public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(spki).hexdigest()


def attest_with_tinfoil_sdk(host: str) -> EnclaveEvidence:
    """Verify ``host``'s attestation bundle with Tinfoil's SDK. Blocking, and it reaches the network."""
    # Imported here: the SDK pulls in Sigstore, which a process that never relays should not load.
    from tinfoil.client import SecureClient

    client = SecureClient(enclave=host, repo=CONFIG_REPO, attestation_bundle_url=BUNDLE_URL)
    client.verify()
    document = client.get_verification_document()
    if document is None or not document.security_verified or document.enclave_measurement is None:
        msg = f"Tinfoil's SDK did not verify {host}"
        raise EnclaveVerificationError(msg)
    if document.enclave_host.lower() != host:
        msg = f"the attestation bundle for {host} names {document.enclave_host}"
        raise EnclaveVerificationError(msg)
    return EnclaveEvidence(
        host=host,
        tls_public_key=document.tls_public_key,
        hpke_public_key=document.hpke_public_key,
        measurement_type=str(document.enclave_measurement.measurement.type.value),
        measurement=document.enclave_fingerprint,
        release_digest=document.release_digest,
        release_tag=document.release_tag,
        config_repo=document.config_repo,
        verified_at=document.verified_at or "",
        verifier=f"{document.verifier.name} {document.verifier.version}",
    )


class TinfoilEnclaveVerifier:
    """Answers whether a TLS key belongs to the attested enclave behind a host, verifying as needed.

    A verification is kept for ``VERIFIED_SECONDS`` and made again when it
    expires or a host presents another key, as it does after Tinfoil redeploys
    it. One runs at a time per host. A failure, a host presenting a key its
    attestation does not name included, is kept for ``FAILED_SECONDS``, doubled
    for each failure in a row up to ``MAX_FAILED_SECONDS``, so a broken host is
    not verified again on every request. At most ``VERIFICATIONS_PER_HOST`` start
    per host in a window, so a broken host cannot spend what the others need, and
    ``VERIFICATIONS_PER_WINDOW`` across hosts.

    The SDK blocks, so verifications run on a pool of their own of
    ``WORKERS`` threads rather than the event loop's shared one. A caller
    stops waiting after ``TIMEOUT_SECONDS``, but a thread cannot be stopped,
    so the verification stays the host's running one until its thread ends,
    and a later caller waits on it rather than starting another.
    """

    VERIFIED_SECONDS = 3600.0
    FAILED_SECONDS = 5.0
    MAX_FAILED_SECONDS = 300.0
    TIMEOUT_SECONDS = 30.0
    VERIFICATIONS_PER_HOST = 3
    VERIFICATIONS_PER_WINDOW = 30
    WINDOW_SECONDS = 60.0
    WORKERS = 2

    def __init__(self, attest: Callable[[str], EnclaveEvidence] = attest_with_tinfoil_sdk) -> None:
        self._attest = attest
        self._verified: dict[str, tuple[float, EnclaveEvidence]] = {}
        self._failed: dict[str, tuple[float, str]] = {}
        self._failures: dict[str, int] = {}
        self._running: dict[str, asyncio.Task[EnclaveEvidence]] = {}
        self._started: list[float] = []
        self._started_per_host: dict[str, list[float]] = {}
        self._threads = ThreadPoolExecutor(max_workers=self.WORKERS, thread_name_prefix="tinfoil-attest")

    async def evidence(self, host: str, tls_public_key: str | None) -> EnclaveEvidence:
        """The verified evidence for ``host``, when ``tls_public_key`` is the key it names.

        Raises:
            EnclaveVerificationError: the host could not be verified, or it presented another key.
        """
        if tls_public_key is None:
            msg = f"{host} presented no TLS certificate"
            raise EnclaveVerificationError(msg)
        now = time.monotonic()
        held = self._verified.get(host)
        if held is not None and held[0] > now and held[1].tls_public_key == tls_public_key:
            return held[1]
        failed = self._failed.get(host)
        if failed is not None and failed[0] > now:
            raise EnclaveVerificationError(failed[1])
        evidence = await self._verify(host)
        if evidence.tls_public_key != tls_public_key:
            msg = f"{host} presented a TLS key its attestation does not name"
            self._fail(host, msg)
            raise EnclaveVerificationError(msg)
        self._failures.pop(host, None)
        return evidence

    def _fail(self, host: str, reason: str) -> None:
        """Keep ``reason`` as ``host``'s answer for a while, longer for each failure in a row."""
        failures = self._failures.get(host, 0) + 1
        self._failures[host] = failures
        lasts = min(self.FAILED_SECONDS * 2 ** (failures - 1), self.MAX_FAILED_SECONDS)
        self._failed[host] = (time.monotonic() + lasts, reason)

    async def _verify(self, host: str) -> EnclaveEvidence:
        task = self._running.get(host)
        if task is None or task.get_loop() is not asyncio.get_running_loop():
            now = time.monotonic()
            since = now - self.WINDOW_SECONDS
            self._started = [at for at in self._started if at > since]
            for known in list(self._started_per_host):
                self._started_per_host[known] = [at for at in self._started_per_host[known] if at > since]
                if not self._started_per_host[known]:
                    del self._started_per_host[known]
            mine = self._started_per_host.setdefault(host, [])
            if len(mine) >= self.VERIFICATIONS_PER_HOST or len(self._started) >= self.VERIFICATIONS_PER_WINDOW:
                msg = "too many enclave verifications; try again shortly"
                raise EnclaveVerificationError(msg)
            self._started.append(now)
            mine.append(now)
            task = asyncio.create_task(self._run(host))
            # Retrieved here, as every caller may have stopped waiting before it fails.
            task.add_done_callback(lambda done: done.cancelled() or done.exception())
            self._running[host] = task
        # Shielded, so a caller that gives up does not cancel what the others wait on.
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=self.TIMEOUT_SECONDS)
        except TimeoutError as exc:
            msg = f"could not verify {host}: TimeoutError"
            raise EnclaveVerificationError(msg) from exc

    async def _run(self, host: str) -> EnclaveEvidence:
        try:
            evidence = await asyncio.get_running_loop().run_in_executor(self._threads, self._attest, host)
        except Exception as exc:
            reason = (
                str(exc)
                if isinstance(exc, EnclaveVerificationError)
                else f"could not verify {host}: {type(exc).__name__}"
            )
            self._fail(host, reason)
            raise EnclaveVerificationError(reason) from exc
        finally:
            if self._running.get(host) is asyncio.current_task():
                del self._running[host]
        self._failed.pop(host, None)
        self._verified[host] = (time.monotonic() + self.VERIFIED_SECONDS, evidence)
        return evidence
