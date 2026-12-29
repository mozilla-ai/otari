"""Otari's own check that a Tinfoil enclave is attested: when it verifies, what it accepts, and what it remembers."""

from __future__ import annotations

import asyncio
import datetime
import threading
import time
from dataclasses import replace
from typing import Any

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from gateway.services.providers import EnclaveEvidence, TinfoilEnclaveVerifier
from gateway.services.providers._tinfoil_enclave import (
    EnclaveVerificationError,
    attest_with_tinfoil_sdk,
    tls_public_key_fingerprint,
)

HOST = "router-0.tinfoil.sh"
KEY = "b7" * 32
EVIDENCE = EnclaveEvidence(
    host=HOST,
    tls_public_key=KEY,
    hpke_public_key="3d" * 32,
    measurement_type="https://tinfoil.sh/predicate/sev-snp-guest/v2",
    measurement="2a" * 48,
    release_digest="65" * 32,
    release_tag=None,
    config_repo="tinfoilsh/confidential-model-router",
    verified_at="2026-12-01T09:00:00Z",
    verifier="tinfoil 0.15.0",
)


class Attest:
    """Stands in for Tinfoil's SDK: answers with the evidence it holds, and counts the verifications."""

    def __init__(self, evidence: EnclaveEvidence = EVIDENCE) -> None:
        self.evidence = evidence
        self.calls: list[str] = []
        self.failure: Exception | None = None
        self.gate: threading.Event | None = None

    def __call__(self, host: str) -> EnclaveEvidence:
        self.calls.append(host)
        if self.gate is not None:
            self.gate.wait(5)
        if self.failure is not None:
            raise self.failure
        return replace(self.evidence, host=host)


@pytest.mark.asyncio
async def test_the_attested_key_is_vouched_for_and_the_verification_is_kept() -> None:
    attest = Attest()
    verifier = TinfoilEnclaveVerifier(attest=attest)

    assert await verifier.evidence(HOST, KEY) == EVIDENCE
    assert await verifier.evidence(HOST, KEY) == EVIDENCE

    assert attest.calls == [HOST]


@pytest.mark.asyncio
async def test_a_key_the_attestation_does_not_name_is_refused() -> None:
    verifier = TinfoilEnclaveVerifier(attest=Attest())

    with pytest.raises(EnclaveVerificationError, match="does not name"):
        await verifier.evidence(HOST, "00" * 32)


@pytest.mark.asyncio
async def test_a_server_with_no_certificate_is_refused_without_verifying() -> None:
    attest = Attest()

    with pytest.raises(EnclaveVerificationError, match="no TLS certificate"):
        await TinfoilEnclaveVerifier(attest=attest).evidence(HOST, None)

    assert attest.calls == []


@pytest.mark.asyncio
async def test_a_host_presenting_a_new_key_is_verified_again() -> None:
    attest = Attest()
    verifier = TinfoilEnclaveVerifier(attest=attest)
    await verifier.evidence(HOST, KEY)

    # Tinfoil redeployed the enclave, which made it a new key.
    attest.evidence = replace(EVIDENCE, tls_public_key="c4" * 32)
    evidence = await verifier.evidence(HOST, "c4" * 32)

    assert evidence.tls_public_key == "c4" * 32
    assert attest.calls == [HOST, HOST]


@pytest.mark.asyncio
async def test_an_expired_verification_is_made_again(monkeypatch: pytest.MonkeyPatch) -> None:
    attest = Attest()
    verifier = TinfoilEnclaveVerifier(attest=attest)
    monkeypatch.setattr(TinfoilEnclaveVerifier, "VERIFIED_SECONDS", 0.0)

    await verifier.evidence(HOST, KEY)
    await verifier.evidence(HOST, KEY)

    assert attest.calls == [HOST, HOST]


@pytest.mark.asyncio
async def test_a_failed_verification_is_remembered_briefly() -> None:
    attest = Attest()
    attest.failure = ConnectionError("atc.tinfoil.sh unreachable")
    verifier = TinfoilEnclaveVerifier(attest=attest)

    with pytest.raises(EnclaveVerificationError, match="could not verify"):
        await verifier.evidence(HOST, KEY)
    attest.failure = None
    with pytest.raises(EnclaveVerificationError, match="could not verify"):
        await verifier.evidence(HOST, KEY)

    assert attest.calls == [HOST]


@pytest.mark.asyncio
async def test_concurrent_requests_share_one_verification() -> None:
    attest = Attest()
    attest.gate = threading.Event()
    verifier = TinfoilEnclaveVerifier(attest=attest)

    waiting = [asyncio.create_task(verifier.evidence(HOST, KEY)) for _ in range(5)]
    await asyncio.sleep(0.1)
    attest.gate.set()
    answers = await asyncio.gather(*waiting)

    assert answers == [EVIDENCE] * 5
    assert attest.calls == [HOST]


@pytest.mark.asyncio
async def test_a_caller_that_gives_up_leaves_the_verification_to_the_others() -> None:
    attest = Attest()
    attest.gate = threading.Event()
    verifier = TinfoilEnclaveVerifier(attest=attest)

    impatient = asyncio.create_task(verifier.evidence(HOST, KEY))
    patient = asyncio.create_task(verifier.evidence(HOST, KEY))
    await asyncio.sleep(0.1)
    impatient.cancel()
    attest.gate.set()

    assert await patient == EVIDENCE
    assert attest.calls == [HOST]


@pytest.mark.asyncio
async def test_verifications_are_capped_across_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TinfoilEnclaveVerifier, "VERIFICATIONS_PER_WINDOW", 2)
    verifier = TinfoilEnclaveVerifier(attest=Attest())

    await verifier.evidence("router-0.tinfoil.sh", KEY)
    await verifier.evidence("router-1.tinfoil.sh", KEY)
    with pytest.raises(EnclaveVerificationError, match="too many"):
        await verifier.evidence("router-2.tinfoil.sh", KEY)
    # One already verified is still answered.
    assert (await verifier.evidence("router-0.tinfoil.sh", KEY)).host == "router-0.tinfoil.sh"


@pytest.mark.asyncio
async def test_a_verification_that_hangs_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TinfoilEnclaveVerifier, "TIMEOUT_SECONDS", 0.1)
    attest = Attest()
    attest.gate = threading.Event()
    verifier = TinfoilEnclaveVerifier(attest=attest)

    with pytest.raises(EnclaveVerificationError, match="TimeoutError"):
        await verifier.evidence(HOST, KEY)
    attest.gate.set()


class _Measurement:
    type = type("PredicateType", (), {"value": "https://tinfoil.sh/predicate/sev-snp-guest/v2"})()


class _Document:
    def __init__(self, **overrides: Any) -> None:
        self.security_verified = True
        self.enclave_measurement = type("Verification", (), {"measurement": _Measurement()})()
        self.enclave_host = HOST
        self.tls_public_key = KEY
        self.hpke_public_key = "3d" * 32
        self.enclave_fingerprint = "2a" * 48
        self.release_digest = "65" * 32
        self.release_tag = None
        self.config_repo = "tinfoilsh/confidential-model-router"
        self.verified_at = "2026-12-01T09:00:00Z"
        self.verifier = type("SoftwareIdentity", (), {"name": "tinfoil", "version": "0.15.0"})()
        self.__dict__.update(overrides)


def _sdk_answering(monkeypatch: pytest.MonkeyPatch, document: _Document) -> list[dict[str, Any]]:
    made: list[dict[str, Any]] = []

    class SecureClient:
        def __init__(self, **options: Any) -> None:
            made.append(options)

        def verify(self) -> None:
            return None

        def get_verification_document(self) -> _Document:
            return document

    import tinfoil.client

    monkeypatch.setattr(tinfoil.client, "SecureClient", SecureClient)
    return made


def test_the_sdk_is_asked_about_the_host_against_the_routers_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _sdk_answering(monkeypatch, _Document())

    assert attest_with_tinfoil_sdk(HOST) == EVIDENCE
    assert made == [
        {
            "enclave": HOST,
            "repo": "tinfoilsh/confidential-model-router",
            "attestation_bundle_url": "https://atc.tinfoil.sh",
        }
    ]


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"enclave_host": "router-9.tinfoil.sh"}, "names router-9"),
        ({"security_verified": False}, "did not verify"),
        ({"enclave_measurement": None}, "did not verify"),
    ],
)
def test_a_bundle_for_another_enclave_or_unverified_is_refused(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], reason: str
) -> None:
    _sdk_answering(monkeypatch, _Document(**overrides))

    with pytest.raises(EnclaveVerificationError, match=reason):
        attest_with_tinfoil_sdk(HOST)


def test_the_fingerprint_is_the_one_tinfoil_names_keys_by() -> None:
    from tinfoil.attestation.attestation import cert_pubkey_fp

    key = ec.generate_private_key(ec.SECP384R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, HOST)])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )

    assert tls_public_key_fingerprint(certificate.public_bytes(serialization.Encoding.DER)) == cert_pubkey_fp(
        certificate
    )


@pytest.mark.asyncio
async def test_a_verification_past_its_timeout_stays_the_only_one_until_it_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(TinfoilEnclaveVerifier, "TIMEOUT_SECONDS", 0.1)
    attest = Attest()
    attest.gate = threading.Event()
    verifier = TinfoilEnclaveVerifier(attest=attest)

    with pytest.raises(EnclaveVerificationError, match="TimeoutError"):
        await verifier.evidence(HOST, KEY)
    with pytest.raises(EnclaveVerificationError, match="TimeoutError"):
        await verifier.evidence(HOST, KEY)
    attest.gate.set()
    while verifier._running:
        await asyncio.sleep(0.01)

    assert await verifier.evidence(HOST, KEY) == EVIDENCE
    assert attest.calls == [HOST]


@pytest.mark.asyncio
async def test_a_host_presenting_an_unattested_key_is_not_verified_again_at_once() -> None:
    attest = Attest()
    verifier = TinfoilEnclaveVerifier(attest=attest)

    for _ in range(5):
        with pytest.raises(EnclaveVerificationError, match="does not name"):
            await verifier.evidence(HOST, "00" * 32)

    assert attest.calls == [HOST]


@pytest.mark.asyncio
async def test_a_broken_host_cannot_spend_what_the_others_need(monkeypatch: pytest.MonkeyPatch) -> None:
    attest = Attest()
    verifier = TinfoilEnclaveVerifier(attest=attest)
    monkeypatch.setattr(TinfoilEnclaveVerifier, "FAILED_SECONDS", 0.0)

    for _ in range(10):
        with pytest.raises(EnclaveVerificationError):
            await verifier.evidence("router-7.tinfoil.sh", "00" * 32)

    assert attest.calls.count("router-7.tinfoil.sh") == TinfoilEnclaveVerifier.VERIFICATIONS_PER_HOST
    assert (await verifier.evidence(HOST, KEY)).host == HOST


@pytest.mark.asyncio
async def test_failures_in_a_row_are_kept_longer_each_time() -> None:
    attest = Attest()
    attest.failure = ConnectionError("down")
    verifier = TinfoilEnclaveVerifier(attest=attest)

    lasts = []
    for _ in range(3):
        verifier._failed.pop(HOST, None)
        with pytest.raises(EnclaveVerificationError):
            await verifier.evidence(HOST, KEY)
        lasts.append(verifier._failed[HOST][0] - time.monotonic())

    assert lasts[0] < lasts[1] < lasts[2]


@pytest.mark.asyncio
async def test_a_success_starts_the_failures_over() -> None:
    attest = Attest()
    attest.failure = ConnectionError("down")
    verifier = TinfoilEnclaveVerifier(attest=attest)
    with pytest.raises(EnclaveVerificationError):
        await verifier.evidence(HOST, KEY)
    verifier._failed.pop(HOST)
    attest.failure = None
    await verifier.evidence(HOST, KEY)

    verifier._verified.pop(HOST)
    with pytest.raises(EnclaveVerificationError, match="does not name"):
        await verifier.evidence(HOST, "00" * 32)

    assert verifier._failed[HOST][0] - time.monotonic() <= TinfoilEnclaveVerifier.FAILED_SECONDS


@pytest.mark.asyncio
async def test_a_verification_is_kept_for_its_lifetime_and_no_longer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TinfoilEnclaveVerifier, "VERIFIED_SECONDS", 0.3)
    attest = Attest()
    verifier = TinfoilEnclaveVerifier(attest=attest)
    await verifier.evidence(HOST, KEY)

    await verifier.evidence(HOST, KEY)
    await asyncio.sleep(0.4)
    await verifier.evidence(HOST, KEY)

    assert attest.calls == [HOST, HOST]
