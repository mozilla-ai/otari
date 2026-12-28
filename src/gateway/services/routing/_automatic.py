from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from statistics import median
from typing import TYPE_CHECKING

from google.oauth2.service_account import Credentials
from starlette.exceptions import HTTPException

from gateway.core.settings.routing import AutomaticOffering, AutomaticRouting, Region
from gateway.services.inference import (
    is_provider_credential_rejection,
    upstream_error_message,
    upstream_exception_shape,
)

if TYPE_CHECKING:
    from gateway.services.routing.compiler import CompiledPlan
    from gateway.types.attempt import Attempt

# EU member countries, not a guess from language, time zone or an IP address.
_EU = frozenset("AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split())
_TTL = 300.0
_LIMIT = 10000
_COOLDOWN = 15.0
_MAX_COOLDOWN = 600.0
_REFUSAL_TTL = 300.0
# A stream whose first output took longer than this served its caller, but cools its offering like a failure.
_SLOW_FIRST_OUTPUT = 15.0
# A model still missing once its refusal lapses is refused for longer, up to the last step.
_MISSING_MODEL_STEPS = (3600.0, 3 * 3600.0, 12 * 3600.0)
# Echoed request text could match too; the cost is one offering ranked last for a while, never one
# switched off.
_MISSING_MODEL = re.compile(
    r"model\b.{0,120}\b(does not exist|not found|not accessible)"
    r"|(do not|don't) have access to (the )?model|model not found",
    re.IGNORECASE | re.DOTALL,
)
# A 404 naming something the request referenced, such as a previous response or an uploaded file, is not the model's.
_REQUEST_RESOURCE = re.compile(
    r"\b(file|batch|response|conversation|thread|vector[ _]store|container)s?\b", re.IGNORECASE
)
# Session bindings one organization may hold, so it cannot evict another's.
_TENANT_AFFINITY_LIMIT = 1000
_CREDENTIAL_FIELD = re.compile(r"key|token|secret|credential|password|auth", re.IGNORECASE)
_ACCOUNT_FIELDS = frozenset(
    {
        "api_base",
        "base_url",
        "endpoint_url",
        "project",
        "location",
        "region_name",
        "organization",
        "account_id",
        "default_headers",
    }
)


def _credential_value(value: object) -> object:
    if isinstance(value, Credentials):
        return (
            value.service_account_email,
            value.signer.key_id or secrets.token_hex(16),
            value.quota_project_id,
            value.universe_domain,
            value.scopes,
        )
    if isinstance(value, Mapping):
        return {str(key): _credential_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_credential_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # Unknown credential implementations cannot safely inherit a binding.
    return secrets.token_hex(16)


def _credential_fields(kwargs: Mapping[str, object]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for name, value in kwargs.items():
        if name == "client_args" and isinstance(value, Mapping):
            fields[name] = _credential_fields(value)
        elif name in _ACCOUNT_FIELDS or _CREDENTIAL_FIELD.search(name):
            fields[name] = _credential_value(value)
    return fields


def preferred_region(settings: AutomaticRouting, headers: Mapping[str, str]) -> Region | None:
    explicit = headers.get("otari-region", "").lower()
    if explicit in ("us", "eu"):
        return "us" if explicit == "us" else "eu"
    country = headers.get(settings.country_header, "").upper() if settings.country_header else ""
    if country == "US":
        return "us"
    if country in _EU:
        return "eu"
    return settings.default_region


@dataclass
class _Health:
    active: int = 0
    latency: dict[str, tuple[float, float]] = field(default_factory=dict)
    cooldown: float = 0
    # Until when a slow start ranks the offering behind others for new sessions; a bound session stays.
    slowed: float = 0
    failures: int = 0


def _backoff(failures: int) -> float:
    # Capped before exponentiation, so a long outage's count cannot overflow the float.
    return min(_COOLDOWN * 2.0 ** min(failures - 1, 6), _MAX_COOLDOWN)


def _consecutive(failures: int, cooled_until: float, now: float) -> int:
    return 1 if now - cooled_until > _MAX_COOLDOWN else failures + 1


@dataclass
class AutomaticSelection:
    router: AutomaticRouter
    affinity: str | None
    mode: str
    scope: str = ""
    tenant: str = ""
    organization: str = ""
    ttl: float = _TTL
    observations: list[AutomaticObservation] = field(default_factory=list)
    origins: dict[str, Attempt] = field(default_factory=dict)

    def dispatched_as(self, planned: Attempt, dispatched: Attempt) -> None:
        """Ranking only sees the offering as planned, so health, cooldowns and session binding must
        be kept under that identity.
        """
        self.origins[self.router.candidate_key(dispatched)] = planned

    def _ranked(self, attempt: Attempt) -> Attempt:
        return self.origins.get(self.router.candidate_key(attempt), attempt)

    def forget(self, attempt: Attempt) -> None:
        self.forget_key(self.router.candidate_key(self._ranked(attempt)))

    def refuse(self, attempt: Attempt) -> None:
        self.forget(attempt)
        self.router.remember_refusal(self.scope, f"{attempt.instance}:{attempt.model}")

    def forget_key(self, key: str) -> None:
        previous = self.router.affinities.get(self.affinity) if self.affinity else None
        if self.affinity and previous and previous[0] == key:
            self.router.unbind(self.affinity)

    def close(self) -> None:
        for observation in self.observations:
            observation.finish()

    def start(self, attempt: Attempt) -> AutomaticObservation:
        attempt = self._ranked(attempt)
        selector = f"{attempt.instance}:{attempt.model}"
        key = self.router.candidate_key(attempt)
        health = self.router._health(key)
        if health is not None:
            health.active += 1
        account = self.router.account_key(attempt, self.tenant)
        observation = AutomaticObservation(self, key, account, selector, health, self.router.clock())
        self.observations.append(observation)
        return observation


@dataclass
class AutomaticObservation:
    selection: AutomaticSelection
    key: str
    account: str
    selector: str
    health: _Health | None
    started: float
    first_at: float | None = None
    first_waited_on_gateway: bool = False
    finished: bool = False

    def first_response(self, *, waited_on_gateway: bool = False) -> None:
        """``waited_on_gateway`` marks a first output that waited on the gateway's own work, which a
        slow start must not blame on the provider.
        """
        if self.first_at is None:
            self.first_at = self.selection.router.clock()
            self.first_waited_on_gateway = waited_on_gateway

    def finish(
        self, *, success: bool = False, unhealthy: bool = False, account: bool = False, missing: bool = False
    ) -> None:
        """``account`` applies only with ``unhealthy``, so a gateway-side refusal carrying the same
        status never cools a shared credential.
        """
        if self.finished:
            return
        self.finished = True
        router = self.selection.router
        now = router.clock()
        if missing:
            unhealthy = account = False
            router.remember_missing(self.selection.tenant, self.selection.mode, self.key)
            self.selection.forget_key(self.key)
        slow = (
            success
            and self.first_at is not None
            and not self.first_waited_on_gateway
            and self.first_at - self.started > _SLOW_FIRST_OUTPUT
        )
        # A failed credential is the account's, not the offering's: it cools the account alone.
        credential = account and unhealthy
        if self.health is not None:
            self.health.active = max(0, self.health.active - 1)
            if (unhealthy and not credential) or slow:
                last = max(self.health.cooldown, self.health.slowed)
                self.health.failures = _consecutive(self.health.failures, last, now)
                if unhealthy:
                    self.health.cooldown = now + _backoff(self.health.failures)
                else:
                    self.health.slowed = now + _backoff(self.health.failures)
            if success:
                elapsed = max(0.001, (self.first_at if self.first_at is not None else now) - self.started)
                old = self.health.latency.get(self.selection.mode)
                value = 0.8 * old[0] + 0.2 * elapsed if old and now - old[1] < _TTL else elapsed
                self.health.latency[self.selection.mode] = (value, now)
            if success:
                # A slow success still recovers from an earlier failure; only its slow start keeps counting.
                self.health.cooldown = 0
                if not slow:
                    self.health.slowed = 0
                    self.health.failures = 0
        if credential:
            router.cool_account(self.account, now)
        elif success:
            router.accounts.pop(self.account, None)
            router.missing.pop(router._digest(("missing", self.selection.tenant, self.selection.mode, self.key)), None)
        if unhealthy:
            self.selection.forget_key(self.key)
        if success and self.selection.affinity:
            router.bind(self.selection.affinity, self.selection.organization, self.key, now, self.selection.ttl)


class AutomaticRouter:
    """No prompts or credentials are retained; state is per gateway worker and observations expire."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self._salt = secrets.token_bytes(32)
        self.health: OrderedDict[str, _Health] = OrderedDict()
        self.affinities: OrderedDict[str, tuple[str, float, str]] = OrderedDict()
        self._tenant_affinities: dict[str, OrderedDict[str, None]] = {}
        self.accounts: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self.refusals: OrderedDict[str, float] = OrderedDict()
        self.missing: OrderedDict[str, tuple[float, int]] = OrderedDict()

    def _digest(self, value: object) -> str:
        payload = json.dumps(value, sort_keys=True).encode()
        # Keyed, process-local fingerprints are never persisted as password verifiers.
        # codeql[py/weak-sensitive-data-hashing]
        return hmac.new(self._salt, payload, hashlib.sha256).hexdigest()

    def bind(self, affinity: str, tenant: str, key: str, now: float, ttl: float) -> None:
        """A full table gives up an expired binding first, then the tenant's own oldest; with
        neither, the session goes unbound.
        """
        self.unbind(affinity)
        own = self._tenant_affinities.setdefault(tenant, OrderedDict())
        if len(own) >= _TENANT_AFFINITY_LIMIT:
            self.unbind(next(iter(own)))
        elif len(self.affinities) >= _LIMIT:
            oldest = next(iter(self.affinities))
            if now - self.affinities[oldest][1] >= ttl:
                self.unbind(oldest)
            elif own:
                self.unbind(next(iter(own)))
            else:
                del self._tenant_affinities[tenant]
                return
        self.affinities[affinity] = (key, now, tenant)
        self._tenant_affinities.setdefault(tenant, OrderedDict())[affinity] = None

    def unbind(self, affinity: str) -> None:
        previous = self.affinities.pop(affinity, None)
        if previous is None:
            return
        own = self._tenant_affinities.get(previous[2])
        if own is not None:
            own.pop(affinity, None)
            if not own:
                del self._tenant_affinities[previous[2]]

    def candidate_key(self, attempt: Attempt) -> str:
        return self._digest(
            (attempt.instance, attempt.provider.value, attempt.model, _credential_fields(attempt.kwargs))
        )

    @staticmethod
    def is_account_failure(exc: BaseException) -> bool:
        return upstream_exception_shape(exc)[1] == 402 or is_provider_credential_rejection(exc)

    @staticmethod
    def is_missing_model(exc: BaseException) -> bool:
        """A 404 counts unless it names something the request referenced; a status the gateway
        raised itself is never the provider's.
        """
        if isinstance(exc, HTTPException):
            return False
        status_code = upstream_exception_shape(exc)[1]
        if status_code not in (400, 403, 404):
            return False
        message = upstream_error_message(exc)
        if _MISSING_MODEL.search(message):
            return True
        if status_code != 404:
            return False
        return re.search(r"\bmodel", message, re.IGNORECASE) is not None or not _REQUEST_RESOURCE.search(message)

    def account_key(self, attempt: Attempt, tenant: str = "") -> str:
        """A credential's failure is kept to the tenant that saw it, since dispatch may resolve a
        different credential per organization.
        """
        return self._digest((attempt.instance, attempt.provider.value, _credential_fields(attempt.kwargs), tenant))

    def cool_account(self, key: str, now: float) -> None:
        previous = self.accounts.pop(key, None)
        failures = _consecutive(previous[1], previous[0], now) if previous else 1
        self.accounts[key] = (now + _backoff(failures), failures)
        while len(self.accounts) > _LIMIT:
            self.accounts.popitem(last=False)

    def remember_refusal(self, scope: str, selector: str) -> None:
        key = self._digest((scope, selector))
        self.refusals.pop(key, None)
        self.refusals[key] = self.clock() + _REFUSAL_TTL
        while len(self.refusals) > _LIMIT:
            self.refusals.popitem(last=False)

    def remember_missing(self, tenant: str, mode: str, candidate: str) -> None:
        """Refused for an hour, then three, then twelve while still missing each time a refusal
        lapses; a failure during one restarts it at the same length.
        """
        key = self._digest(("missing", tenant, mode, candidate))
        now = self.clock()
        previous = self.missing.pop(key, None)
        step = 0
        if previous is not None and now - previous[0] <= _MISSING_MODEL_STEPS[-1]:
            step = previous[1] if now < previous[0] else min(previous[1] + 1, len(_MISSING_MODEL_STEPS) - 1)
        self.missing[key] = (now + _MISSING_MODEL_STEPS[step], step)
        while len(self.missing) > _LIMIT:
            self.missing.popitem(last=False)

    def _health(self, key: str) -> _Health | None:
        if key in self.health:
            self.health.move_to_end(key)
            return self.health[key]
        if len(self.health) >= _LIMIT:
            idle = next((key for key, value in self.health.items() if not value.active), None)
            if idle is None:
                return None
            del self.health[idle]
        value = _Health()
        self.health[key] = value
        return value

    @staticmethod
    def accepts(plan: CompiledPlan, model: str, settings: AutomaticRouting) -> bool:
        return (
            plan.selection_reason == "catalog"
            and settings.enabled
            and not any(f"{attempt.instance}/{attempt.model}" == model for attempt in plan.attempts)
        )

    def rank(
        self,
        plan: CompiledPlan,
        *,
        settings: AutomaticRouting,
        costs: Mapping[str, Decimal | None],
        scope: str,
        organization: str = "",
        anchor: str,
        region: Region | None,
        mode: str,
        own: frozenset[str] = frozenset(),
        limit: int = 5,
        tenant: str = "",
    ) -> CompiledPlan:
        """A priced, healthy own key leads every other offering, so the organization's key is used
        before one the deployment pays for.
        """
        from gateway.services.routing.compiler import DroppedCandidate, PlanRanking

        now = self.clock()
        keys = {f"{a.instance}:{a.model}": self.candidate_key(a) for a in plan.attempts}
        cooling: set[str] = set()
        # Cooling after a failure, which a session leaves; one cooling only after a slow start keeps it.
        failing: set[str] = set()
        refused: set[str] = set()
        for attempt in plan.attempts:
            selector = f"{attempt.instance}:{attempt.model}"
            health = self.health.get(keys[selector])
            account = self.accounts.get(self.account_key(attempt, tenant))
            if (health and health.cooldown > now) or (account and account[0] > now):
                failing.add(selector)
            if selector in failing or (health and health.slowed > now):
                cooling.add(selector)
            missing = self.missing.get(self._digest(("missing", tenant, mode, keys[selector])))
            if self.refusals.get(self._digest((scope, selector)), 0) > now or (missing and missing[0] > now):
                refused.add(selector)
        affinity = self._digest((scope, plan.policy_name, anchor)) if anchor else None
        previous = self.affinities.get(affinity) if affinity else None
        sticky = previous[0] if previous and now - previous[1] < settings.session_ttl_seconds else None
        latencies: dict[str, float] = {}
        for selector, key in keys.items():
            health = self.health.get(key)
            value = health.latency.get(mode) if health else None
            if value and now - value[1] < _TTL:
                latencies[selector] = value[0]
        neutral = median(latencies.values()) if latencies else 1.0

        def group(attempt: Attempt) -> tuple[bool, bool, bool, bool, int]:
            """A refusal comes first: an unpriced offering may still serve, one that refused this
            caller will not.
            """
            selector = f"{attempt.instance}:{attempt.model}"
            hint = settings.offerings.get(selector, settings.offerings.get(attempt.instance, AutomaticOffering()))
            locality = 0 if region is None or hint.region == region else 1
            return selector in refused, costs.get(selector) is None, selector in cooling, selector not in own, locality

        floors: dict[tuple[bool, bool, bool, bool, int], Decimal] = {}
        for attempt in plan.attempts:
            cost = costs.get(f"{attempt.instance}:{attempt.model}")
            if cost is not None:
                bucket = group(attempt)
                floors[bucket] = min(floors.get(bucket, cost), cost)

        def score(attempt: Attempt) -> tuple[bool, bool, bool, bool, int, float, int]:
            selector = f"{attempt.instance}:{attempt.model}"
            hint = settings.offerings.get(selector, settings.offerings.get(attempt.instance, AutomaticOffering()))
            health = self.health.get(keys[selector])
            cost = costs.get(selector)
            load = health.active / hint.capacity if health else 0.0
            latency = min(3.0, latencies.get(selector, neutral) / max(neutral, 0.001))
            bucket = group(attempt)
            floor = max(floors.get(bucket, Decimal(0)), Decimal("0.000001"))
            value = float(cost / floor) if cost is not None else 1.0
            return (
                *bucket,
                value + 0.5 * load + 0.25 * latency,
                attempt.position,
            )

        ranked = sorted(plan.attempts, key=score)
        bound = next((a for a in ranked if keys[f"{a.instance}:{a.model}"] == sticky), None)
        if bound is not None:
            refusing, unpriced, _, foreign, locality = group(bound)
            if (
                not refusing
                and f"{bound.instance}:{bound.model}" not in failing
                and locality == 0
                and (not unpriced or all(group(a)[1] for a in ranked))
                and (not foreign or group(ranked[0])[3] or f"{ranked[0].instance}:{ranked[0].model}" in failing)
            ):
                ranked.remove(bound)
                ranked.insert(0, bound)
            else:
                bound = None
        if affinity and previous and bound is None:
            self.unbind(affinity)
        ordered = ranked[:limit]

        def left_out(attempt: Attempt) -> DroppedCandidate:
            selector = f"{attempt.instance}:{attempt.model}"
            if selector in cooling:
                return DroppedCandidate(selector, "cooling", "cooling down after a slow or failed response")
            return DroppedCandidate(selector, "over_cap", f"below the best {limit} offerings")

        attempts = [
            replace(a, position=i, selection_reason="catalog" if i == 1 else "on_failure")
            for i, a in enumerate(ordered, 1)
        ]
        first_choice = plan.ranking.first_choice if plan.ranking is not None else plan.attempts[0].selector
        pinned = bound is not None and bound.selector != first_choice

        def first_choice_reason(attempt: Attempt) -> str:
            _, _, _, foreign, locality = group(attempt)
            _, _, _, head_foreign, head_locality = group(ordered[0])
            if foreign and not head_foreign:
                return "behind_own_key"
            return "region" if locality > head_locality else "first_choice"

        def reason(attempt: Attempt) -> str:
            selector = attempt.selector
            refusing, unpriced, _, foreign, locality = group(attempt)
            if pinned and attempt is bound:
                return "pinned"
            for applies, word in (
                (refusing, "refused"),
                (selector in cooling, "cooling"),
                (unpriced, "unpriced"),
                (selector == first_choice, "behind_pin" if pinned else first_choice_reason(attempt)),
                (not foreign, "own_key"),
                (locality, "region"),
            ):
                if applies:
                    return word
            return "ranked"

        ranking = PlanRanking(
            first_choice=first_choice,
            same_model=plan.ranking.same_model if plan.ranking is not None else True,
            pinned=pinned,
            passed_over=next((a for a in ranked[limit:] if a.selector == first_choice), None),
            reasons={a.selector: reason(a) for a in ordered},
        )
        return replace(
            plan,
            attempts=attempts,
            ranking=ranking,
            automatic=AutomaticSelection(
                self, affinity, mode, scope, tenant, self._digest(organization), settings.session_ttl_seconds
            ),
            dropped=[*plan.dropped, *(left_out(a) for a in ranked[limit:])],
        )
