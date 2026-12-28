"""Over-grouping would put two prices under one header, under-grouping only costs a singleton, so
dated builds, sizes and tiers stay separate.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

# Bedrock's cross-region inference profiles: where AWS may run the request, not what the model is.
_ROUTING_PREFIX = re.compile(r"^(?:us-gov|us|eu|apac|au|ca|global|in|jp)\.")

# models.dev names a routing profile after its region (``Kimi K3 (US)``), which describes the offering.
_ROUTING_QUALIFIER = re.compile(r"\s*\((?:APAC|AU|CA|EU|Global|GovCloud|India|JP|US)\)$", re.IGNORECASE)

_PATH_PREFIXES = (
    re.compile(r"^accounts/[^/]+/(?:models|routers)/"),  # Fireworks
    _ROUTING_PREFIX,
    re.compile(r"^TEE/"),  # nano-gpt's confidential-compute variants
)

# A dotted vendor segment named in _ORG_VENDORS is kept as a hint and dropped from the key (Bedrock
# writes anthropic.claude-sonnet-5-v1:0).
_DOTTED_PREFIX = re.compile(r"^([a-z0-9-]+)\.", re.IGNORECASE)

_SUFFIXES = (
    re.compile(r"-v\d+:\d+$"),  # Bedrock ``-v1:0``
    re.compile(r":(?:latest|free)$"),
    re.compile(r"@\d{8}$"),
)

# A trailing quantization describes the serving, so it leaves the key; case-insensitive because
# providers disagree.
_QUANTIZATION = re.compile(r"[-_](fp4|fp8|fp16|bf16|int4|int8|awq|gptq|nvfp4|mxfp4)$", re.IGNORECASE)

# Fireworks writes a decimal point as p (glm-5p3); only between digits so a p in a word is left
# alone.
_P_FOR_POINT = re.compile(r"(?<=\d)p(?=\d)")

# A + names a different model (Command R+ is not Command R), so it stays in the grouping key and
# slug.
_NON_ALNUM = re.compile(r"[^a-z0-9+]+")

_ORG_VENDORS: dict[str, str] = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "meta": "Meta",
    "meta-llama": "Meta",
    "qwen": "Alibaba",
    "alibaba": "Alibaba",
    "deepseek": "DeepSeek",
    "deepseek-ai": "DeepSeek",
    "moonshotai": "Moonshot AI",
    "mistral": "Mistral AI",
    "mistralai": "Mistral AI",
    "z-ai": "Z.ai",
    "zai": "Z.ai",
    "zai-org": "Z.ai",
    "zhipuai": "Z.ai",
    "nvidia": "NVIDIA",
    "microsoft": "Microsoft",
    "minimaxai": "MiniMax",
    "minimax": "MiniMax",
    "bytedance": "ByteDance",
    "bytedance-seed": "ByteDance",
    "nousresearch": "Nous Research",
    "openbmb": "OpenBMB",
    "xai": "xAI",
    "x-ai": "xAI",
    "cohere": "Cohere",
    "amazon": "Amazon",
    "ai21": "AI21",
    "perplexity": "Perplexity",
    "fireworks": "Fireworks",
    "thinkingmachines": "Thinking Machines",
    "xiaomi": "Xiaomi",
    "tencent": "Tencent",
    "stepfun": "StepFun",
    "sakana": "Sakana AI",
    "poolside": "Poolside",
    "meituan": "Meituan",
    "arcee-ai": "Arcee AI",
    "inclusionai": "inclusionAI",
    "upstage": "Upstage",
    "writer": "Writer",
    "ibm": "IBM",
    "sarvam": "Sarvam AI",
    "swiss-ai": "Swiss AI",
    "aisingapore": "AI Singapore",
    "sdaia": "SDAIA",
    "mixedbread": "Mixedbread",
    "trendyol": "Trendyol",
}

# Matched as a prefix of the normalized key, longest first, so gptoss wins over gpt.
_KEY_VENDORS: tuple[tuple[str, str], ...] = tuple(
    sorted(
        {
            "gptoss": "OpenAI",
            "gpt": "OpenAI",
            "o1": "OpenAI",
            "o3": "OpenAI",
            "o4": "OpenAI",
            "chatgpt": "OpenAI",
            "claude": "Anthropic",
            "llama": "Meta",
            "qwen": "Alibaba",
            "qwq": "Alibaba",
            "deepseek": "DeepSeek",
            "kimi": "Moonshot AI",
            "glm": "Z.ai",
            "gemini": "Google",
            "gemma": "Google",
            "mistral": "Mistral AI",
            "mixtral": "Mistral AI",
            "codestral": "Mistral AI",
            "devstral": "Mistral AI",
            "pixtral": "Mistral AI",
            "magistral": "Mistral AI",
            "ministral": "Mistral AI",
            "voxtral": "Mistral AI",
            "grok": "xAI",
            "nemotron": "NVIDIA",
            "phi": "Microsoft",
            "minimax": "MiniMax",
            "command": "Cohere",
            "nova": "Amazon",
            "seed": "ByteDance",
            "hermes": "Nous Research",
            "jamba": "AI21",
            "sonar": "Perplexity",
            "ember": "Fireworks",
            "inkling": "Thinking Machines",
        }.items(),
        key=lambda item: -len(item[0]),
    )
)

# The vendor's own provider entry can win the display-name vote over a reseller's spelling.
_VENDOR_PROVIDERS: dict[str, frozenset[str]] = {
    "OpenAI": frozenset({"openai"}),
    "Anthropic": frozenset({"anthropic"}),
    "Google": frozenset({"google", "gemini", "vertex", "vertexai"}),
    "Meta": frozenset({"meta"}),
    "Alibaba": frozenset({"alibaba", "dashscope", "qwen"}),
    "DeepSeek": frozenset({"deepseek"}),
    "Moonshot AI": frozenset({"moonshot", "moonshotai"}),
    "Mistral AI": frozenset({"mistral"}),
    "Z.ai": frozenset({"zai", "z-ai", "zhipu"}),
    "xAI": frozenset({"xai"}),
    "Cohere": frozenset({"cohere"}),
    "Amazon": frozenset({"bedrock", "aws"}),
    "Perplexity": frozenset({"perplexity"}),
    "MiniMax": frozenset({"minimax"}),
}

_OWN_PROVIDERS_BY_SLUG: dict[str, frozenset[str]] = {}


def own_providers_for_vendor_slug(slug: str) -> frozenset[str]:
    if not _OWN_PROVIDERS_BY_SLUG:
        _OWN_PROVIDERS_BY_SLUG.update({vendor_slug(vendor): ids for vendor, ids in _VENDOR_PROVIDERS.items()})
    return _OWN_PROVIDERS_BY_SLUG.get(slug.lower(), frozenset())


def vendor_publishing_on(provider_id: str) -> str | None:
    wanted = provider_id.lower()
    return next((vendor for vendor, ids in _VENDOR_PROVIDERS.items() if wanted in ids), None)


# Hand rulings keyed provider_type/model_id, valued with the grouping key to use.
_OVERRIDES: dict[str, str] = {}


_REMEMBERED_NAMES = 16_384


@lru_cache(_REMEMBERED_NAMES)
def normalize(text: str) -> str:
    return _NON_ALNUM.sub("", _P_FOR_POINT.sub(".", text.lower()))


_NON_SLUG = re.compile(r"[^a-z0-9.+]+")
_VENDOR_SPACES = re.compile(r"\s+")


def slugify(text: str) -> str:
    """Removing dashes and dots gives normalize of the same text, so two groups with different keys
    cannot share a slug.
    """
    return _NON_SLUG.sub("-", _P_FOR_POINT.sub(".", text.lower())).strip("-.")


def vendor_slug(vendor: str) -> str:
    return _NON_ALNUM.sub("-", _VENDOR_SPACES.sub("", vendor.lower())).strip("-")


# A leading vendor name is dropped only when the rest is a family that vendor makes, so DeepSeek V4
# keeps its name.
_LEADING_WORD = re.compile(r"([a-z0-9]+)[\s_-]+", re.IGNORECASE)


def org_vendor(org: str) -> str | None:
    return _ORG_VENDORS.get(org.lower())


def _family_vendor(key: str) -> str | None:
    for prefix, vendor in _KEY_VENDORS:
        if key.startswith(prefix):
            return vendor
    return None


@lru_cache(_REMEMBERED_NAMES)
def _strip_vendor_prefix(text: str) -> tuple[str, str | None]:
    match = _LEADING_WORD.match(text)
    if match:
        vendor = _ORG_VENDORS.get(match.group(1).lower())
        rest = text[match.end() :]
        if vendor is not None and _family_vendor(normalize(rest)) == vendor:
            return rest, vendor
    return text, None


@dataclass(frozen=True)
class CleanedId:
    model: str
    """The id with path, org, region and version pins removed."""

    vendor_hint: str | None
    """The vendor an org segment or dotted prefix named, when one did."""

    quantization: str | None
    """A trailing ``-fp8`` and the like, lowercased, when the id carried one."""


@lru_cache(_REMEMBERED_NAMES)
def clean_model_id(model_id: str) -> CleanedId:
    text = model_id
    for prefix in _PATH_PREFIXES:
        text = prefix.sub("", text)

    vendor_hint: str | None = None
    if "/" in text:
        org, _, text = text.rpartition("/")
        vendor_hint = _ORG_VENDORS.get(org.rsplit("/", 1)[-1].lower())

    dotted = _DOTTED_PREFIX.match(text)
    if dotted and (dotted_vendor := _ORG_VENDORS.get(dotted.group(1).lower())):
        vendor_hint = vendor_hint or dotted_vendor
        text = text[dotted.end() :]

    text, prefixed = _strip_vendor_prefix(text)
    vendor_hint = vendor_hint or prefixed

    for suffix in _SUFFIXES:
        text = suffix.sub("", text)

    quantization: str | None = None
    quant = _QUANTIZATION.search(text)
    if quant:
        quantization = quant.group(1).lower()
        text = text[: quant.start()]

    return CleanedId(model=text, vendor_hint=vendor_hint, quantization=quantization)


def _model_name(model_id: str, name: str) -> str:
    return _ROUTING_QUALIFIER.sub("", name) if _ROUTING_PREFIX.match(model_id) else name


def _name_key(name: str) -> str:
    # A reseller may put the org or vendor into the display name too; neither is part of the model.
    return normalize(_display_name(name))


def _display_name(name: str) -> str:
    return _strip_vendor_prefix(name.rsplit("/", 1)[-1])[0]


def identity_key(provider_type: str, model_id: str, name: str | None) -> str:
    """Never empty: an id that normalizes to nothing falls back to the raw id so it still groups
    with itself.
    """
    override = _OVERRIDES.get(f"{provider_type}/{model_id}")
    if override is not None:
        return override
    if name:
        key = _name_key(_model_name(model_id, name))
        if key:
            return key
    key = normalize(clean_model_id(model_id).model)
    return key or normalize(model_id) or model_id


def canonical_vendor(canonical_id: str | None) -> str | None:
    """An org with no table entry is named as models.dev spells it, so a new lab shows under its own
    name.
    """
    if not canonical_id or "/" not in canonical_id:
        return None
    org = canonical_id.split("/", 1)[0].strip()
    return _ORG_VENDORS.get(org.lower(), org) or None


def infer_vendor(model_id: str, key: str, canonical_id: str | None = None) -> str | None:
    """models.dev's canonical id goes first since an id's org segment can name a router
    (amazon/google.gemma-3-4b-it).
    """
    known = (
        _ORG_VENDORS.get(canonical_id.split("/", 1)[0].strip().lower())
        if canonical_id and "/" in canonical_id
        else None
    )
    return known or clean_model_id(model_id).vendor_hint or _family_vendor(key) or canonical_vendor(canonical_id)


@dataclass(frozen=True)
class OfferingSeed:
    selector: str
    provider_type: str
    model_id: str
    name: str | None = None
    canonical_id: str | None = None
    """models.dev's ``canonical_model_id``, ``vendor/model``, when it has one."""


@dataclass(frozen=True)
class ModelIdentity:
    key: str
    slug: str
    """The model's own segment of its id: ``glm-5.3``."""
    name: str
    vendor: str | None
    selectors: tuple[str, ...]

    @property
    def id(self) -> str:
        """What a request may send as model to reach it, and its page path; a model with no nameable
        vendor is its bare slug.
        """
        return f"{vendor_slug(self.vendor)}/{self.slug}" if self.vendor else self.slug


def name_from_id(model_id: str) -> str:
    return _P_FOR_POINT.sub(".", clean_model_id(model_id).model)


def _vote_name(seeds: list[OfferingSeed], vendor: str | None) -> str:
    """A tie goes to the spelling appearing first in the caller's sorted order, so the answer is
    stable.
    """
    if vendor is not None:
        own = _VENDOR_PROVIDERS.get(vendor, frozenset())
        for seed in seeds:
            if seed.name and seed.provider_type in own:
                return _display_name(_model_name(seed.model_id, seed.name))
    spellings = [_display_name(_model_name(seed.model_id, seed.name)) for seed in seeds if seed.name]
    if spellings:
        counts = Counter(spellings)
        return max(spellings, key=lambda name: (counts[name], -spellings.index(name)))
    return name_from_id(seeds[0].model_id)


def _vote_vendor(seeds: list[OfferingSeed], key: str) -> str | None:
    votes = Counter(
        vendor for seed in seeds if (vendor := infer_vendor(seed.model_id, key, seed.canonical_id)) is not None
    )
    if not votes:
        return None
    return sorted(votes.items(), key=lambda item: (-item[1], item[0]))[0][0]


def group_offerings(seeds: Iterable[OfferingSeed]) -> dict[str, ModelIdentity]:
    by_key: dict[str, list[OfferingSeed]] = {}
    for seed in seeds:
        by_key.setdefault(identity_key(seed.provider_type, seed.model_id, seed.name), []).append(seed)

    identities: dict[str, ModelIdentity] = {}
    for key, members in by_key.items():
        vendor = _vote_vendor(members, key)
        name = _vote_name(members, vendor)
        # An override can give a group a name that does not normalize to its key, so the key itself
        # is the safe slug then.
        slug = slugify(name)
        identities[key] = ModelIdentity(
            key=key,
            slug=slug if normalize(slug) == key else key,
            name=name,
            vendor=vendor,
            selectors=tuple(seed.selector for seed in members),
        )
    return identities


__all__ = [
    "CleanedId",
    "vendor_slug",
    "ModelIdentity",
    "OfferingSeed",
    "canonical_vendor",
    "clean_model_id",
    "group_offerings",
    "identity_key",
    "infer_vendor",
    "name_from_id",
    "normalize",
    "org_vendor",
    "own_providers_for_vendor_slug",
    "slugify",
]
