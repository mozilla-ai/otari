"""Overrides win over models.dev and the server, and reach other workers within
``SERVED_MODEL_REFRESH_SECONDS``.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, fields

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.catalog import ModelMetadataOverride
from gateway.repositories.catalog import ModelMetadataOverrideRepository


@dataclass(frozen=True, slots=True)
class MetadataOverride:
    context_window: int | None = None
    max_output_tokens: int | None = None
    tool_call: bool | None = None
    reasoning: bool | None = None
    structured_output: bool | None = None
    input_modalities: tuple[str, ...] | None = None


_FIELDS = tuple(field.name for field in fields(MetadataOverride))

_overrides: dict[tuple[uuid.UUID | None, str], dict[str, MetadataOverride]] = {}
# Bumped by each local write, so a reload that read the rows before it does not undo it.
_generation = 0


def metadata_override(
    provider: str, model_id: str, organization_id: uuid.UUID | None = None
) -> MetadataOverride | None:
    return _overrides.get((organization_id, provider), {}).get(model_id)


def _override(row: ModelMetadataOverride) -> MetadataOverride:
    return MetadataOverride(
        context_window=row.context_window,
        max_output_tokens=row.max_output_tokens,
        tool_call=row.tool_call,
        reasoning=row.reasoning,
        structured_output=row.structured_output,
        input_modalities=tuple(row.input_modalities) if row.input_modalities is not None else None,
    )


def overrides_generation() -> int:
    return _generation


def _written() -> None:
    global _generation  # noqa: PLW0603
    _generation += 1


def replace_overrides(rows: Sequence[ModelMetadataOverride], generation: int | None = None) -> None:
    global _overrides  # noqa: PLW0603

    if generation is not None and generation != _generation:
        return
    overrides: dict[tuple[uuid.UUID | None, str], dict[str, MetadataOverride]] = {}
    for row in rows:
        overrides.setdefault((row.organization_id, row.provider), {})[row.model] = _override(row)
    _overrides = overrides


def _split(selector: str) -> tuple[str, str]:
    provider, separator, model = selector.partition(":")
    if not separator or not provider or not model:
        raise ValueError(f"'{selector}' is not a provider:model selector")
    return provider, model


class ModelMetadataOverrideService:
    def __init__(self, uow: UnitOfWork, *, overrides: ModelMetadataOverrideRepository):
        self.uow = uow
        self.overrides = overrides

    @staticmethod
    def current(selector: str, organization_id: uuid.UUID | None = None) -> MetadataOverride | None:
        provider, _, model = selector.partition(":")
        return metadata_override(provider, model, organization_id)

    async def set(
        self, selector: str, override: MetadataOverride, organization_id: uuid.UUID | None = None
    ) -> MetadataOverride:
        provider, model = _split(selector)
        if override == MetadataOverride():
            await self.clear(selector, organization_id)
            return override
        values = {name: getattr(override, name) for name in _FIELDS}
        if override.input_modalities is not None:
            values["input_modalities"] = list(override.input_modalities)
        async with self.uow:
            await self.overrides.put(provider, model, organization_id, values)
        _overrides.setdefault((organization_id, provider), {})[model] = override
        _written()
        return override

    async def clear_provider(self, provider: str, organization_id: uuid.UUID | None = None) -> None:
        """Joins the caller's block, so the worker's copy is left alone until the caller calls
        ``forget_provider`` after commit.
        """
        async with self.uow:
            await self.overrides.remove_provider(provider, organization_id)

    @staticmethod
    def forget_provider(provider: str, organization_id: uuid.UUID | None = None) -> None:
        _overrides.pop((organization_id, provider), None)
        _written()

    async def clear(self, selector: str, organization_id: uuid.UUID | None = None) -> bool:
        provider, model = _split(selector)
        async with self.uow:
            removed = await self.overrides.remove(provider, model, organization_id)
        _overrides.get((organization_id, provider), {}).pop(model, None)
        _written()
        return removed
