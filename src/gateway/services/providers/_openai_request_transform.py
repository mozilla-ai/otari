"""Skip the OpenAI SDK's request transform where it cannot change the request.

Before each request the OpenAI SDK walks the whole body against its parameter
type, to rename aliased keys and format dates and files. Chat completion and
response parameters declare neither, so on a body of plain JSON the walk returns
what it was given, minus omitted arguments. It still costs CPU in proportion to
the conversation (44 ms on a laptop for 550 messages and 70 tools), and it runs
on the event loop, stalling every other request on the process meanwhile.

Remove once https://github.com/openai/openai-python/issues/4021 is fixed in the
locked SDK.
"""

from __future__ import annotations

import functools
from typing import TypeVar, cast

from openai._utils import _transform, is_given
from openai._utils._transform import PropertyInfo
from typing_extensions import get_args, is_typeddict

_T = TypeVar("_T")

_sdk_transform = _transform.async_transform
_JSON_SCALARS = frozenset({str, int, float, bool, type(None)})


@functools.cache
def _rewrites(expected_type: type) -> bool:
    """Whether any field under ``expected_type`` carries an alias or a format the transform applies."""
    pending: list[object] = [expected_type]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        for meta in getattr(current, "__metadata__", ()):
            if isinstance(meta, PropertyInfo) and (meta.alias is not None or meta.format is not None):
                return True
        if is_typeddict(current):
            try:
                pending.extend(_transform.get_type_hints(current, include_extras=True).values())
            except (NameError, TypeError):
                return True
        pending.extend(get_args(current))
    return False


def _is_plain_json(value: object) -> bool:
    """Whether ``value`` holds nothing but JSON's own types, so the transform has nothing to dump or format."""
    pending = [value]
    while pending:
        current = pending.pop()
        kind = type(current)
        if kind is dict:
            pending.extend(cast("dict[object, object]", current).values())
        elif kind is list:
            pending.extend(cast("list[object]", current))
        elif kind not in _JSON_SCALARS:
            return False
    return True


async def _async_transform(data: _T, expected_type: object) -> _T:
    if type(data) is dict and is_typeddict(expected_type):
        given = {key: value for key, value in cast("dict[str, object]", data).items() if is_given(value)}
        if not _rewrites(expected_type) and _is_plain_json(given):
            return cast("_T", given)
    return await _sdk_transform(data, expected_type)


def install() -> None:
    """Route the SDK's async transform through the shortcut above."""
    _transform.async_transform = _async_transform
