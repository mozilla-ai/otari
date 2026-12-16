"""Single-pass ``re.sub`` never rescans inserted text, an unknown placeholder raises, and only the
HTML body escapes values (free-text names).
"""

import re
from functools import lru_cache
from html import escape
from importlib import resources
from typing import Final

from gateway.services.mail.message import MailMessage
from gateway.services.mail.transports import sanitize_header_value

_PLACEHOLDER: Final = re.compile(r"\{\{([A-Z0-9_]+)\}\}")

# Substituted into the layout before the value pass; not available to a caller as a value name.
_LAYOUT_SLOT: Final = "{{BODY}}"
_RESERVED_VALUES: Final = frozenset({"BODY", "SUBJECT", "PREHEADER", "MARK", "FONT_FACES"})

# A test holds these to ``web/public``, since a moved file would break every message without failing
# anything.
MARK_PATH: Final = "pwa/icon-192.png"
FONT_FILES: Final = (
    ("Mozilla Text", "fonts/MozillaText-Variable.woff2", "200 700"),
    ("Mozilla Headline", "fonts/MozillaHeadline-Variable.woff2", "200 700"),
    ("Fira Code", "fonts/FiraCode-VariableFont_wght.woff2", "300 700"),
)


class MailTemplateError(Exception): ...


# ``name`` is interpolated into a resource path and the result cached forever, so a name from
# outside would be a traversal read and an unbounded cache.
_TEMPLATE_NAME = re.compile(r"\A_?[a-z][a-z0-9_]*\.(html|txt)\Z")


@lru_cache(maxsize=None)
def _load(name: str) -> str:
    """Cached because the set of templates is fixed at build time; ``resources.files`` also resolves
    inside a wheel or a zipimport.
    """
    if not _TEMPLATE_NAME.match(name):
        raise MailTemplateError(f"Not a valid email template name: {name!r}")
    try:
        return resources.files("gateway").joinpath(f"templates/email/{name}").read_text(encoding="utf-8")
    # A zipimported package raises ``KeyError`` for a missing entry where a filesystem raises
    # ``OSError``, so a wheel installed as a zip behaves alike.
    except (OSError, KeyError) as exc:
        raise MailTemplateError(f"Missing email template: {name}") from exc


def _fill(document: str, values: dict[str, str], *, template: str) -> str:
    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            raise MailTemplateError(f"Template {template!r} uses {{{{{name}}}}}, which was not supplied")
        return values[name]

    return _PLACEHOLDER.sub(substitute, document)


def _preheader(text: str) -> str:
    """Padded so a client does not fill the rest of the preview with the first words of the card."""
    if not text:
        return ""
    padding = "&#847;&zwnj;&nbsp;" * 40
    return (
        '<div style="display:none; max-height:0; max-width:0; overflow:hidden; opacity:0; mso-hide:all;">'
        f"{escape(text)}{padding}</div>"
    )


def _mark(asset_root: str | None) -> str:
    if asset_root is None:
        return ""
    return (
        f'<img src="{escape(asset_root)}/{MARK_PATH}" width="24" height="24" alt="" '
        'style="display:inline-block; vertical-align:middle; border:0; outline:none; width:24px; height:24px;">'
        "&nbsp;&nbsp;"
    )


def _font_faces(asset_root: str | None) -> str:
    if asset_root is None:
        return ""
    return "".join(
        f"@font-face {{ font-family:'{family}'; src:url('{escape(asset_root)}/{path}') format('woff2'); "
        f"font-weight:{weights}; font-style:normal; }}"
        for family, path, weights in FONT_FILES
    )


def render_email(
    template: str,
    *,
    subject: str,
    values: dict[str, str],
    preheader: str = "",
    asset_root: str | None = None,
) -> MailMessage:
    """``subject`` is unescaped (a header) and stripped of CR/LF, so a free-text organization name
    cannot break or inject into the header.
    """
    reserved = _RESERVED_VALUES & values.keys()
    if reserved:
        # A caller-supplied SUBJECT would be silently overwritten and BODY never substituted, so
        # both are refused.
        raise MailTemplateError(f"Reserved template value(s): {sorted(reserved)}")

    rendered_subject = sanitize_header_value(_fill(subject, values, template=f"{template} subject"))

    # The body's trailing newline is dropped so a layout with a blank line before its footer yields
    # one blank line, not two.
    html_document = _load("_layout.html").replace(_LAYOUT_SLOT, _load(f"{template}.html").rstrip("\n"))
    html_values = {name: escape(value) for name, value in values.items()}
    html_values["SUBJECT"] = escape(rendered_subject)
    html_values["PREHEADER"] = _preheader(_fill(preheader, values, template=f"{template} preheader"))
    html_values["MARK"] = _mark(asset_root)
    html_values["FONT_FACES"] = _font_faces(asset_root)

    text_document = _load("_layout.txt").replace(_LAYOUT_SLOT, _load(f"{template}.txt").rstrip("\n"))
    text_values = dict(values)
    text_values["SUBJECT"] = rendered_subject

    return MailMessage(
        subject=rendered_subject,
        html=_fill(html_document, html_values, template=f"{template}.html"),
        text=_fill(text_document, text_values, template=f"{template}.txt"),
    )


__all__ = ["MailTemplateError", "render_email"]
