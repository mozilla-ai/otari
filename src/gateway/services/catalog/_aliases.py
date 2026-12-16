import re


def hide_alias_target(text: str, *, alias: str | None, instance: str, model: str, dispatch_model: str) -> str:
    """A provider's message often names the model it was asked for, which for an aliased request is
    the target the alias hides.
    """
    if alias is None:
        return text
    targets = {f"{instance}:{model}", dispatch_model, model}
    # Only a whole name is replaced, longest first; a leading ``/`` is a path, so Gemini's
    # ``models/<name>`` still hides the target.
    alternatives = "|".join(re.escape(target) for target in sorted(targets, key=len, reverse=True))
    pattern = rf"(?<![\w.:-])(?:{alternatives})(?!\w|[.:/-]\w)"
    return re.sub(pattern, lambda _match: alias, text)
