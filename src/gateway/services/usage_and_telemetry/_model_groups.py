"""Which of a usage breakdown's model ids are one model, and that model's name.

A breakdown keeps a row per id, since a model filter matches the id; this gives
each row the model it belongs to (:class:`ModelNames`), so a client can show one
row per model.
"""

from gateway.schemas.usage_and_telemetry import UsageGroupRow
from gateway.services.catalog import ModelNames


def grouped_models(rows: list[UsageGroupRow]) -> list[UsageGroupRow]:
    """Each model row with ``model_group`` and ``label``, the same on every row of one model.

    The fold and a row with no id are left as they are.
    """
    names = ModelNames.current().of(row.key for row in rows if row.key is not None)
    return [
        row
        if row.key is None
        else row.model_copy(update={"model_group": names[row.key].group, "label": names[row.key].name})
        for row in rows
    ]
