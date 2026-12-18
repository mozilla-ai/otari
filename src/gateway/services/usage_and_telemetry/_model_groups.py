"""A breakdown keeps a row per model id because a model filter matches the id; this maps each row to
the model it belongs to.
"""

from gateway.schemas.usage_and_telemetry import UsageGroupRow
from gateway.services.catalog import ModelNames


def grouped_models(rows: list[UsageGroupRow]) -> list[UsageGroupRow]:
    names = ModelNames.current().of(row.key for row in rows if row.key is not None)
    return [
        row
        if row.key is None
        else row.model_copy(update={"model_group": names[row.key].group, "label": names[row.key].name})
        for row in rows
    ]
