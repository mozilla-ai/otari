from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect


def test_trace_refusal_fields_round_trip_without_removing_usage_error_codes(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'trace-errors.db'}"
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[2] / "alembic"))
    config.set_main_option("sqlalchemy.url", url)
    config.attributes["configure_logger"] = False
    engine = create_engine(url)

    def columns(table: str) -> set[str]:
        return {column["name"] for column in inspect(engine).get_columns(table)}

    try:
        command.upgrade(config, "b3e1d9f4a6c2")
        fields = {"error_code", "error_reason"}
        assert fields <= columns("usage_logs")
        assert fields <= columns("trace_spans")
        extra = {"routing_attributes", "cancelled"}
        command.upgrade(config, "e83ab24cd617")
        assert extra <= columns("trace_spans")
        command.downgrade(config, "-1")
        assert extra.isdisjoint(columns("trace_spans"))
        assert fields <= columns("trace_spans")
        command.downgrade(config, "-1")
        assert fields & columns("usage_logs") == {"error_code"}
        assert fields.isdisjoint(columns("trace_spans"))
    finally:
        engine.dispose()
