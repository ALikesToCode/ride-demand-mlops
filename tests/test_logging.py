from __future__ import annotations

import json
import logging

from ride_demand.logging_utils import JsonFormatter


def _record(**extra: object) -> logging.LogRecord:
    record = logging.LogRecord("svc", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_extra_fields_become_json_keys() -> None:
    line = json.loads(JsonFormatter().format(_record(model_version="v1", status=200)))
    assert line["msg"] == "hello world"
    assert line["level"] == "INFO"
    assert line["model_version"] == "v1"
    assert line["status"] == 200


def test_terminal_colour_copy_is_dropped() -> None:
    line = json.loads(JsonFormatter().format(_record(color_message="\x1b[36mhello\x1b[0m")))
    assert "color_message" not in line
