from __future__ import annotations

import json
from typing import Any, Dict

from .dsl import ModelSpec


def model_spec_json_schema() -> Dict[str, Any]:
    schema = ModelSpec.model_json_schema()
    schema["additionalProperties"] = False
    return schema


def dsl_generation_contract() -> str:
    return (
        "Return ONLY JSON that conforms to the ModelSpec schema. "
        "Do not emit prose, markdown, or comments. "
        "Preserve compartment names and only modify structure/parameters needed to reduce residuals."
    )


def parse_model_spec_json(raw: str | Dict[str, Any]) -> ModelSpec:
    if isinstance(raw, str):
        data = json.loads(raw)
    else:
        data = raw
    return ModelSpec.model_validate(data)
