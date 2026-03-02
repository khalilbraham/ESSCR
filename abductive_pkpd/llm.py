from __future__ import annotations

import json
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any, Dict

from .dsl import FlowKind, ModelSpec
from .grammar import dsl_generation_contract, model_spec_json_schema, parse_model_spec_json


class DSLUpdateLLM(ABC):
    @abstractmethod
    def propose_update(
        self,
        current_model: ModelSpec,
        discrepancy_hint: str,
        context: Dict[str, Any],
    ) -> ModelSpec:
        raise NotImplementedError


class OpenAIJSONSchemaLLM(DSLUpdateLLM):
    def __init__(self, model: str = "gpt-4.1") -> None:
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install openai to use OpenAIJSONSchemaLLM") from exc

        self._client = OpenAI()
        self._model = model

    def propose_update(
        self,
        current_model: ModelSpec,
        discrepancy_hint: str,
        context: Dict[str, Any],
    ) -> ModelSpec:
        schema = model_spec_json_schema()
        system_prompt = (
            "You are a pharmacometrics model editor. "
            + dsl_generation_contract()
        )

        user_prompt = {
            "task": "Refine PKPD model structure and parameters to reduce trajectory residuals.",
            "discrepancy_hint": discrepancy_hint,
            "context": context,
            "current_model": current_model.model_dump(),
        }

        response = self._client.responses.create(
            model=self._model,
            input=[
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": json.dumps(user_prompt)}],
                },
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "ModelSpec",
                    "schema": schema,
                    "strict": True,
                }
            },
        )

        return parse_model_spec_json(response.output_text)


class AnthropicJSONLLM(DSLUpdateLLM):
    """Anthropic adapter with strict post-validation against the DSL schema."""

    def __init__(self, model: str = "claude-3-7-sonnet-latest") -> None:
        try:
            import anthropic
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install anthropic to use AnthropicJSONLLM") from exc

        self._client = anthropic.Anthropic()
        self._model = model

    def propose_update(
        self,
        current_model: ModelSpec,
        discrepancy_hint: str,
        context: Dict[str, Any],
    ) -> ModelSpec:
        system_prompt = (
            "You are a pharmacometrics model editor. "
            + dsl_generation_contract()
        )

        payload = {
            "task": "Refine model",
            "discrepancy_hint": discrepancy_hint,
            "context": context,
            "current_model": current_model.model_dump(),
            "json_schema": model_spec_json_schema(),
        }

        response = self._client.messages.create(
            model=self._model,
            max_tokens=3000,
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": json.dumps(payload),
                }
            ],
        )

        text_blocks = [b.text for b in response.content if getattr(b, "type", "") == "text"]
        raw = "\n".join(text_blocks)
        return parse_model_spec_json(raw)


class HeuristicAbductiveLLM(DSLUpdateLLM):
    """Deterministic stand-in for development and offline experiments."""

    def propose_update(
        self,
        current_model: ModelSpec,
        discrepancy_hint: str,
        context: Dict[str, Any],
    ) -> ModelSpec:
        updated = deepcopy(current_model.model_dump())

        hint = discrepancy_hint.lower()

        has_peripheral = any(c["name"] == "peripheral" for c in updated["compartments"])

        if "add a peripheral compartment" in hint and not has_peripheral:
            updated["compartments"].append(
                {"name": "peripheral", "volume": 35.0, "initial_amount": 0.0}
            )
            updated["flows"].append(
                {
                    "name": "q12",
                    "kind": FlowKind.FIRST_ORDER.value,
                    "source": "central",
                    "target": "peripheral",
                    "rate_constant": 0.45,
                }
            )
            updated["flows"].append(
                {
                    "name": "q21",
                    "kind": FlowKind.FIRST_ORDER.value,
                    "source": "peripheral",
                    "target": "central",
                    "rate_constant": 0.22,
                }
            )

        if "clearance appears too fast" in hint:
            for flow in updated["flows"]:
                if (
                    flow["source"] == "central"
                    and flow.get("target") is None
                    and flow["kind"] == FlowKind.FIRST_ORDER.value
                    and flow.get("rate_constant")
                ):
                    flow["rate_constant"] = max(0.01, 0.7 * float(flow["rate_constant"]))

        if "clearance appears too slow" in hint:
            for flow in updated["flows"]:
                if (
                    flow["source"] == "central"
                    and flow.get("target") is None
                    and flow["kind"] == FlowKind.FIRST_ORDER.value
                    and flow.get("rate_constant")
                ):
                    flow["rate_constant"] = 1.3 * float(flow["rate_constant"])

        if "saturable elimination" in hint:
            replaced = False
            new_flows = []
            for flow in updated["flows"]:
                if (
                    flow["source"] == "central"
                    and flow.get("target") is None
                    and flow["kind"] == FlowKind.FIRST_ORDER.value
                    and not replaced
                ):
                    k = float(flow["rate_constant"])
                    new_flows.append(
                        {
                            "name": "elim_mm",
                            "kind": FlowKind.MICHAELIS_MENTEN.value,
                            "source": "central",
                            "target": None,
                            "vmax": max(0.2, 12.0 * k),
                            "km": 40.0,
                        }
                    )
                    replaced = True
                else:
                    new_flows.append(flow)
            updated["flows"] = new_flows

        if "peak is too low" in hint:
            for dose in updated.get("doses", []):
                if dose["compartment"] == "central":
                    dose["amount"] = 1.1 * float(dose["amount"])

        return ModelSpec.model_validate(updated)
