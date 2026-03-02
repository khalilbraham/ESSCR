from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FlowKind(str, Enum):
    FIRST_ORDER = "first_order"
    MICHAELIS_MENTEN = "michaelis_menten"
    TRANSIT = "transit"


class ObservationKind(str, Enum):
    CONCENTRATION = "concentration"
    CMAX = "cmax"
    AUC = "auc"
    TIMEPOINTS = "timepoints"


class Compartment(BaseModel):
    name: str = Field(min_length=1)
    volume: float = Field(gt=0.0, description="Compartment volume in liters")
    initial_amount: float = Field(ge=0.0, description="Initial amount in mass units")


class DoseEvent(BaseModel):
    compartment: str = Field(min_length=1)
    amount: float = Field(gt=0.0)
    time: float = Field(ge=0.0)


class Flow(BaseModel):
    name: str = Field(min_length=1)
    kind: FlowKind
    source: str = Field(min_length=1)
    target: Optional[str] = None

    # First-order parameters
    rate_constant: Optional[float] = Field(default=None, gt=0.0)

    # Michaelis-Menten parameters
    vmax: Optional[float] = Field(default=None, gt=0.0)
    km: Optional[float] = Field(default=None, gt=0.0)

    # Transit parameters
    mtt: Optional[float] = Field(default=None, gt=0.0)
    n_transit: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_kind_parameters(self) -> "Flow":
        if self.kind == FlowKind.FIRST_ORDER:
            if self.rate_constant is None:
                raise ValueError("first_order flow requires rate_constant")
        elif self.kind == FlowKind.MICHAELIS_MENTEN:
            if self.vmax is None or self.km is None:
                raise ValueError("michaelis_menten flow requires vmax and km")
        elif self.kind == FlowKind.TRANSIT:
            if self.mtt is None or self.n_transit is None:
                raise ValueError("transit flow requires mtt and n_transit")
        return self


class Observation(BaseModel):
    name: str = Field(min_length=1)
    kind: ObservationKind
    compartment: str = Field(min_length=1)
    times: List[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_times(self) -> "Observation":
        if self.kind in {ObservationKind.TIMEPOINTS, ObservationKind.AUC} and not self.times:
            raise ValueError("timepoints and auc observations require non-empty times")
        return self


class ModelSpec(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    name: str = Field(min_length=1)
    compartments: List[Compartment]
    flows: List[Flow]
    doses: List[DoseEvent] = Field(default_factory=list)
    observations: List[Observation] = Field(default_factory=list)
    residual_error_sd: float = Field(default=0.1, gt=0.0)
    metadata: Dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_references(self) -> "ModelSpec":
        names = [c.name for c in self.compartments]
        if len(names) != len(set(names)):
            raise ValueError("compartment names must be unique")

        for flow in self.flows:
            if flow.source not in names:
                raise ValueError(f"flow source '{flow.source}' not found")
            if flow.target is not None and flow.target not in names:
                raise ValueError(f"flow target '{flow.target}' not found")

        for dose in self.doses:
            if dose.compartment not in names:
                raise ValueError(f"dose compartment '{dose.compartment}' not found")

        for obs in self.observations:
            if obs.compartment not in names:
                raise ValueError(f"observation compartment '{obs.compartment}' not found")

        return self

    def compartment_index(self) -> Dict[str, int]:
        return {c.name: i for i, c in enumerate(self.compartments)}

    def volume_of(self, name: str) -> float:
        for c in self.compartments:
            if c.name == name:
                return c.volume
        raise KeyError(name)
