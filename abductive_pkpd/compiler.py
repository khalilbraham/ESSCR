from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np

from .dsl import FlowKind, ModelSpec, ObservationKind


@dataclass
class CompiledModel:
    model: ModelSpec
    rhs: Callable[[float, np.ndarray], np.ndarray]
    index: Dict[str, int]

    def concentration(self, state: np.ndarray, compartment: str) -> float:
        idx = self.index[compartment]
        amount = state[idx]
        volume = self.model.volume_of(compartment)
        return float(amount / volume)

    def evaluate_observations(self, times: np.ndarray, states: np.ndarray) -> dict[str, float | np.ndarray]:
        out: dict[str, float | np.ndarray] = {}

        for obs in self.model.observations:
            idx = self.index[obs.compartment]
            concentrations = states[idx, :] / self.model.volume_of(obs.compartment)

            if obs.kind == ObservationKind.CONCENTRATION:
                out[obs.name] = concentrations
            elif obs.kind == ObservationKind.CMAX:
                out[obs.name] = float(np.max(concentrations))
            elif obs.kind == ObservationKind.AUC:
                out[obs.name] = float(np.trapz(concentrations, times))
            elif obs.kind == ObservationKind.TIMEPOINTS:
                target_times = np.array(obs.times, dtype=float)
                interpolated = np.interp(target_times, times, concentrations)
                out[obs.name] = interpolated
            else:
                raise ValueError(f"Unsupported observation kind: {obs.kind}")

        return out


EPS = 1e-12


def compile_model(model: ModelSpec) -> CompiledModel:
    idx = model.compartment_index()

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        dy = np.zeros_like(y, dtype=float)

        for flow in model.flows:
            src_i = idx[flow.source]
            src_amount = max(float(y[src_i]), 0.0)

            if flow.kind == FlowKind.FIRST_ORDER:
                rate = flow.rate_constant * src_amount
            elif flow.kind == FlowKind.MICHAELIS_MENTEN:
                rate = flow.vmax * src_amount / (flow.km + src_amount + EPS)
            elif flow.kind == FlowKind.TRANSIT:
                k_tr = (flow.n_transit + 1.0) / flow.mtt
                rate = k_tr * src_amount
            else:
                raise ValueError(f"Unsupported flow kind: {flow.kind}")

            dy[src_i] -= rate
            if flow.target is not None:
                dy[idx[flow.target]] += rate

        return dy

    return CompiledModel(model=model, rhs=rhs, index=idx)
