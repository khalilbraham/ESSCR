from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.integrate import solve_ivp

from .compiler import CompiledModel


@dataclass
class SimulationResult:
    times: np.ndarray
    states: np.ndarray  # shape: [n_compartments, n_time]

    def concentration(self, compiled: CompiledModel, compartment: str) -> np.ndarray:
        idx = compiled.index[compartment]
        return self.states[idx, :] / compiled.model.volume_of(compartment)


def simulate(compiled: CompiledModel, t_eval: np.ndarray, method: str = "LSODA") -> SimulationResult:
    t_eval = np.asarray(t_eval, dtype=float)
    if t_eval.ndim != 1 or t_eval.size < 2:
        raise ValueError("t_eval must be a 1D array with at least 2 points")
    if np.any(np.diff(t_eval) <= 0):
        raise ValueError("t_eval must be strictly increasing")

    model = compiled.model
    y_current = np.array([c.initial_amount for c in model.compartments], dtype=float)

    t0 = float(t_eval[0])
    tf = float(t_eval[-1])

    doses = sorted(model.doses, key=lambda d: d.time)
    dose_index = 0

    # Apply boluses at or before simulation start.
    while dose_index < len(doses) and doses[dose_index].time <= t0:
        d = doses[dose_index]
        y_current[compiled.index[d.compartment]] += d.amount
        dose_index += 1

    # Segment boundaries at dose times inside (t0, tf).
    boundaries: List[float] = []
    for d in doses[dose_index:]:
        if t0 < d.time < tf:
            boundaries.append(float(d.time))
    boundaries = sorted(set(boundaries))
    boundaries.append(tf)

    all_t: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    seg_start = t0

    for seg_end in boundaries:
        mask = (t_eval >= seg_start - 1e-12) & (t_eval <= seg_end + 1e-12)
        seg_t = t_eval[mask]

        if seg_t.size == 0 or seg_t[0] > seg_start + 1e-12:
            seg_t = np.concatenate(([seg_start], seg_t))

        if seg_t[-1] < seg_end - 1e-12:
            seg_t = np.concatenate((seg_t, [seg_end]))

        seg_t = np.unique(np.round(seg_t, 12))

        sol = solve_ivp(
            compiled.rhs,
            t_span=(seg_start, seg_end),
            y0=y_current,
            t_eval=seg_t,
            method=method,
            rtol=1e-6,
            atol=1e-9,
        )
        if not sol.success:
            raise RuntimeError(f"ODE solve failed on segment [{seg_start}, {seg_end}]: {sol.message}")

        t_seg = sol.t
        y_seg = sol.y
        if all_t:
            # Drop repeated boundary point.
            t_seg = t_seg[1:]
            y_seg = y_seg[:, 1:]

        all_t.append(t_seg)
        all_y.append(y_seg)

        y_current = sol.y[:, -1].copy()
        seg_start = seg_end

        # Apply doses at this exact boundary before next segment.
        while dose_index < len(doses) and abs(doses[dose_index].time - seg_end) <= 1e-10:
            d = doses[dose_index]
            y_current[compiled.index[d.compartment]] += d.amount
            dose_index += 1

    return SimulationResult(times=np.concatenate(all_t), states=np.concatenate(all_y, axis=1))
