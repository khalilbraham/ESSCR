from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .compiler import CompiledModel
from .evidence import EvidenceManifest
from .simulation import SimulationResult


def plot_fit(
    compiled: CompiledModel,
    simulation: SimulationResult,
    evidence: EvidenceManifest,
    out_path: str | Path,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))

    if "central" in compiled.index:
        sim_values = simulation.concentration(compiled, "central")
    else:
        first_compartment = next(iter(compiled.index.keys()))
        sim_values = simulation.concentration(compiled, first_compartment)

    plt.plot(simulation.times, sim_values, label="Simulated", linewidth=2)

    for traj in evidence.dynamic_trajectories:
        plt.scatter(traj.times, traj.values, s=25, alpha=0.8, label=f"Evidence: {traj.variable}")

    plt.xlabel("Time")
    plt.ylabel("Concentration")
    plt.title("PKPD Model vs Evidence Trajectory")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()

    return out_path
