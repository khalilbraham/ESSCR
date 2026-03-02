from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from .compiler import CompiledModel
from .dsl import ModelSpec
from .evidence import EvidenceManifest
from .llm import DSLUpdateLLM
from .metrics import confidence_score, trajectory_fit_metrics
from .simulation import SimulationResult


@dataclass
class TrajectoryDiagnostic:
    variable: str
    nrmse: float
    log_likelihood: float
    early_residual_mean: float
    mid_residual_mean: float
    late_residual_mean: float
    peak_residual: float
    residual_obs_correlation: float


@dataclass
class RefinementResult:
    updated_model: ModelSpec
    discrepancy_report: str
    mean_nrmse: float
    mean_log_likelihood_per_point: float
    confidence: float
    diagnostics: List[TrajectoryDiagnostic]


def _map_variable_to_compartment(variable: str, compiled: CompiledModel) -> str:
    if variable in compiled.index:
        return variable
    if variable.endswith("_concentration"):
        candidate = variable.replace("_concentration", "")
        if candidate in compiled.index:
            return candidate
    if variable == "plasma_concentration" and "central" in compiled.index:
        return "central"
    if "central" in compiled.index:
        return "central"
    return next(iter(compiled.index.keys()))


def _segment_means(values: np.ndarray) -> tuple[float, float, float]:
    n = len(values)
    if n < 3:
        mean = float(np.mean(values))
        return mean, mean, mean

    i1 = n // 3
    i2 = 2 * n // 3
    return (
        float(np.mean(values[:i1])),
        float(np.mean(values[i1:i2])),
        float(np.mean(values[i2:])),
    )


def _build_hint(model: ModelSpec, diagnostics: List[TrajectoryDiagnostic]) -> str:
    if not diagnostics:
        return (
            "Discrepancy-driven refinement hint: no dynamic trajectory evidence was provided. "
            "Use structural claims and parameter estimates to propose a conservative model update."
        )

    has_peripheral = any(c.name == "peripheral" for c in model.compartments)

    mean_early = float(np.mean([d.early_residual_mean for d in diagnostics]))
    mean_late = float(np.mean([d.late_residual_mean for d in diagnostics]))
    mean_peak = float(np.mean([d.peak_residual for d in diagnostics]))
    mean_corr = float(np.mean([d.residual_obs_correlation for d in diagnostics]))
    mean_nrmse = float(np.mean([d.nrmse for d in diagnostics]))

    recommendations: List[str] = []

    if mean_nrmse > 0.18 and (mean_early < 0 < mean_late) and not has_peripheral:
        recommendations.append(
            "Residuals flip sign between early and late phases; add a peripheral compartment with reversible exchange."
        )

    if mean_late < -0.02:
        recommendations.append("Late concentrations are underpredicted; clearance appears too fast.")
    elif mean_late > 0.02:
        recommendations.append("Late concentrations are overpredicted; clearance appears too slow.")

    if mean_peak < -0.02:
        recommendations.append("Peak is too low; check dose magnitude or central volume.")
    elif mean_peak > 0.02:
        recommendations.append("Peak is too high; increase distribution or reduce input scale.")

    if mean_corr < -0.35:
        recommendations.append(
            "Residuals are concentration-dependent; consider saturable elimination (Michaelis-Menten)."
        )

    if not recommendations:
        recommendations.append("Tune elimination and inter-compartmental rates to reduce residual bias.")

    prefix = (
        "Discrepancy-driven refinement hint: "
        f"mean_nrmse={mean_nrmse:.3f}, mean_early_res={mean_early:.4f}, "
        f"mean_late_res={mean_late:.4f}, mean_peak_res={mean_peak:.4f}. "
    )

    return prefix + " ".join(recommendations)


def _diagnostics_to_report(diagnostics: List[TrajectoryDiagnostic], hint: str) -> str:
    lines = ["Discrepancy Report", "------------------"]
    for d in diagnostics:
        lines.append(
            (
                f"{d.variable}: NRMSE={d.nrmse:.4f}, LL={d.log_likelihood:.2f}, "
                f"residual_means(early/mid/late)=({d.early_residual_mean:.4f},"
                f" {d.mid_residual_mean:.4f}, {d.late_residual_mean:.4f}), "
                f"peak_residual={d.peak_residual:.4f}, corr(res,obs)={d.residual_obs_correlation:.3f}"
            )
        )
    lines.append("")
    lines.append(hint)
    return "\n".join(lines)


def refine(
    model: ModelSpec,
    compiled: CompiledModel,
    sim: SimulationResult,
    evidence: EvidenceManifest,
    llm: DSLUpdateLLM,
    error_threshold: float = 0.12,
) -> RefinementResult:
    if not evidence.dynamic_trajectories:
        report = (
            "Discrepancy Report\\n------------------\\n"
            "No dynamic trajectories available. Refinement skipped."
        )
        return RefinementResult(
            updated_model=model,
            discrepancy_report=report,
            mean_nrmse=float("inf"),
            mean_log_likelihood_per_point=float("-inf"),
            confidence=0.0,
            diagnostics=[],
        )

    diagnostics: List[TrajectoryDiagnostic] = []
    nrmse_values: List[float] = []
    ll_values: List[float] = []
    n_points = 0

    for traj in evidence.dynamic_trajectories:
        compartment = _map_variable_to_compartment(traj.variable, compiled)
        sim_values = sim.concentration(compiled, compartment)
        obs_times = np.array(traj.times, dtype=float)
        obs_values = np.array(traj.values, dtype=float)

        fit = trajectory_fit_metrics(
            sim_times=sim.times,
            sim_values=sim_values,
            obs_times=obs_times,
            obs_values=obs_values,
            sigma=model.residual_error_sd,
        )

        residuals = fit["residuals"]
        early, mid, late = _segment_means(residuals)

        peak_idx = int(np.argmax(obs_values))
        peak_residual = float(residuals[peak_idx])

        if np.std(obs_values) > 1e-12 and np.std(residuals) > 1e-12:
            corr = float(np.corrcoef(residuals, obs_values)[0, 1])
        else:
            corr = 0.0

        diag = TrajectoryDiagnostic(
            variable=traj.variable,
            nrmse=float(fit["nrmse"]),
            log_likelihood=float(fit["log_likelihood"]),
            early_residual_mean=early,
            mid_residual_mean=mid,
            late_residual_mean=late,
            peak_residual=peak_residual,
            residual_obs_correlation=corr,
        )
        diagnostics.append(diag)
        nrmse_values.append(diag.nrmse)
        ll_values.append(diag.log_likelihood)
        n_points += len(obs_values)

    mean_nrmse = float(np.mean(nrmse_values)) if nrmse_values else float("inf")
    mean_ll_per_point = float(np.sum(ll_values) / max(1, n_points))

    hint = _build_hint(model, diagnostics)
    report = _diagnostics_to_report(diagnostics, hint)

    if mean_nrmse <= error_threshold:
        updated_model = model
    else:
        context: Dict[str, Any] = {
            "mean_nrmse": mean_nrmse,
            "mean_log_likelihood_per_point": mean_ll_per_point,
            "discrepancy_report": report,
            "structural_claims": [s.text for s in evidence.structural_claims],
            "parameter_estimates": evidence.parameter_map(),
        }
        updated_model = llm.propose_update(
            current_model=model,
            discrepancy_hint=hint,
            context=context,
        )

    confidence = confidence_score(mean_nrmse=mean_nrmse, mean_log_likelihood_per_point=mean_ll_per_point)

    return RefinementResult(
        updated_model=updated_model,
        discrepancy_report=report,
        mean_nrmse=mean_nrmse,
        mean_log_likelihood_per_point=mean_ll_per_point,
        confidence=confidence,
        diagnostics=diagnostics,
    )
