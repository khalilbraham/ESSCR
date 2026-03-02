from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import List, Sequence

import numpy as np

from abductive_pkpd.compiler import compile_model
from abductive_pkpd.dsl import Compartment, DoseEvent, Flow, FlowKind, ModelSpec
from abductive_pkpd.evidence import (
    EvidenceManifest,
    MultiModalEvidenceAuditor,
    ParameterEstimate,
    StructuralClaim,
)
from abductive_pkpd.llm import HeuristicAbductiveLLM
from abductive_pkpd.paper_source import download_pdf, find_papers_by_author
from abductive_pkpd.pipeline import AbductiveSynthesisPipeline
from abductive_pkpd.plotting import plot_fit
from abductive_pkpd.simulation import simulate


def slugify(value: str) -> str:
    lowered = value.strip().lower()
    lowered = re.sub(r"[^a-z0-9]+", "_", lowered)
    lowered = re.sub(r"_+", "_", lowered)
    return lowered.strip("_") or "item"


def build_ground_truth_model() -> ModelSpec:
    return ModelSpec(
        name="holford_style_ground_truth",
        compartments=[
            Compartment(name="central", volume=12.0, initial_amount=0.0),
            Compartment(name="peripheral", volume=35.0, initial_amount=0.0),
        ],
        flows=[
            Flow(
                name="elim",
                kind=FlowKind.FIRST_ORDER,
                source="central",
                target=None,
                rate_constant=0.18,
            ),
            Flow(
                name="q12",
                kind=FlowKind.FIRST_ORDER,
                source="central",
                target="peripheral",
                rate_constant=0.45,
            ),
            Flow(
                name="q21",
                kind=FlowKind.FIRST_ORDER,
                source="peripheral",
                target="central",
                rate_constant=0.22,
            ),
        ],
        doses=[DoseEvent(compartment="central", amount=100.0, time=0.0)],
        residual_error_sd=0.12,
        metadata={"author_anchor": "Nick Holford"},
    )


def build_initial_model() -> ModelSpec:
    return ModelSpec(
        name="initial_misspecified_model",
        compartments=[Compartment(name="central", volume=11.0, initial_amount=0.0)],
        flows=[
            Flow(
                name="elim",
                kind=FlowKind.FIRST_ORDER,
                source="central",
                target=None,
                rate_constant=0.42,
            )
        ],
        doses=[DoseEvent(compartment="central", amount=90.0, time=0.0)],
        residual_error_sd=0.12,
    )


def make_digitized_target() -> tuple[np.ndarray, np.ndarray]:
    gt = build_ground_truth_model()
    compiled = compile_model(gt)

    dense_times = np.linspace(0.0, 24.0, 241)
    sim = simulate(compiled, dense_times)

    sample_times = np.array([0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 24], dtype=float)
    clean = np.interp(sample_times, sim.times, sim.concentration(compiled, "central"))

    distortion = np.array([1.03, 0.98, 1.02, 0.95, 1.01, 0.99, 1.04, 0.97, 1.01, 0.96])
    noisy = np.maximum(clean * distortion, 1e-6)
    return sample_times, noisy


def build_proxy_manifest(obs_times: np.ndarray, obs_values: np.ndarray, author: str) -> EvidenceManifest:
    manifest = EvidenceManifest(
        paper_id=f"{slugify(author)}_proxy",
        title=f"{author} PKPD proxy exemplar",
        authors=[author],
        structural_claims=[
            StructuralClaim(text="two-compartment model", confidence=0.95),
            StructuralClaim(text="first-order elimination", confidence=0.90),
        ],
        parameter_estimates=[
            ParameterEstimate(name="CL", value=2.16, unit="L/h", confidence=0.8),
            ParameterEstimate(name="Vc", value=12.0, unit="L", confidence=0.8),
            ParameterEstimate(name="k12", value=0.45, unit="1/h", confidence=0.75),
            ParameterEstimate(name="k21", value=0.22, unit="1/h", confidence=0.75),
        ],
    )

    MultiModalEvidenceAuditor.attach_digitized_trajectory(
        manifest,
        variable="central_concentration",
        times=obs_times.tolist(),
        values=obs_values.tolist(),
        source_figure="Figure 3 (digitized proxy)",
        confidence=0.9,
    )
    return manifest


def attach_proxy_trajectory(manifest: EvidenceManifest) -> None:
    obs_times, obs_values = make_digitized_target()
    MultiModalEvidenceAuditor.attach_digitized_trajectory(
        manifest,
        variable="central_concentration",
        times=obs_times.tolist(),
        values=obs_values.tolist(),
        source_figure="proxy_digitized_curve",
        confidence=0.4,
    )


def build_manifest_from_pdf(
    pdf_path: Path,
    author: str,
    trajectory_mode: str,
) -> EvidenceManifest:
    auditor = MultiModalEvidenceAuditor()
    manifest = auditor.extract_from_pdf(
        pdf_path=pdf_path,
        paper_id=f"{slugify(author)}_{slugify(pdf_path.stem)}",
        title=pdf_path.stem.replace("_", " "),
        authors=[author],
    )

    if trajectory_mode == "proxy_all":
        attach_proxy_trajectory(manifest)
    elif trajectory_mode == "proxy_if_missing" and not manifest.dynamic_trajectories:
        attach_proxy_trajectory(manifest)

    return manifest


def infer_t_eval(manifest: EvidenceManifest) -> np.ndarray:
    max_time = 24.0
    for traj in manifest.dynamic_trajectories:
        if traj.times:
            max_time = max(max_time, float(max(traj.times)))
    num_points = int(max(241, max_time * 10 + 1))
    return np.linspace(0.0, max_time, num_points)


def render_rhs_python(model: ModelSpec) -> str:
    lines: List[str] = []
    comp_names = [c.name for c in model.compartments]
    lines.append("def rhs(t, y):")
    lines.append(f"    # State order: {', '.join(comp_names)}")

    for i, c in enumerate(comp_names):
        lines.append(f"    A_{c} = y[{i}]")
    lines.append("")

    for c in comp_names:
        lines.append(f"    dA_{c} = 0.0")
    lines.append("")

    for f in model.flows:
        if f.kind == FlowKind.FIRST_ORDER:
            rate_expr = f"{f.rate_constant:.6f} * A_{f.source}"
        elif f.kind == FlowKind.MICHAELIS_MENTEN:
            rate_expr = f"{f.vmax:.6f} * A_{f.source} / ({f.km:.6f} + A_{f.source} + 1e-12)"
        elif f.kind == FlowKind.TRANSIT:
            k_tr = (f.n_transit + 1.0) / f.mtt
            rate_expr = f"{k_tr:.6f} * A_{f.source}"
        else:
            continue

        rate_name = f"r_{f.name}"
        lines.append(f"    {rate_name} = {rate_expr}")
        lines.append(f"    dA_{f.source} -= {rate_name}")
        if f.target is not None:
            lines.append(f"    dA_{f.target} += {rate_name}")

    lines.append("")
    state_out = ", ".join([f"dA_{c}" for c in comp_names])
    lines.append(f"    return np.array([{state_out}], dtype=float)")

    return "\n".join(lines)


def maybe_download_classic_paper(author: str, out_dir: Path, explicit_pdf_url: str | None) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)

    papers = find_papers_by_author(author)
    if not papers:
        return f"No cataloged papers found for author={author}."

    candidate = papers[0]
    url = explicit_pdf_url or candidate.pdf_url
    if not url:
        return (
            f"Catalog match: '{candidate.title}' ({candidate.year}, DOI {candidate.doi}). "
            "No direct open PDF URL in catalog; skipped download."
        )

    try:
        path = download_pdf(url=url, output_dir=out_dir, filename="classic_pk_paper.pdf")
        return f"Downloaded paper to {path}"
    except Exception as exc:
        return f"Paper download failed ({type(exc).__name__}: {exc}). Continuing with proxy evidence."


def write_report(
    result,
    manifest: EvidenceManifest,
    source_note: str,
    report_path: Path,
    figure_path: Path,
    final_model_path: Path,
) -> None:
    lines = []
    lines.append("# Abductive Scientific Model Extraction Report")
    lines.append("")
    lines.append("## Source & Evidence")
    lines.append(f"- Paper anchor: {manifest.title} ({', '.join(manifest.authors)})")
    lines.append(f"- Source: {source_note}")
    lines.append(f"- Structural claims extracted: {len(manifest.structural_claims)}")
    lines.append(f"- Parameter estimates extracted: {len(manifest.parameter_estimates)}")
    lines.append(f"- Dynamic trajectories: {len(manifest.dynamic_trajectories)}")
    lines.append("")

    lines.append("## Iterative Refinement (3 passes)")
    for rec in result.history:
        lines.append(
            f"- Iter {rec.iteration}: NRMSE={rec.refinement.mean_nrmse:.4f}, "
            f"confidence={rec.refinement.confidence:.4f}"
        )
        lines.append(f"  - Hint: {rec.refinement.discrepancy_report.splitlines()[-1]}")

    lines.append("")
    lines.append("## Final Confidence")
    lines.append(f"- Confidence Score: {result.final_confidence:.4f}")
    lines.append("")

    lines.append("## Final Executable ODE (Python)")
    lines.append("```python")
    lines.append("import numpy as np")
    lines.append(render_rhs_python(result.final_model))
    lines.append("```")
    lines.append("")

    lines.append("## Artifacts")
    lines.append(f"- Final model JSON: {final_model_path}")
    lines.append(f"- Fit figure: {figure_path}")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline_for_manifest(
    manifest: EvidenceManifest,
    out_dir: Path,
    source_note: str,
) -> dict[str, str | float | int]:
    out_dir.mkdir(parents=True, exist_ok=True)

    initial_model = build_initial_model()
    llm = HeuristicAbductiveLLM()

    t_eval = infer_t_eval(manifest)
    pipeline = AbductiveSynthesisPipeline(
        llm=llm,
        max_iterations=3,
        error_threshold=0.08,
        strict_iterations=True,
    )

    result = pipeline.run(initial_model=initial_model, evidence=manifest, t_eval=t_eval)

    final_model_path = out_dir / "final_model.json"
    final_model_path.write_text(json.dumps(result.final_model.model_dump(), indent=2), encoding="utf-8")

    plot_path = plot_fit(
        compiled=result.final_compiled,
        simulation=result.final_simulation,
        evidence=manifest,
        out_path=out_dir / "final_fit.png",
    )

    report_path = out_dir / "internal_consistency_report.md"
    write_report(
        result=result,
        manifest=manifest,
        source_note=source_note,
        report_path=report_path,
        figure_path=plot_path,
        final_model_path=final_model_path,
    )

    history_rows = []
    for rec in result.history:
        history_rows.append(
            {
                "iteration": rec.iteration,
                "mean_nrmse": rec.refinement.mean_nrmse,
                "mean_log_likelihood_per_point": rec.refinement.mean_log_likelihood_per_point,
                "confidence": rec.refinement.confidence,
                "discrepancy_report": rec.refinement.discrepancy_report,
            }
        )

    (out_dir / "history.json").write_text(json.dumps(history_rows, indent=2), encoding="utf-8")
    (out_dir / "evidence_manifest.json").write_text(
        json.dumps(manifest.model_dump(), indent=2),
        encoding="utf-8",
    )

    final_nrmse = float(result.history[-1].refinement.mean_nrmse) if result.history else float("inf")

    return {
        "report_path": str(report_path),
        "final_model_path": str(final_model_path),
        "figure_path": str(plot_path),
        "confidence": float(result.final_confidence),
        "final_nrmse": final_nrmse,
        "iterations": len(result.history),
    }


def discover_dataset_papers(dataset_root: Path, pattern: str) -> list[tuple[str, Path]]:
    records: list[tuple[str, Path]] = []
    for author_dir in sorted(dataset_root.iterdir()):
        if not author_dir.is_dir():
            continue
        author = author_dir.name
        for pdf_path in sorted(author_dir.rglob(pattern)):
            if pdf_path.is_file() and pdf_path.suffix.lower() == ".pdf":
                records.append((author, pdf_path))
    return records


def write_batch_summary(summary_rows: Sequence[dict[str, str | float | int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "author",
        "paper",
        "status",
        "confidence",
        "final_nrmse",
        "iterations",
        "report_path",
        "final_model_path",
        "figure_path",
        "error",
    ]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def run_dataset_mode(dataset_root: Path, out_dir: Path, pattern: str, trajectory_mode: str) -> None:
    if not dataset_root.exists() or not dataset_root.is_dir():
        raise ValueError(f"Invalid dataset root: {dataset_root}")

    records = discover_dataset_papers(dataset_root=dataset_root, pattern=pattern)
    if not records:
        raise ValueError(
            f"No PDF files found under {dataset_root} using pattern '{pattern}' in author subfolders."
        )

    summary_rows: list[dict[str, str | float | int]] = []

    for author, pdf_path in records:
        author_slug = slugify(author)
        paper_slug = slugify(pdf_path.stem)
        paper_out = out_dir / "batch" / author_slug / paper_slug

        try:
            manifest = build_manifest_from_pdf(
                pdf_path=pdf_path,
                author=author,
                trajectory_mode=trajectory_mode,
            )
            run_info = run_pipeline_for_manifest(
                manifest=manifest,
                out_dir=paper_out,
                source_note=str(pdf_path),
            )

            summary_rows.append(
                {
                    "author": author,
                    "paper": str(pdf_path),
                    "status": "ok",
                    "confidence": run_info["confidence"],
                    "final_nrmse": run_info["final_nrmse"],
                    "iterations": run_info["iterations"],
                    "report_path": run_info["report_path"],
                    "final_model_path": run_info["final_model_path"],
                    "figure_path": run_info["figure_path"],
                    "error": "",
                }
            )
            print(f"[ok] {author} :: {pdf_path.name}")
        except Exception as exc:
            summary_rows.append(
                {
                    "author": author,
                    "paper": str(pdf_path),
                    "status": "error",
                    "confidence": 0.0,
                    "final_nrmse": float("inf"),
                    "iterations": 0,
                    "report_path": "",
                    "final_model_path": "",
                    "figure_path": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"[error] {author} :: {pdf_path.name} :: {type(exc).__name__}: {exc}")

    summary_csv = out_dir / "batch_summary.csv"
    write_batch_summary(summary_rows=summary_rows, out_path=summary_csv)
    (out_dir / "batch_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    n_ok = sum(1 for r in summary_rows if r["status"] == "ok")
    print("Batch run complete.")
    print(f"Processed: {len(summary_rows)} PDFs")
    print(f"Successful: {n_ok}")
    print(f"Failed: {len(summary_rows) - n_ok}")
    print(f"Summary: {summary_csv}")


def run_single_mode(author: str, paper_url: str | None, out_dir: Path, trajectory_mode: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    download_note = maybe_download_classic_paper(
        author=author,
        out_dir=out_dir / "papers",
        explicit_pdf_url=paper_url,
    )

    paper_path = out_dir / "papers" / "classic_pk_paper.pdf"
    if paper_path.exists():
        manifest = build_manifest_from_pdf(
            pdf_path=paper_path,
            author=author,
            trajectory_mode=trajectory_mode,
        )
    else:
        obs_times, obs_values = make_digitized_target()
        manifest = build_proxy_manifest(obs_times=obs_times, obs_values=obs_values, author=author)

    run_info = run_pipeline_for_manifest(
        manifest=manifest,
        out_dir=out_dir,
        source_note=download_note,
    )

    print("Abductive loop complete.")
    print(f"Report: {run_info['report_path']}")
    print(f"Final model: {run_info['final_model_path']}")
    print(f"Figure: {run_info['figure_path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run abductive PKPD model extraction.")
    parser.add_argument("--author", default="Nick Holford")
    parser.add_argument("--paper-url", default=None)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--pattern", default="*.pdf")
    parser.add_argument("--trajectory-mode", choices=["proxy_if_missing", "proxy_all", "none"], default="proxy_if_missing")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if args.dataset_root:
        run_dataset_mode(
            dataset_root=Path(args.dataset_root),
            out_dir=out_dir,
            pattern=args.pattern,
            trajectory_mode=args.trajectory_mode,
        )
    else:
        run_single_mode(
            author=args.author,
            paper_url=args.paper_url,
            out_dir=out_dir,
            trajectory_mode=args.trajectory_mode,
        )


if __name__ == "__main__":
    main()
