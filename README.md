# Abductive PKPD Scientific Model Extraction

This project implements a closed-loop framework for abductive extraction and verification of ODE-based PKPD models from literature:

`Extract -> Synthesize (DSL) -> Simulate (ODE) -> Compare (NRMSE/LL) -> Refine`

## Core Modules

- `abductive_pkpd/evidence.py`: Multi-modal evidence atoms manifest (structural claims, parameter estimates, dynamic trajectories).
- `abductive_pkpd/dsl.py`: Rigid Kinetic DSL with pydantic validation.
- `abductive_pkpd/compiler.py`: DSL -> `solve_ivp` ODE compiler.
- `abductive_pkpd/simulation.py`: Dose-aware simulation engine.
- `abductive_pkpd/metrics.py`: NRMSE and log-likelihood.
- `abductive_pkpd/reasoner.py`: Abductive discrepancy analysis and `refine()`.
- `abductive_pkpd/llm.py`: OpenAI/Anthropic schema-constrained adapters + deterministic heuristic adapter.
- `abductive_pkpd/pipeline.py`: Iterative optimization loop.

## Run Demo

```bash
python3 scripts/run_abductive_demo.py
```

Outputs are written to `outputs/`:

- `internal_consistency_report.md`
- `final_model.json`
- `history.json`
- `final_fit.png`

## Run On Author-Organized Dataset

Expected structure:

```text
<dataset_root>/
  Nick Holford/
    paper_1.pdf
    paper_2.pdf
  Mats Karlsson/
    article_a.pdf
  Donald Mager/
    tmdd_classic.pdf
```

Run:

```bash
python3 scripts/run_abductive_demo.py \
  --dataset-root /path/to/dataset_root \
  --out-dir outputs
```

Batch outputs:

- `outputs/batch/<author_slug>/<paper_slug>/internal_consistency_report.md`
- `outputs/batch/<author_slug>/<paper_slug>/final_model.json`
- `outputs/batch/<author_slug>/<paper_slug>/history.json`
- `outputs/batch/<author_slug>/<paper_slug>/evidence_manifest.json`
- `outputs/batch_summary.csv`
- `outputs/batch_summary.json`

Useful flags:

- `--trajectory-mode proxy_if_missing` (default): injects proxy digitized curve only if missing.
- `--trajectory-mode none`: no proxy curve injection.
- `--pattern "*.pdf"`: glob pattern for files discovered under each author folder.

## Notes

- Demo uses a Holford-style proxy dataset (digitized vector simulation) for deterministic offline execution.
- Optional paper download can be passed via `--paper-url`.
- For LLM-driven refinement, replace `HeuristicAbductiveLLM` with `OpenAIJSONSchemaLLM` or `AnthropicJSONLLM` and set API keys.
