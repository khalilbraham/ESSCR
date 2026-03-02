from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .compiler import CompiledModel, compile_model
from .dsl import ModelSpec
from .evidence import EvidenceManifest
from .llm import DSLUpdateLLM
from .reasoner import RefinementResult, refine
from .simulation import SimulationResult, simulate


@dataclass
class IterationRecord:
    iteration: int
    model: ModelSpec
    compiled: CompiledModel
    simulation: SimulationResult
    refinement: RefinementResult


@dataclass
class PipelineResult:
    final_model: ModelSpec
    final_compiled: CompiledModel
    final_simulation: SimulationResult
    history: List[IterationRecord]

    @property
    def final_confidence(self) -> float:
        if not self.history:
            return 0.0
        return self.history[-1].refinement.confidence


class AbductiveSynthesisPipeline:
    def __init__(
        self,
        llm: DSLUpdateLLM,
        max_iterations: int = 3,
        error_threshold: float = 0.12,
        strict_iterations: bool = False,
    ) -> None:
        self.llm = llm
        self.max_iterations = max_iterations
        self.error_threshold = error_threshold
        self.strict_iterations = strict_iterations

    def run(self, initial_model: ModelSpec, evidence: EvidenceManifest, t_eval: np.ndarray) -> PipelineResult:
        current_model = initial_model
        history: List[IterationRecord] = []

        for iteration in range(1, self.max_iterations + 1):
            compiled = compile_model(current_model)
            simulation = simulate(compiled, t_eval=t_eval)

            refinement = refine(
                model=current_model,
                compiled=compiled,
                sim=simulation,
                evidence=evidence,
                llm=self.llm,
                error_threshold=self.error_threshold,
            )

            history.append(
                IterationRecord(
                    iteration=iteration,
                    model=current_model,
                    compiled=compiled,
                    simulation=simulation,
                    refinement=refinement,
                )
            )

            if not self.strict_iterations:
                if refinement.mean_nrmse <= self.error_threshold:
                    current_model = refinement.updated_model
                    break

                if refinement.updated_model.model_dump() == current_model.model_dump():
                    break

            current_model = refinement.updated_model

        final_compiled = compile_model(current_model)
        final_simulation = simulate(final_compiled, t_eval=t_eval)

        return PipelineResult(
            final_model=current_model,
            final_compiled=final_compiled,
            final_simulation=final_simulation,
            history=history,
        )
