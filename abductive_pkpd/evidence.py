from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field


class StructuralClaim(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.7)
    source_excerpt: str = ""


class ParameterEstimate(BaseModel):
    name: str
    value: float
    unit: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.7)
    source_excerpt: str = ""


class DynamicTrajectory(BaseModel):
    variable: str
    times: List[float]
    values: List[float]
    source_figure: str = "simulated"
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)


class EvidenceManifest(BaseModel):
    paper_id: str
    title: str
    authors: List[str]
    structural_claims: List[StructuralClaim] = Field(default_factory=list)
    parameter_estimates: List[ParameterEstimate] = Field(default_factory=list)
    dynamic_trajectories: List[DynamicTrajectory] = Field(default_factory=list)
    extraction_notes: List[str] = Field(default_factory=list)

    def parameter_map(self) -> dict[str, float]:
        return {p.name: p.value for p in self.parameter_estimates}


class MultiModalEvidenceAuditor:
    """Extract coarse-grained evidence atoms from scientific PDFs.

    Figure digitization is intentionally modular: this class expects the caller to
    provide digitized points when available.
    """

    STRUCTURAL_PATTERNS = [
        re.compile(r"\b(one|two|three)-compartment\b", re.IGNORECASE),
        re.compile(r"\bTMDD\b", re.IGNORECASE),
        re.compile(r"\btarget-mediated\b", re.IGNORECASE),
        re.compile(r"\bnonlinear elimination\b", re.IGNORECASE),
    ]

    PARAM_PATTERN = re.compile(
        r"\b([A-Za-z][A-Za-z0-9_]{0,20})\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z%/0-9^\-]+)?"
    )

    def extract_from_pdf(
        self,
        pdf_path: str | Path,
        paper_id: str,
        title: str,
        authors: List[str],
    ) -> EvidenceManifest:
        text = self._extract_text_from_pdf(Path(pdf_path))

        structural_claims: List[StructuralClaim] = []
        for pattern in self.STRUCTURAL_PATTERNS:
            for match in pattern.finditer(text):
                excerpt = self._window(text, match.start(), match.end())
                structural_claims.append(
                    StructuralClaim(text=match.group(0), source_excerpt=excerpt)
                )

        parameter_estimates: List[ParameterEstimate] = []
        for match in self.PARAM_PATTERN.finditer(text):
            name, value_str, unit = match.groups()
            parameter_estimates.append(
                ParameterEstimate(
                    name=name,
                    value=float(value_str),
                    unit=unit,
                    source_excerpt=self._window(text, match.start(), match.end()),
                )
            )

        notes = [
            "Dynamic trajectories should be injected from digitized figure data.",
            "Regex extraction is only a baseline; optional LLM post-processing can improve precision.",
        ]

        return EvidenceManifest(
            paper_id=paper_id,
            title=title,
            authors=authors,
            structural_claims=structural_claims,
            parameter_estimates=parameter_estimates,
            extraction_notes=notes,
        )

    @staticmethod
    def attach_digitized_trajectory(
        manifest: EvidenceManifest,
        variable: str,
        times: List[float],
        values: List[float],
        source_figure: str,
        confidence: float = 0.8,
    ) -> None:
        if len(times) != len(values):
            raise ValueError("times and values must have equal length")
        manifest.dynamic_trajectories.append(
            DynamicTrajectory(
                variable=variable,
                times=times,
                values=values,
                source_figure=source_figure,
                confidence=confidence,
            )
        )

    @staticmethod
    def _extract_text_from_pdf(pdf_path: Path) -> str:
        try:
            from pypdf import PdfReader
        except Exception:
            return ""

        if not pdf_path.exists():
            return ""

        reader = PdfReader(str(pdf_path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)

    @staticmethod
    def _window(text: str, start: int, end: int, width: int = 80) -> str:
        s = max(0, start - width)
        e = min(len(text), end + width)
        return text[s:e].replace("\n", " ")
