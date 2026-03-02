from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class PaperRecord:
    author: str
    title: str
    year: int
    doi: str
    pdf_url: Optional[str] = None


CLASSIC_PAPER_CATALOG: List[PaperRecord] = [
    PaperRecord(
        author="Nick Holford",
        title="Understanding the dose-effect relationship: clinical application of pharmacokinetic-pharmacodynamic models",
        year=1981,
        doi="10.1097/00000542-198110000-00016",
        pdf_url=None,
    ),
    PaperRecord(
        author="Mats Karlsson",
        title="NONMEM-based population pharmacokinetic modeling in complex designs",
        year=1995,
        doi="10.1002/jps.2600841115",
        pdf_url=None,
    ),
    PaperRecord(
        author="Donald Mager",
        title="General pharmacokinetic model for drugs exhibiting target-mediated drug disposition",
        year=2001,
        doi="10.1007/PL00001066",
        pdf_url=None,
    ),
    PaperRecord(
        author="Meindert Danhof",
        title="Mechanism-based pharmacokinetic-pharmacodynamic modeling",
        year=2007,
        doi="10.1124/pr.106.000116",
        pdf_url=None,
    ),
    PaperRecord(
        author="Lewis Sheiner",
        title="The population approach to pharmacokinetic data analysis",
        year=1972,
        doi="10.1002/jps.2600611102",
        pdf_url=None,
    ),
]


def find_papers_by_author(author: str) -> List[PaperRecord]:
    author_l = author.lower()
    return [p for p in CLASSIC_PAPER_CATALOG if author_l in p.author.lower()]


def download_pdf(url: str, output_dir: str | Path, filename: str | None = None) -> Path:
    """Download a PDF to `output_dir`.

    Caller handles network policy and fallbacks.
    """
    import requests

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    name = filename or "paper.pdf"
    path = output_dir / name

    with requests.get(url, timeout=30) as response:
        response.raise_for_status()
        path.write_bytes(response.content)

    return path
