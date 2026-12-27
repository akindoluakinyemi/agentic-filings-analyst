"""Check an answer against the evidence it cites, without another model call.

Two rules, both mechanical so they're fast, free and explainable:

1. Citations must exist. An answer marked found must cite at least one id,
   and every id it cites must be something a tool actually returned.
2. Every figure must be backed. Each number in the answer has to appear in
   the cited evidence (or a cited calculation), allowing for display rounding
   ("€1.92bn" vs "1,917.0 €M") and bn/m scaling. Years and small counts
   without units are skipped.

A failure is sent back to the agent once as feedback; if the revision still
fails, the answer is returned flagged as unverified rather than hidden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .tools import EvidenceRegistry

CITE = re.compile(r"\[((?:[STC]\d+)(?:\s*[,;]\s*[STC]\d+)*)\]")
ID = re.compile(r"[STC]\d+")
# A number with an optional scale/percent unit right after it.
# (?!\d) stops the regex backtracking into a shorter number ("8200s" must not become 820).
ANSWER_NUM = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|\d+(?:\.\d+)?(?![\d.]))\s*"
    r"(%|bn|billion|m|million|k)?(?![a-z])",
    re.IGNORECASE,
)
# Names, not quantities: aircraft and engine models (737-8200s, MAX-10, A320, LEAP-1B),
# and decades (1980s).
IDENTIFIER = re.compile(
    r"\b\d+-\d+[A-Za-z]*\b"            # 737-8200, 737-8200s
    r"|\b[A-Za-z]+-?\d+[A-Za-z0-9-]*\b"  # MAX-10, A320s, LEAP-1B, B737
    r"|\b(?:1[89]|20)\d0s\b"             # 1980s
)
EVIDENCE_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
SCALE = {"bn": 1e9, "billion": 1e9, "m": 1e6, "million": 1e6, "k": 1e3}


@dataclass
class Figure:
    text: str
    value: float
    unit: str | None
    decimals: int


@dataclass
class Verification:
    ok: bool
    cited: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)

    def feedback(self) -> str:
        return "Your answer failed verification:\n- " + "\n- ".join(self.problems) + (
            "\nRevise it: cite the ids that contain each figure, use `calculate` for any "
            "derived number, or remove figures you cannot support."
        )


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def figures_in(answer: str) -> list[Figure]:
    """Numbers in the answer that should be backed by evidence."""
    text = CITE.sub(" ", answer)
    text = re.sub(r"\bFY\s?'?\d{2,4}\b", " ", text, flags=re.IGNORECASE)  # FY24, FY2024
    text = re.sub(r"\bpp?\.\s?\d+(?:-\d+)?", " ", text)                    # page refs
    text = IDENTIFIER.sub(" ", text)
    out = []
    for m in ANSWER_NUM.finditer(text):
        raw, unit = m.group(1), (m.group(2) or "").lower() or None
        value = _num(raw)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        is_year = unit is None and decimals == 0 and 1990 <= value <= 2100 and "," not in raw
        small_count = unit is None and decimals == 0 and value < 10
        if is_year or small_count:
            continue
        out.append(Figure(m.group(0).strip(), value, unit, decimals))
    return out


def _evidence_numbers(texts: list[str]) -> list[float]:
    return [abs(_num(n)) for t in texts for n in EVIDENCE_NUM.findall(t)]


def is_supported(fig: Figure, evidence_values: list[float]) -> bool:
    """True if the figure matches an evidence number, allowing for rounding and scale.

    The answer may round ("25%" for 24.8) and may rescale ("€1.92bn" for 1,917.0 in a
    €M table). Each candidate reading of the figure is compared within half a unit of
    its last shown digit, or 0.1%, whichever is larger.
    """
    v = abs(fig.value)
    half_ulp = 0.5 * 10 ** (-fig.decimals)
    candidates = [(v, half_ulp)]
    if fig.unit in SCALE:
        # Express the figure in the other common reporting scales (units, k, m, bn).
        for target in (1.0, 1e3, 1e6, 1e9):
            factor = SCALE[fig.unit] / target
            candidates.append((v * factor, half_ulp * factor))
    for c, tol in candidates:
        tol = max(tol, abs(c) * 1e-3)
        if any(abs(e - c) <= tol for e in evidence_values):
            return True
    return False


def verify(answer: str, found: bool, registry: EvidenceRegistry) -> Verification:
    cited = list(dict.fromkeys(ID.findall(" ".join(CITE.findall(answer)))))
    problems: list[str] = []

    unknown = [c for c in cited if c not in registry.items]
    if unknown:
        problems.append(f"cites ids that no tool returned: {', '.join(unknown)}")
    if found and not cited:
        problems.append("marked as found but cites no evidence ids")

    known = [registry.items[c].text for c in cited if c in registry.items]
    values = _evidence_numbers(known)
    unsupported = [f.text for f in figures_in(answer) if not is_supported(f, values)]
    if unsupported:
        problems.append(
            "figures not found in the cited evidence: " + ", ".join(unsupported)
        )

    return Verification(ok=not problems, cited=cited, problems=problems, unsupported=unsupported)
