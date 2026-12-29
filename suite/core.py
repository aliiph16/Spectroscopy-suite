"""Shared contracts: structures, tasks, spectra, plugins."""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Protocol
import numpy as np


class Tier(int, Enum):
    FAST = 1
    LOCAL_DFT = 2
    HPC = 3


@dataclass(frozen=True)
class Species:
    """One structure in one electronic state. Same input for every technique."""
    label: str
    symbols: tuple[str, ...]
    coords: tuple[tuple[float, float, float], ...]      # angstrom
    charge: int = 0
    multiplicity: int = 1
    cell: tuple[tuple[float, float, float], ...] | None = None   # None = molecule
    smiles: str | None = None
    probe: tuple[int, ...] | None = None                # atoms that count (central unit)


@dataclass(frozen=True)
class SampleState:
    """A film: pristine, exposed or baked. Weights are per repeat unit."""
    name: str
    members: tuple[tuple[Species, float], ...]


@dataclass(frozen=True)
class Task:
    """One command on one machine. Knows nothing about where it runs."""
    name: str
    argv: tuple[str, ...]
    files: dict[str, str]                # inputs, relative name -> text
    outputs: tuple[str, ...]             # must exist for the task to count as done
    engine: str                          # "orca-6.1", "pyscf-2.x" ... part of the key
    cores: int = 1
    mem_gb: int = 4
    hours: float = 1.0
    after: tuple[str, ...] = ()          # names of tasks this one needs

    @property
    def key(self) -> str:                # same physics -> same key -> cache hit
        body = [self.engine, self.argv, sorted(self.files.items())]
        return hashlib.sha256(json.dumps(body).encode()).hexdigest()[:16]


@dataclass
class Sticks:
    """Raw physics, before broadening. This is what gets stored."""
    technique: str                       # "xps.C1s", "ir", "nexafs.O_K", "epr"
    x: list[float]
    intensity: list[float]
    x_unit: str                          # eV, cm-1, ppm, nm, mT
    assignment: list[str]
    expected: int                        # how many sites or modes were asked for
    tensors: dict[str, Any] = field(default_factory=dict)       # g, A, shielding ...
    provenance: dict[str, Any] = field(default_factory=dict)    # method, basis, task keys

    @property
    def status(self) -> str:
        n = len(self.x)
        return "failed" if n == 0 else "partial" if n < self.expected else "complete"


@dataclass(frozen=True)
class Render:
    grid: tuple[float, float, int]       # start, stop, points
    fwhm_g: float
    fwhm_l: float = 0.0
    shift: float = 0.0                   # from a versioned Calibration, never typed in
    scale: float = 1.0
    calibration_id: str = "none"


@dataclass
class Spectrum:
    technique: str
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    status: str
    meta: dict[str, Any]


class Plugin(Protocol):
    technique: str
    def tiers(self) -> dict[Tier, str]: ...                     # tier -> method label
    def supports(self, sp: Species, tier: Tier) -> str | None: ...   # None = ok, else reason
    def plan(self, sp: Species, tier: Tier) -> list[Task]: ...
    def parse(self, sp: Species, tier: Tier, outputs: dict[str, dict[str, str]]) -> Sticks: ...


REGISTRY: dict[str, Plugin] = {}

def register(plugin: Plugin) -> None:
    REGISTRY[plugin.technique] = plugin


def render(s: Sticks, r: Render) -> Spectrum:
    """Pseudo-Voigt broadening. Cheap, so sliders never trigger new DFT."""
    x = np.linspace(*r.grid)
    w = max(r.fwhm_g + r.fwhm_l, 1e-9)
    eta = r.fwhm_l / w
    y = np.zeros_like(x)
    for x0, a in zip(s.x, s.intensity):
        d = (x - (x0 * r.scale + r.shift)) / (w / 2)
        gauss = np.sqrt(np.log(2) / np.pi) / (w / 2) * np.exp(-np.log(2) * d**2)
        lorentz = 1 / (np.pi * (w / 2) * (1 + d**2))
        y += a * ((1 - eta) * gauss + eta * lorentz)
    return Spectrum(s.technique, x, y, s.x_unit, "arb.", s.status,
                    {**s.provenance, "render": asdict(r)})


def combine(state: SampleState, spectra: dict[str, Spectrum]) -> Spectrum:
    """Weighted sum over the species in a film. Refuses incomplete members."""
    parts = [(spectra[sp.label], w) for sp, w in state.members]
    bad = [p.meta.get("label", "?") for p, _ in parts if p.status != "complete"]
    if bad:
        raise ValueError(f"{state.name}: incomplete spectra for {bad}")
    first = parts[0][0]
    y = sum(w * p.y for p, w in parts)
    return Spectrum(first.technique, first.x, y, first.x_unit, first.y_unit,
                    "complete", {"label": state.name})


def difference(after: Spectrum, before: Spectrum) -> Spectrum:
    if after.technique != before.technique or not np.array_equal(after.x, before.x):
        raise ValueError("difference needs the same technique on the same grid")
    return Spectrum(after.technique, after.x, after.y - before.y, after.x_unit,
                    after.y_unit, "complete", {"label": "difference"})
