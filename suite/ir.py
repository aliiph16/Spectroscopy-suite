"""IR with GFN2-xTB. The code in suite/vendor is an unchanged copy of the FTIR and XPS predictors."""
from __future__ import annotations
import os, sys
import numpy as np
from .core import Species, Sticks

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))


def _own_xtb() -> str | None:
    """xTB from the installed version of the app, or from the FTIR predictor folder next to this one."""
    ftir = os.environ.get("FTIR_PREDICTOR_DIR") or os.path.join(os.path.dirname(os.path.dirname(HERE)), "FTIR predictor")
    exe = "xtb.exe" if os.name == "nt" else "xtb"
    for d in (os.path.join(sys.prefix, "Library", "bin"), os.path.join(sys.prefix, "bin"), os.path.join(ftir, "xtb", "bin"),
              os.path.join(ftir, "xtb-dist", "bin"), os.path.join(ftir, "xtb")):
        if os.path.isfile(os.path.join(d, exe)): return os.path.join(d, exe)
    return None


if not os.environ.get("XTB_EXE") and _own_xtb(): os.environ["XTB_EXE"] = _own_xtb()
from ftir_predictor import engines, spectrum                      # noqa: E402
from ftir_predictor.structure import Structure                    # noqa: E402

METHOD = "GFN2-xTB"
SOFT = 75.0        # cm-1, free methyl and phenyl rotors


def ready() -> str | None:
    return None if engines.find_exe("xtb") else "xTB is missing. Install the app with the installer, which brings it along (see the README)."


def supports(sp: Species) -> str | None:
    heavy = sorted({s for s in sp.symbols if engines_z(s) > 86})
    if heavy:
        return f"GFN2-xTB has no parameters for {', '.join(heavy)}"
    return None


def engines_z(symbol: str) -> int:
    from rdkit import Chem
    return Chem.GetPeriodicTable().GetAtomicNumber(symbol)


def run(sp: Species, results_dir: str, threads: int | None = None, timeout: float | None = None) -> Sticks:
    s = Structure(list(sp.symbols), np.array(sp.coords), sp.charge, sp.multiplicity, sp.label, sp.smiles or "")
    threads = threads or int(os.environ.get("SUITE_THREADS") or 0) or None
    r, hit = engines.cached_run(s, "xtb", METHOD, cache_dir=results_dir, threads=threads, timeout=timeout)
    n = len(r.symbols)
    labels = spectrum.assign_modes(r.symbols, r.coords, r.modes) if len(r.modes) == len(r.freqs) else [""] * len(r.freqs)
    real = r.freqs > 0                                            # imaginary modes are not IR bands
    soft = int(((r.freqs <= 0) & (r.freqs > -SOFT)).sum())        # floppy torsions on a flat surface, harmless above 400
    note = f"{soft} very soft torsion(s) did not settle. Bands above 400 cm-1 are not affected." if soft else ""
    return Sticks("ir", r.freqs[real].tolist(), r.intens[real].tolist(), "cm-1",
                  [l for l, k in zip(labels, real) if k], expected=3 * n - 6 - soft,
                  provenance={"label": sp.label, "method": r.method, "seconds": r.seconds, "cached": hit,
                              "atoms": n, "warnings": list(r.warnings), "note": note})


def absorptivity(s: Sticks, scale: float, fwhm: float, lo: float, hi: float, units: int = 1):
    """Decadic molar absorptivity per repeat unit, L mol-1 cm-1."""
    x, y = spectrum.molar_absorptivity(np.array(s.x), np.array(s.intensity), scale, fwhm, "Lorentzian", lo, hi)
    return x, y / units
