"""One finished calculation + display settings -> a curve, sticks and a table."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from . import ir, physics as P, sites, states
from ftir_predictor.spectrum import assign_modes

HA = P.HA
# Calculated with the same method on reference molecules (tests/make_references.py), so they are not fitted to resists.
REF = json.loads((Path(__file__).parent / "references.json").read_text())


@dataclass
class Curve:
    x: np.ndarray
    y: np.ndarray
    sticks: list = field(default_factory=list)          # (x, height)
    rows: list = field(default_factory=list)
    columns: tuple = ()
    note: str = ""
    extra: dict = field(default_factory=dict)


def scale(c) -> float: return 1.0 if c.method.where == "xtb" else 0.965


def composition(sp) -> tuple[str, float, int]:
    """Formula, molar mass and valence electrons of the model."""
    m = sites.full_mol(sp); t = Chem.GetPeriodicTable()
    mass = sum(t.GetAtomicWeight(s) for s in sp.symbols)
    counts = {s: sp.symbols.count(s) for s in sorted(set(sp.symbols))}
    return "".join(f"{s}{n}" for s, n in counts.items()), mass, sum(t.GetNOuterElecs(s) for s in sp.symbols) - sp.charge


def _modes(c):
    if c.result.get("assignment"): return c.result["assignment"]
    r = c.result
    try: return assign_modes(list(c.sp.symbols), np.array(r["coords"]), np.array(r["modes"]))
    except Exception: return [""] * len(r["freqs"])


def vibrations(c, o, raman=False) -> Curve:
    r = c.result; f = np.array(r["freqs"]); k0 = o["scale"] or scale(c)
    x = np.linspace(o["lo"], o["hi"], 4000)
    inten = P.raman_intensity(f, r["raman"], o["laser"]) if raman else np.array(r["ir"])
    k = f > 0
    if raman: y = P.lines(x, f[k] * k0, inten[k], 0, o["fwhm"])
    else:
        from .core import Sticks
        s = Sticks("ir", f[k].tolist(), inten[k].tolist(), "cm-1", [""] * int(k.sum()), int(k.sum()))
        xs, ys = ir.absorptivity(s, k0, o["fwhm"], o["lo"], o["hi"], o["units"]); y = np.interp(x, xs, ys)
    lab = _modes(c); inside = k & (f * k0 >= o["lo"]) & (f * k0 <= o["hi"]); top = inten[inside].max() if inside.any() else 1
    rows = [(round(f[i] * k0), round(inten[i] / top, 2), lab[i]) for i in np.argsort(-inten) if inside[i] and inten[i] >= 0.05 * top]
    soft, wrong = int(((f <= 0) & (f > -ir.SOFT)).sum()), int((f <= -ir.SOFT).sum())
    return Curve(x, y, [(f[i] * k0, inten[i]) for i in np.where(inside)[0]], rows, ("Wavenumber (cm\u207b\u00b9)", "Relative intensity", "Motion"),
                 f"{soft} soft torsion(s) did not settle. Bands above 400 cm\u207b\u00b9 are not affected." if soft and c.method.where != "xtb"
                 else f"{wrong} vibration(s) are imaginary (down to {f.min():.0f} cm\u207b\u00b9), so the geometry is not a true minimum. Treat this spectrum with care." if wrong else "")


def uvvis(c, o) -> Curve:
    r = c.result; e = np.array(r["energies"]) + o["shift"]; f = np.array(r["f"])
    lo, hi = o["lo"], o["hi"]; E = np.linspace(lo, hi, 2500)
    eps = P.molar_absorptivity(E, e, f, o["fwhm"])
    y = P.film_absorbance(eps, o["density"], composition(c.sp)[1]) if o["film"] else eps / o["units"]
    at = {w: float(np.interp(P.HC / w, E, y)) for w in (365, 248, 193) if lo <= P.HC / w <= hi}
    rows = [(round(P.HC / a, 1), round(a, 2), round(b, 3)) for a, b in zip(e, f) if b > 0.005 and lo <= a <= hi]
    note = f"Calculated up to {e.max():.1f} eV ({P.HC / e.max():.0f} nm)." if len(e) and e.max() < hi - 0.3 else ""
    x = P.HC / E if o["nm"] else E
    return Curve(x, y, [(P.HC / a if o["nm"] else a, b) for a, b in zip(e, f) if lo <= a <= hi], rows, ("Wavelength (nm)", "Energy (eV)", "Oscillator strength"), note, {"at": at})


def dielectric(c, o):
    r = c.result
    if not r.get("alpha"): raise ValueError("This result has no polarizability, so n and k cannot be built.")
    _, mass, ve = composition(c.sp)
    E = np.linspace(o["lo"], o["hi"], 2000)
    return E, P.dielectric(E, np.array(r["energies"]) + o["shift"], r["f"], r["alpha"], ve, mass / o["density"] / P.NA, o["fwhm"])


def nk(c, o, which) -> Curve:
    E, eps = dielectric(c, o); n, k = P.nk(eps)
    rows = [(w, round(float(np.interp(P.HC / w, E, n)), 3), round(float(np.interp(P.HC / w, E, k)), 4)) for w in (633, 365, 248, 193) if o["lo"] <= P.HC / w <= o["hi"]]
    return Curve(P.HC / E if o["nm"] else E, n if which == "n" else k, rows=rows, columns=("Wavelength (nm)", "n", "k"))


def eels(c, o) -> Curve:
    E, eps = dielectric(c, o); y = P.loss(eps)
    top = [i for i in range(1, len(y) - 1) if y[i] >= y[i - 1] and y[i] > y[i + 1] and y[i] > 0.1 * y.max()]
    return Curve(E, y, rows=[(round(float(E[i]), 1), round(float(y[i]), 2)) for i in top], columns=("Loss peak (eV)", "Im(\u22121/\u03b5)"))


def euv(c, o) -> Curve:
    formula = c.options.get("formula") or composition(c.sp)[0]; E = P.HC / np.linspace(o["hi"], o["lo"], 400)
    n, k, a = P.euv(formula, o["density"], E)
    n0, k0, a0 = (float(v[0]) for v in P.euv(formula, o["density"], [P.HC / 13.5]))
    absorbed = 1 - np.exp(-a0 * o["thickness"] / 1000)
    rows = [(formula, round(1 - n0, 4), round(k0, 4), round(a0, 2), f"{100 * absorbed:.1f}%")]
    return Curve(P.HC / E, a, rows=rows, columns=("Formula", "\u03b4 at 13.5 nm", "\u03b2 at 13.5 nm", "Absorption (1/\u00b5m)", f"Absorbed in {o['thickness']:.0f} nm"))


def xps(c, o, element) -> Curve:
    table = c.method.kind == "xpstable"; rows, x0, area = [], [], []
    ok = [s for s in c.result["sites"] if s["converged"]]
    shift = 0.0
    if not table:
        cc = [s for s in ok if s["element"] == "C"]
        ref = [s for s in cc if s["env"] in ("aromatic C", "aliphatic C", "C=C")]
        if o["align"] and cc:
            if ref: shift = 285.0 - sum(s["be"] * s["multiplicity"] for s in ref) / sum(s["multiplicity"] for s in ref)
            else: shift = 285.0 - min(s["be"] for s in cc)
    for s in ok:
        el = s["level"].split()[0] if table else s["element"]
        if el != element: continue
        if table:                                              # tables give the main line of a doublet
            d = {"S 2p": 1.18, "Cl 2p": 1.60, "Si 2p": .61, "P 2p": .86}.get(s["level"])
            ls = [(s["level"] + ("3/2" if d else ""), s["be"], 2 / 3 if d else 1)] + ([(s["level"] + "1/2", s["be"] + d, 1 / 3)] if d else [])
        else: ls = [(n, be + shift, w) for n, be, w in sites.split_lines(el, s["n"], s["l"], s["be"])]
        for n, be, w in ls:
            x0.append(be); area.append(w * s["multiplicity"]); rows.append((n, s["env"], round(be, 2), s["multiplicity"]))
    if not x0: return Curve(np.array([]), np.array([]))
    x = np.linspace(min(x0) - 4, max(x0) + 4, 1500)
    bad = len(c.result["sites"]) - len(ok)
    return Curve(x, P.lines(x, x0, area, o["fwhm"], 0.15), list(zip(x0, area)), sorted(rows, key=lambda r: r[2]), ("Level", "Environment", "Binding energy (eV)", "Atoms"),
                 f"{bad} atom(s) did not converge and are left out." if bad else "")


def nexafs(c, o) -> Curve:
    r, el = c.result, c.result["element"]; ref = REF["nexafs"].get(f"{c.method.settings['basis']}:{el}")
    sh = (ref or 0) + o["shift"]; e, f = np.array(r["energies"]) + sh, np.array(r["f"]); n = max(c.sp.symbols.count(el), 1)
    x = np.linspace(e.min() - 3, e.min() + o["span"], 1500)
    rows = [(round(a, 2), round(b / n, 4)) for a, b in zip(e, f) if b / n > 0.002 and a <= x[-1]]
    return Curve(x, P.lines(x, e, f / n, o["fwhm"], 0.1), [(a, b / n) for a, b in zip(e, f) if a <= x[-1]], rows, ("Energy (eV)", f"Strength per {el}"),
                 "" if ref else f"There is no reference for {el}, so the energy scale is not calibrated.")


def ups(c, o) -> Curve:
    b = -np.array(c.result["levels"]); x = np.linspace(o["lo"], o["hi"], 1500); k = b <= o["hi"] + 3
    rows = [(round(v, 2),) for v in np.sort(b)[:8]]
    return Curve(x, P.lines(x, b[k], np.full(k.sum(), c.result.get("weight", 2.0)), o["fwhm"]), [(v, 1) for v in b[k] if o["lo"] <= v <= o["hi"]], rows, ("Highest levels (eV below vacuum)",))


def xes(c, o, el) -> Curve:
    if el not in c.result["xes"]: return Curve(np.array([]), np.array([]))
    e, i = map(np.array, c.result["xes"][el]); ref = REF["core"].get(f"{c.method.settings['basis']}:{el}")
    e = e + (ref or 0); x = np.linspace(e.max() - 22, e.max() + 4, 1500)
    k = e > x[0] - 2; top = i[k].max(); i = i / top
    rows = [(round(a, 1), round(b, 2)) for a, b in sorted(zip(e[k], i[k]), reverse=True) if b > 0.1]
    return Curve(x, P.lines(x, e[k], i[k], o["fwhm"], 0.2), list(zip(e[k], i[k])), rows, ("Emission energy (eV)", "Relative intensity"),
                 "" if ref else f"There is no reference for {el}, so the energy scale is not calibrated.")


NUCLEI = {"H": ("\u00b9H", (-1, 13)), "C": ("\u00b9\u00b3C", (-10, 220)), "F": ("\u00b9\u2079F", (-250, 50)), "Si": ("\u00b2\u2079Si", (-120, 60)), "N": ("\u00b9\u2075N", (-400, 50))}


def nmr(c, o, el) -> Curve:
    ref = c.result.get("reference", {}).get(el) or REF["nmr"].get(f"{c.method.settings['basis']}:{el}")
    idx = [i for i, s in enumerate(c.sp.symbols) if s == el]
    if c.sp.probe and o["centre"]:
        m = sites.full_mol(c.sp); keep = set(c.sp.probe)
        idx = [i for i in idx if (i in keep if el != "H" else m.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() in keep)]
    if not idx or ref is None: return Curve(np.array([]), np.array([]), note="" if ref else f"There is no {el} reference at this level.")
    cl = states.classes(c.sp); d = ref - P.average(c.result["sigma"], cl)
    lo, hi = NUCLEI[el][1]; lo, hi = min(lo, d[idx].min() - 5), max(hi, d[idx].max() + 5)
    x = np.linspace(lo, hi, 12000); m = sites.full_mol(c.sp); rows = {}
    for i in idx:
        j = i if el != "H" else m.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
        env = ("H on " if el == "H" else "") + sites.environment(m, j); rows.setdefault((round(d[i], 2 if el == "H" else 1), env), []).append(i)
    return Curve(x, P.lines(x, d[idx], np.ones(len(idx)), 0, o["fwhm"][el]), [(d[i], 1) for i in idx], [(k[0], len(v), k[1]) for k, v in sorted(rows.items(), reverse=True)],
                 ("Shift (ppm)", "Nuclei", "Environment"))


def couplings(c):
    if c.method.kind == "eprdb":
        e = c.options; return ([("31P", e["aP"], 0.5, 1)] if e.get("aP") else []) + [("14N", e["aN"], 1.0, 1)] + ([("1H", e["aH"], 0.5, 2 if e["radical"] == "H" and e["trap"] in ("DMPO", "DEPMPO", "PBN") else 1)] if e.get("aH") else [])
    A = np.array([np.nan if v is None else v for v in c.result["A_MHz"]]) / P.MHZ_MT; cl = np.array(states.classes(c.sp)); out = []
    for g in np.unique(cl):
        i = np.where(cl == g)[0]; iso = c.result["isotope"][i[0]]
        if iso in ("1H", "14N", "19F", "31P", "35Cl") and np.isfinite(A[i]).all(): out.append((iso, float(A[i].mean()), P.SPIN[iso], len(i)))
    return sorted(out, key=lambda t: -abs(t[1]))


def epr(c, o) -> Curve:
    cs = couplings(c); big = [(a, i, n) for _, a, i, n in cs if abs(a) >= 0.02][:9]
    x, y = P.epr(big, o["g"], o["ghz"], o["width"], span=o["span"])
    rows = [(iso, n, round(a, 3), round(a * 10, 2)) for iso, a, i, n in cs if abs(a) >= 0.02]
    r = c.result or {}; s2 = r.get("spin_square"); bad = s2 and s2 - r["spin_ideal"] > 0.05
    note = f"Spin contamination: \u27e8S\u00b2\u27e9 is {s2:.2f} instead of {r['spin_ideal']:.2f}." if bad else ""
    return Curve(x, y, rows=rows, columns=("Nucleus", "How many", "a (mT)", "a (gauss)"), note=note)


def t1(c, o) -> Curve:
    e = c.result["vertical"]; E = np.linspace(max(e - 1.2, 0.3), e + 1.2, 800)
    return Curve(P.HC / E if o["nm"] else E, P.lines(E, [e], [1], o["fwhm"]), rows=[(round(e, 2), round(P.HC / e), round(c.result["adiabatic"], 2))],
                 columns=("Emission (eV)", "Emission (nm)", "Triplet energy, relaxed (eV)"))
