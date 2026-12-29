"""What the app can calculate. One row per technique, with a method for each of the three speeds."""
from __future__ import annotations
from dataclasses import dataclass
from rdkit import Chem
from .core import Species, Tier

F, L, H = Tier.FAST, Tier.LOCAL_DFT, Tier.HPC
SPEED = {F: "Fast, on this computer", L: "Local DFT, on this computer", H: "HPC DFT, on a cluster"}

# One calculation can feed several techniques, so IR + Raman or UV-Vis + n,k run once.
# where: 'app' = instant, 'xtb' = xTB on this computer, 'dft' = the worker (this computer or the cluster)
@dataclass(frozen=True)
class Method:
    kind: str
    label: str
    where: str = "dft"
    level: tuple = ()
    @property
    def settings(self): return dict(self.level)


def _d(kind, label, **level): return Method(kind, label, "dft", tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in level.items()))

OPT = ["r2scan", "def2-svp"]
VIB = {F: Method("xvib", "GFN2-xTB", "xtb"), L: _d("vib", "B3LYP/def2-SVP", xc="b3lyp", basis="def2-svp"),
       H: _d("vib", "B3LYP/def2-TZVP", xc="b3lyp", basis="def2-tzvp")}
UV = {F: Method("stda", "sTDA", "dft"), L: _d("excited", "CAM-B3LYP/def2-SVP", xc="camb3lyp", basis="def2-svp"),
      H: _d("excited", "CAM-B3LYP/def2-TZVP", xc="camb3lyp", basis="def2-tzvp", opt=OPT)}
VAL = {F: Method("xlevels", "GFN2-xTB orbitals", "xtb"), L: _d("ground", "\u03c9B97X/def2-SVP", xc="wb97x", basis="def2-svp"),
       H: _d("ground", "\u03c9B97X/def2-TZVP", xc="wb97x", basis="def2-tzvp", opt=OPT)}


@dataclass(frozen=True)
class Technique:
    key: str
    name: str
    methods: dict
    tells: str                    # what it is good for in a resist
    trust: str                    # what to be careful about
    missing: str = ""             # why a speed is not offered
    needs: str = "closed"         # closed, radical, any


ALL = [
    Technique("ir", "IR", VIB, "Functional groups, deprotection, lost carbonyls.",
              "xTB puts C=O 30 to 70 cm\u207b\u00b9 too high. DFT bands are scaled and usually land within 40.", needs="any"),
    Technique("raman", "Raman", {F: Method("xraman", "GFN2-xTB + PTB", "xtb"), L: VIB[L], H: VIB[H]}, "C=C, ring and S\u2013S modes that are weak in IR.",
              "Fluorescence and resonance enhancement are not included."),
    Technique("uvvis", "UV-Vis and VUV", UV, "Absorption at 248 and 193 nm, chromophores made by exposure.",
              "Peaks usually sit 0.2 to 0.5 eV too high. Ionisation and Rydberg bands above about 8 eV are not reliable."),
    Technique("nk", "Optical constants n, k", UV, "Film modelling for ellipsometry and reflectometry.",
              "Built from the UV-Vis result and your density. In checks n at 633 nm came out 0.01 (polystyrene) to 0.04 (PMMA) too high. Near absorption bands trust it less."),
    Technique("eels", "Low-energy loss", UV, "Plasmon and band gap losses that slow down EUV electrons.",
              "Everything above the calculated bands is two broad oscillators, so only the plasmon position is meaningful."),
    Technique("euv", "EUV and soft X-ray absorption", {F: Method("euv", "CXRO atomic tables", "app")}, "Absorption at 13.5 nm, n and k, photons absorbed.",
              "Sum of free atoms. Good far from absorption edges, about 5% at 13.5 nm if the density is right.",
              "The atomic tables already give this, so DFT adds nothing.", needs="any"),
    Technique("xps", "XPS core levels", {F: Method("xpstable", "Group table", "app"), L: _d("xps", "\u0394SCF r2SCAN/cc-pCVTZ", preset="standard"),
              H: _d("xps", "\u0394SCF SCAN/cc-pCVTZ, larger surroundings", preset="accurate", opt=OPT)}, "Chemical state of C, O, N, F, S, Cl, Si.",
              "The group table is typical textbook values. DFT gives real shifts between sites, lined up on the hydrocarbon carbon. No Sn or I in DFT."),
    Technique("nexafs", "NEXAFS / XAS", {L: _d("nexafs", "Core TDA BHLYP/def2-SVP", xc="bhandhlyp", basis="def2-svp", probe_basis="def2-tzvp"),
              H: _d("nexafs", "Core TDA BHLYP/def2-TZVP", xc="bhandhlyp", basis="def2-tzvp", probe_basis="def2-tzvppd", opt=OPT)},
              "\u03c0* resonances of C=O and rings, loss of unsaturation.", "Good for the \u03c0* region. The step edge and broad \u03c3* bands are not described.",
              "xTB has no core electrons."),
    Technique("ups", "Valence band (UPS)", VAL, "Ionisation threshold and HOMO character.",
              "A density of states without cross sections. Energies are from vacuum, for a single molecule.", needs="any"),
    Technique("xes", "X-ray emission (XES)", {L: VAL[L], H: VAL[H]}, "Lone-pair and bonding states seen by one element.",
              "One-electron picture, lined up on measured core levels of reference molecules.", "xTB has no core electrons."),
    Technique("nmr", "NMR (\u00b9H, \u00b9\u00b3C, \u00b9\u2079F, \u00b2\u2079Si)", {L: _d("nmr", "PBE0/pcSseg-1", xc="pbe0", basis="pcsseg-1"),
              H: _d("nmr", "PBE0/pcSseg-2", xc="pbe0", basis="pcsseg-2", opt=OPT)}, "End groups, copolymer composition, dissolved products.",
              "Shifts only, no J coupling and no solvent. O\u2013H and N\u2013H protons move a lot in real samples. Carbons on Sn, I or Br are off.",
              "xTB has no NMR shieldings."),
    Technique("epr", "EPR", {F: Method("eprdb", "Spin-trap database", "app"), L: _d("epr", "B3LYP/pcH-1", xc="b3lyp", basis="pch-1", opt=["b3lyp", "def2-svp"]),
              H: _d("epr", "B3LYP/pcH-2", xc="b3lyp", basis="pch-2", opt=["b3lyp", "def2-tzvp"])}, "Which radical is there, directly or trapped with DMPO.",
              "Fast tumbling in solution. No solvent. g is a setting, not a prediction.",
              needs="radical"),
    Technique("t1", "Phosphorescence (T\u2081)", {F: Method("xtriplet", "GFN2-xTB triplet", "xtb"), L: _d("triplet", "B3LYP/def2-SVP", xc="b3lyp", basis="def2-svp"),
              H: _d("triplet", "B3LYP/def2-TZVP", xc="b3lyp", basis="def2-tzvp")}, "Triplet energy, for sensitising and Norrish chemistry.",
              "One energy with a set width. For acetophenone B3LYP is about 0.3 eV too low and xTB about 0.6 eV too low."),
]
NITROXIDE = {t: _d("epr", f"BHLYP/pcH-{n}, for nitroxides", xc="bhandhlyp", basis=f"pch-{n}", opt=["b3lyp", b])
             for t, n, b in ((L, 1, "def2-svp"), (H, 2, "def2-tzvp"))}


def method(t: Technique, tier: Tier, sp: Species | None) -> Method:
    """B3LYP makes nitroxide nitrogen couplings 40% too small, so spin adducts use a half-and-half hybrid."""
    if t.key == "epr" and tier in NITROXIDE and sp is not None and sp.smiles:
        m = Chem.MolFromSmiles(sp.smiles)
        if any(a.GetSymbol() == "O" and a.GetNumRadicalElectrons() and any(n.GetSymbol() == "N" for n in a.GetNeighbors()) for a in m.GetAtoms()):
            return NITROXIDE[tier]
    return t.methods[tier]


BY_KEY = {t.key: t for t in ALL}

NOT_BUILT = [
    ("Fluorescence", "Needs excited-state relaxation, which is unreliable at these method levels for flexible chains."),
    ("Mass spectra", "Needs fragment trajectories (QCxMS2). Thousands of runs per molecule."),
    ("Solid-state NMR, NQR", "Needs periodic packing and heavy-atom relativity."),
    ("ENDOR and frozen EPR", "Needs the full g and A tensors with spin-orbit coupling."),
    ("Auger", "Needs double core-hole final states."),
    ("VCD, SFG, SERS", "Chirality, interface order or a metal surface decide the signal, not the drawn molecule."),
    ("M\u00f6ssbauer (Sn)", "Needs an all-electron relativistic density calibrated on tin compounds."),
]

HEAVY_NO_DFT = {"I", "Sn", "Br", "Te", "Sb"}


def blocked(t: Technique, tier: Tier, sp: Species | None) -> str | None:
    """None if this technique can run on this structure at this speed, otherwise the reason."""
    if tier not in t.methods: return t.missing or "Not available at this speed."
    if sp is None: return None
    m = t.methods[tier]
    if t.needs == "closed" and sp.multiplicity != 1 and m.kind not in ("xpstable",): return "Closed-shell structures only."
    if m.kind == "epr" and sp.multiplicity == 1: return "Needs a radical. Pick one under State."
    if m.kind == "nmr" and set(sp.symbols) & {"Sn", "I"}: return "The basis set has no Sn or I."
    return None
