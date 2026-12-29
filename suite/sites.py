"""Atoms to probe: names of chemical environments, symmetry-unique sites and the instant XPS table."""
from __future__ import annotations
from rdkit import Chem
from .core import Species
from . import ir                                                   # noqa: F401  puts suite/vendor on the path
from xps_predictor.structure import environment
from xps_predictor.levels import DEFAULT_LEVEL, split_lines

# Typical polymer binding energies in eV, hydrocarbon carbon at 285.0. Rounded textbook values, about 0.3 eV each.
# First match wins, so the most specific pattern comes first.
TABLE = [
    ("C 1s", "[CX4](F)(F)F", 292.7, "CF3"), ("C 1s", "[CX4](F)F", 290.8, "CF2"), ("C 1s", "[CX4]F", 288.0, "CF"),
    ("C 1s", "[CX3](=O)([#8])[#8]", 290.4, "carbonate C"), ("C 1s", "[CX3](=O)[OX2]", 289.0, "O\u2013C=O"),
    ("C 1s", "[CX3](=O)N", 288.1, "N\u2013C=O"), ("C 1s", "[CX3]=O", 287.9, "C=O"), ("C 1s", "[CX4]([#8])[#8]", 287.9, "O\u2013C\u2013O"),
    ("C 1s", "[c]O", 286.3, "aromatic C\u2013O"), ("C 1s", "[CX4]O", 286.5, "C\u2013O"), ("C 1s", "[#6]Cl", 287.0, "C\u2013Cl"),
    ("C 1s", "[#6]Br", 286.2, "C\u2013Br"), ("C 1s", "[#6]I", 285.6, "C\u2013I"), ("C 1s", "[#6]N", 286.0, "C\u2013N"),
    ("C 1s", "[#6]S(=O)=O", 285.7, "C\u2013SO2"), ("C 1s", "[#6]S", 285.4, "C\u2013S"), ("C 1s", "[#6][Sn,Si]", 284.5, "C\u2013metal"),
    ("C 1s", "[c]", 284.7, "aromatic C"), ("C 1s", "[#6]", 285.0, "C\u2013C / C\u2013H"),
    ("O 1s", "[OX2]([CX3]=O)[#6]", 533.6, "ester O\u2013C"), ("O 1s", "O=[CX3][OX2]", 532.2, "ester C=O"), ("O 1s", "O=S", 532.0, "S=O"),
    ("O 1s", "O=[#6]", 532.3, "C=O"), ("O 1s", "[OX2H]c", 533.4, "phenol O\u2013H"), ("O 1s", "[OX2H]", 532.9, "O\u2013H"),
    ("O 1s", "[OX2]c", 533.3, "aryl ether"), ("O 1s", "[#8]", 532.7, "C\u2013O\u2013C"),
    ("N 1s", "[N+]", 401.7, "N+"), ("N 1s", "[NX3][CX3]=O", 400.0, "amide N"), ("N 1s", "[#7]", 399.5, "amine or ring N"),
    ("F 1s", "FC(F)F", 688.6, "CF3"), ("F 1s", "F", 687.5, "C\u2013F"),
    ("S 2p", "S(=O)=O", 167.8, "SO2"), ("S 2p", "[S+]", 166.3, "sulfonium"), ("S 2p", "[#16]", 163.9, "thioether"),
    ("Cl 2p", "Cl", 200.4, "C\u2013Cl"), ("I 3d5/2", "I", 620.7, "C\u2013I"), ("Sn 3d5/2", "[Sn]", 486.0, "C\u2013Sn"),
    ("Si 2p", "[Si]", 101.0, "Si"), ("Br 3d", "Br", 70.5, "C\u2013Br"), ("P 2p", "P", 132.9, "P"),
]
_P = [(lvl, Chem.MolFromSmarts(q), be, name) for lvl, q, be, name in TABLE]


def full_mol(sp: Species):
    m = Chem.AddHs(Chem.MolFromSmiles(sp.smiles))
    if tuple(a.GetSymbol() for a in m.GetAtoms()) != tuple(sp.symbols): raise ValueError("Atom order changed.")
    return m


def probed(sp: Species) -> list[int]:
    return list(sp.probe) if sp.probe else [i for i, s in enumerate(sp.symbols) if s != "H"]


def sites(sp: Species, elements) -> list[dict]:
    """One entry per symmetry-unique atom of the central unit."""
    m = full_mol(sp); rank = list(Chem.CanonicalRankAtoms(m, breakTies=False)); groups = {}
    for i in probed(sp):
        if sp.symbols[i] in elements and sp.symbols[i] in DEFAULT_LEVEL: groups.setdefault(rank[i], []).append(i)
    out = []
    for g in groups.values():
        n, l = DEFAULT_LEVEL[sp.symbols[g[0]]]
        out.append(dict(atom=g[0], members=g, element=sp.symbols[g[0]], env=environment(m, g[0]), multiplicity=len(g), n=n, l=l))
    return out


def table_xps(sp: Species) -> list[dict]:
    m = full_mol(sp); left = set(probed(sp)); out = {}
    for lvl, patt, be, name in _P:
        hit = {h[0] for h in m.GetSubstructMatches(patt, uniquify=False, maxMatches=20000)} & left
        if hit:
            left -= hit; out[(lvl, name)] = dict(level=lvl, env=name, be=be, multiplicity=len(hit))
    return list(out.values())
