"""Radicals, ions and spin adducts of whatever was drawn. Only the central unit reacts, by symmetry-unique sites."""
from __future__ import annotations
from rdkit import Chem
from rdkit.Chem import AllChem
from . import polymer
from .core import Species

DMPO = "CC1(C)CCC([*])N1[O]"                                    # * is where the trapped radical sits


def options(mol: Chem.Mol, probe=None) -> dict[str, str]:
    """name -> key. Keys: '', '+', '-', 'H<atom>', 'B<bond>:<side>'."""
    out = {"As drawn": "", "Cation (one electron out)": "+", "Anion (one electron in)": "-"}
    inside = set(probe) if probe else set(range(mol.GetNumAtoms()))
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    seen = set()
    for a in mol.GetAtoms():
        i = a.GetIdx()
        if i in inside and a.GetTotalNumHs() and rank[i] not in seen and a.GetFormalCharge() == 0:
            seen.add(rank[i]); _add(out, f"Radical, H lost: {_frag(mol, 'H', i)}", f"H{i}")
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE or not ({i, j} & inside): continue
        for side in (0, 1):
            key = f"B{b.GetIdx()}:{side}"
            try: smi = Chem.MolToSmiles(apply(mol, key))
            except ValueError: continue
            if ("b", smi) in seen: continue
            seen.add(("b", smi)); _add(out, f"Radical, {_atom(mol, i)}\u2013{_atom(mol, j)} broken: {smi}", key)
    return out


def _add(out, name, key):
    n, k = name, 2
    while n in out: n, k = f"{name} ({k})", k + 1
    out[n] = key


def _atom(mol, i):
    a = mol.GetAtomWithIdx(i)
    s = a.GetSymbol()
    if s == "C" and any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() == "O" for b in a.GetBonds()): return "C(=O)"
    return s


def _frag(mol, kind, i):
    a = mol.GetAtomWithIdx(i)
    ar = "aromatic " if a.GetIsAromatic() else ""
    h = a.GetTotalNumHs()
    return f"{ar}{a.GetSymbol()}H{h if h > 1 else ''} on atom {i + 1}"


def apply(mol: Chem.Mol, key: str) -> Chem.Mol:
    """The molecule left after the event, as a radical."""
    if key in ("", "+", "-"): return mol
    if key[0] == "H":
        rw = Chem.RWMol(mol); a = rw.GetAtomWithIdx(int(key[1:]))
        a.SetNumExplicitHs(a.GetTotalNumHs() - 1); a.SetNoImplicit(True)
        a.SetNumRadicalElectrons(a.GetNumRadicalElectrons() + 1)
        out = rw.GetMol(); Chem.SanitizeMol(out); return out
    bond, side = key[1:].split(":")
    b = mol.GetBondWithIdx(int(bond)); i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    rw = Chem.RWMol(mol)
    for k in (i, j):
        a = rw.GetAtomWithIdx(k); a.SetNumExplicitHs(a.GetTotalNumHs()); a.SetNoImplicit(True)
        a.SetNumRadicalElectrons(a.GetNumRadicalElectrons() + 1)
    rw.RemoveBond(i, j)
    parts = Chem.GetMolFrags(rw)
    keep = next(p for p in parts if (i if side == "0" else j) in p)
    if len(keep) == len(mol.GetAtoms()): raise ValueError("not a separate fragment")
    for k in sorted(set(range(rw.GetNumAtoms())) - set(keep), reverse=True): rw.RemoveAtom(k)
    out = rw.GetMol(); Chem.SanitizeMol(out); return out


def trap(mol: Chem.Mol) -> Chem.Mol:
    """DMPO adduct of a neutral radical."""
    r = [a.GetIdx() for a in mol.GetAtoms() if a.GetNumRadicalElectrons() == 1]
    if len(r) != 1: raise ValueError("DMPO needs one radical. Choose a radical state first.")
    a = Chem.MolFromSmiles(DMPO); n = mol.GetNumAtoms()
    star = next(x for x in a.GetAtoms() if x.GetAtomicNum() == 0); c = star.GetNeighbors()[0].GetIdx()
    rw = Chem.RWMol(Chem.CombineMols(mol, a))
    rw.GetAtomWithIdx(r[0]).SetNumRadicalElectrons(0)
    rw.AddBond(r[0], n + c, Chem.BondType.SINGLE); rw.RemoveAtom(n + star.GetIdx())
    out = rw.GetMol(); Chem.SanitizeMol(out); return out


def build(mol: Chem.Mol, label: str, key: str, dmpo: bool, probe=None) -> Species:
    m = apply(mol, key)
    if dmpo: m = trap(m)
    sp = polymer._build(m, label, probe if key in ("", "+", "-") and not dmpo else None)     # renumbers the probe too
    if key in ("+", "-"):
        q = 1 if key == "+" else -1
        sp = Species(sp.label, sp.symbols, sp.coords, sp.charge + q, 2 if sp.multiplicity == 1 else sp.multiplicity - 1,
                     None, sp.smiles, sp.probe)
    return sp


def classes(sp: Species) -> list[int]:
    """Symmetry class of every atom including H, to average methyl rotation and ring flips."""
    m = Chem.AddHs(Chem.MolFromSmiles(sp.smiles))
    if tuple(a.GetSymbol() for a in m.GetAtoms()) != tuple(sp.symbols): return list(range(len(sp.symbols)))
    return list(Chem.CanonicalRankAtoms(m, breakTies=False))
