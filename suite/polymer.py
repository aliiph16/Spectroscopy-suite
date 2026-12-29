"""Any drawn repeat unit -> capped oligomer -> Species. Nothing here knows about PPG."""
from __future__ import annotations
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from .core import Species

CAPS = {"H": None, "CH3": "C"}


def read_unit(smiles: str) -> Chem.Mol:
    """A repeat unit has exactly two * marks, each on one single bond."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("not a valid structure")
    stars = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2:
        raise ValueError(f"mark both chain ends with *, found {len(stars)}")
    for a in stars:
        if a.GetDegree() != 1 or a.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE:
            raise ValueError("each * needs exactly one single bond")
    return mol


def _head_first(mol: Chem.Mol) -> list[int]:
    """The two chain ends in a fixed order, whatever way round the unit was drawn: the heteroatom side first, then the
    less substituted carbon. So vinyl units join head to tail and an O end never meets another O end."""
    def rank(star):
        a = mol.GetAtomWithIdx(star).GetNeighbors()[0]
        return (a.GetAtomicNum() == 6, a.GetDegree(), a.GetIsAromatic())
    ends = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    return sorted(ends, key=rank) if rank(ends[0]) != rank(ends[1]) else ends


def oligomer(units: list[str], cap: str = "CH3") -> tuple[Chem.Mol, list[int]]:
    """Join units head to tail in the order given. Returns the molecule and the unit
    number of every heavy atom (caps get -1). A copolymer is just a mixed list."""
    rw, owner, ends = Chem.RWMol(), [], []
    for u, smi in enumerate(units):
        mol, offset = read_unit(smi), rw.GetNumAtoms()
        rw.InsertMol(mol)
        owner += [u] * mol.GetNumAtoms()
        ends.append([offset + i for i in _head_first(mol)])
    neighbor = lambda i: rw.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
    links = [(neighbor(a[1]), neighbor(b[0])) for a, b in zip(ends, ends[1:])]
    for i, j in links:
        rw.AddBond(i, j, Chem.BondType.SINGLE)
    if CAPS[cap]:
        for i in (neighbor(ends[0][0]), neighbor(ends[-1][1])):
            c = rw.AddAtom(Chem.Atom(CAPS[cap])); owner.append(-1)
            rw.AddBond(i, c, Chem.BondType.SINGLE)
    for i in sorted((i for pair in ends for i in pair), reverse=True):
        rw.RemoveAtom(i); owner.pop(i)
    mol = rw.GetMol(); Chem.SanitizeMol(mol)
    return mol, owner


def _build(mol: Chem.Mol, label: str, probe=None, seed: int = 7) -> Species:
    mol = Chem.Mol(mol)
    smiles = Chem.MolToSmiles(mol)                              # number the atoms as in this SMILES, so it can be read back
    order = [int(i) for i in mol.GetProp("_smilesAtomOutputOrder").strip("[],").split(",") if i]
    mol = Chem.MolFromSmiles(smiles)
    if probe is not None:
        probe = tuple(sorted(order.index(i) for i in probe))
    full = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(full, randomSeed=seed) != 0 and \
       AllChem.EmbedMolecule(full, randomSeed=seed, useRandomCoords=True) != 0:
        raise ValueError("could not build a 3-D structure")
    if AllChem.MMFFHasAllMoleculeParams(full):
        AllChem.MMFFOptimizeMolecule(full, maxIters=2000)
    elif AllChem.UFFHasAllMoleculeParams(full):
        AllChem.UFFOptimizeMolecule(full, maxIters=2000)
    xyz = full.GetConformer().GetPositions()
    xyz = xyz + np.random.default_rng(seed).normal(0, 0.03, xyz.shape)     # off any symmetric saddle point
    radicals = sum(a.GetNumRadicalElectrons() for a in full.GetAtoms())
    return Species(label, tuple(a.GetSymbol() for a in full.GetAtoms()),
                   tuple(tuple(map(float, p)) for p in xyz), charge=Chem.GetFormalCharge(full),
                   multiplicity=radicals + 1, smiles=smiles, probe=probe)


def formula(units: list[str]) -> str:
    """Composition of the chain without its end caps, for example C16H12O4."""
    from collections import Counter
    n = Counter()
    for u in units:
        for a in Chem.AddHs(read_unit(u)).GetAtoms():
            if a.GetAtomicNum(): n[a.GetSymbol()] += 1
    return "".join(f"{k}{v}" for k, v in sorted(n.items()))


def to_species(label: str, units: list[str], cap: str = "CH3") -> Species:
    """Oligomer with a 3-D starting geometry. Only the central unit is marked for probing."""
    mol, owner = oligomer(units, cap)
    middle = len(units) // 2
    return _build(mol, label, tuple(i for i, u in enumerate(owner) if u == middle))


def molecule(label: str, smiles: str) -> Species:
    """A drawing with no chain ends: a PAG, quencher, monomer or product."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("not a valid structure")
    if len(Chem.GetMolFrags(mol)) > 1:
        raise ValueError("there is more than one molecule in the drawing")
    return _build(mol, label)


def sequence(pattern: str, a: str, b: str | None = None) -> list[str]:
    """"ABA" -> [a, b, a]"""
    pattern = pattern.strip().upper()
    if not pattern or set(pattern) - {"A", "B"}:
        raise ValueError("write the sequence with the letters A and B, for example ABA")
    if "B" in pattern and not b:
        raise ValueError("the sequence uses B, but no second unit is chosen")
    return [a if c == "A" else b for c in pattern]
