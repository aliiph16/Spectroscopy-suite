"""Build 3D structures: SMILES, files, and oligomer models of polymers."""
from dataclasses import dataclass, field
import io, os
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

PT = Chem.GetPeriodicTable()

PRESETS = {
    # name: (kind, smiles)   kind = "molecule" or "repeat" (two [*] mark the chain bonds)
    "PPG, poly(phenylglyoxal)-type acetal, pendant aryl ketone (repeat unit)": ("repeat", "[*]C(C(=O)c1ccccc1)O[*]"),
    "PMMA (repeat unit)": ("repeat", "[*]CC(C)(C(=O)OC)[*]"),
    "PHS, poly(4-hydroxystyrene) (repeat unit)": ("repeat", "[*]CC(c1ccc(O)cc1)[*]"),
    "Polystyrene (repeat unit)": ("repeat", "[*]CC(c1ccccc1)[*]"),
    "Acetone": ("molecule", "CC(=O)C"),
    "Acetophenone": ("molecule", "CC(=O)c1ccccc1"),
    "Tetramethyltin": ("molecule", "C[Sn](C)(C)C"),
    "n-Butyltin trichloride": ("molecule", "CCCC[Sn](Cl)(Cl)Cl"),
}


@dataclass
class Structure:
    symbols: list
    coords: np.ndarray            # (N, 3) angstrom
    charge: int = 0
    multiplicity: int = 1
    name: str = "structure"
    smiles: str = ""
    notes: list = field(default_factory=list)

    @property
    def natoms(self):
        return len(self.symbols)

    @property
    def molar_mass(self):
        return float(sum(PT.GetAtomicWeight(s) for s in self.symbols))

    @property
    def formula(self):
        from collections import Counter
        c = Counter(self.symbols)
        order = [e for e in ("C", "H") if e in c] + sorted(e for e in c if e not in ("C", "H"))
        return "".join(f"{e}{c[e] if c[e] > 1 else ''}" for e in order)

    def to_xyz(self):
        lines = [str(self.natoms), self.name]
        lines += [f"{s:2s} {x:16.8f} {y:16.8f} {z:16.8f}" for s, (x, y, z) in zip(self.symbols, self.coords)]
        return "\n".join(lines) + "\n"


def _embed(mol, seed=7):
    mol = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    if AllChem.EmbedMolecule(mol, ps) != 0:
        ps.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, ps) != 0:
            raise ValueError("RDKit could not build 3D coordinates for this structure. Upload an XYZ file instead.")
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    except Exception:
        pass                      # the quantum engine optimises anyway
    return mol


def _from_rdmol(mol, name, smiles=""):
    conf = mol.GetConformer()
    sym = [a.GetSymbol() for a in mol.GetAtoms()]
    xyz = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    charge = Chem.GetFormalCharge(mol)
    nrad = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    return Structure(sym, xyz, charge, nrad + 1, name, smiles)


def from_smiles(smiles, name=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        raise ValueError("This SMILES has [*] attachment points: treat it as a polymer repeat unit.")
    return _from_rdmol(_embed(mol), name or smiles, smiles)


def build_oligomer(repeat_smiles, n=3, cap="CH3"):
    """Join n repeat units head-to-tail. The repeat SMILES carries exactly two [*]; the first is the
    head, the second the tail. Chain ends are capped with H or CH3. Returns the capped oligomer SMILES."""
    unit = Chem.MolFromSmiles(repeat_smiles)
    if unit is None:
        raise ValueError(f"Could not parse repeat unit SMILES: {repeat_smiles}")
    dummies = [a.GetIdx() for a in unit.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        raise ValueError("A repeat unit needs exactly two [*] attachment points, e.g. [*]CC(C)(C(=O)OC)[*] for PMMA.")
    if any(unit.GetAtomWithIdx(d).GetDegree() != 1 for d in dummies):
        raise ValueError("Each [*] must be bonded to exactly one atom.")
    nu = unit.GetNumAtoms()
    combo = unit
    for _ in range(n - 1):
        combo = Chem.CombineMols(combo, unit)
    rw = Chem.RWMol(combo)
    head, tail = dummies
    nbr = lambda idx: rw.GetAtomWithIdx(idx).GetNeighbors()[0].GetIdx()
    remove = []
    for k in range(n - 1):                       # tail of unit k bonds to head of unit k+1
        t, h = k * nu + tail, (k + 1) * nu + head
        rw.AddBond(nbr(t), nbr(h), Chem.BondType.SINGLE)
        remove += [t, h]
    capnum = {"H": 1, "CH3": 6}[cap]
    for end in (head, (n - 1) * nu + tail):
        a = rw.GetAtomWithIdx(end)
        a.SetAtomicNum(capnum)
        a.SetIsotope(0)
        a.SetNoImplicit(False)
    for idx in sorted(remove, reverse=True):
        rw.RemoveAtom(idx)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def from_repeat_unit(repeat_smiles, n=3, cap="CH3", name=None):
    smi = build_oligomer(repeat_smiles, n, cap)
    s = from_smiles(smi, name or f"{n}-mer of {repeat_smiles}")
    s.notes.append(f"Polymer modelled as a {n}-unit oligomer with {cap} end caps; end-group bands "
                   f"are over-represented by roughly 2/{n} relative to a long chain.")
    return s


def from_file(filename, data):
    """data: bytes or str. Supports xyz, mol, sdf, pdb (molecules/clusters). CIF goes to the crystal tab."""
    ext = os.path.splitext(filename)[1].lower()
    text = data.decode("utf-8", "replace") if isinstance(data, bytes) else data
    name = os.path.splitext(os.path.basename(filename))[0]
    if ext == ".xyz":
        lines = [l for l in text.splitlines()]
        n = int(lines[0].split()[0])
        sym, xyz = [], []
        for l in lines[2:2 + n]:
            p = l.split()
            s = p[0]
            s = PT.GetElementSymbol(int(s)) if s.isdigit() else s.capitalize()
            sym.append(s)
            xyz.append([float(v) for v in p[1:4]])
        if len(sym) != n:
            raise ValueError("XYZ file is shorter than its atom count says.")
        return Structure(sym, np.array(xyz), 0, 1, name)
    if ext in (".mol", ".sdf"):
        mol = Chem.MolFromMolBlock(text.split("$$$$")[0], removeHs=False)
    elif ext == ".pdb":
        mol = Chem.MolFromPDBBlock(text, removeHs=False)
    else:
        raise ValueError(f"Unsupported file type {ext}. Use xyz, mol, sdf or pdb (cif goes to the Crystals tab).")
    if mol is None:
        raise ValueError("RDKit could not read this file.")
    if mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
        mol = _embed(Chem.RemoveHs(mol))
    elif all(a.GetAtomicNum() != 1 for a in mol.GetAtoms()):
        mol = Chem.AddHs(mol, addCoords=True)
    return _from_rdmol(mol, name, Chem.MolToSmiles(Chem.RemoveHs(mol)))


def guess_multiplicity(symbols, charge):
    """Lowest multiplicity consistent with the electron count (1 or 2). Open-shell metals may need more."""
    ne = sum(PT.GetAtomicNumber(s) for s in symbols) - charge
    return 1 if ne % 2 == 0 else 2
