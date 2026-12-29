"""SMILES -> 3D model molecule.  Polymers are given as one repeat unit with * at the two chain ends."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ENV_SMARTS = {   # first match wins
    "C": [("CF3", "[CX4](F)(F)F"), ("CF2", "[CX4](F)F"), ("C-F", "[#6]F"),
          ("O-C=O (ester/acid)", "[CX3](=O)[OX2]"), ("N-C=O (amide)", "[CX3](=O)[NX3]"),
          ("C=O (ketone/aldehyde)", "[CX3]=O"), ("O-C-O (acetal)", "[CX4]([OX2])[OX2]"),
          ("C-O", "[#6][OX2]"), ("C#N", "[CX2]#N"), ("C-N", "[#6][#7]"),
          ("C-Cl/Br/I", "[#6][Cl,Br,I]"), ("C-S", "[#6][#16]"), ("C-Si/Sn", "[#6][Si,Sn]"),
          ("aromatic C", "c"), ("C=C", "[CX3]=[CX3]"), ("aliphatic C", "[CX4]")],
    "O": [("O=C", "[OX1]=[#6]"), ("C-O-C=O (ester O)", "[OX2]([#6])C=O"), ("O-H", "[OX2H]"),
          ("C-O-C", "[OX2]([#6])[#6]"), ("N-O", "[#8][#7]"), ("S-O", "[#8][#16]"), ("Si-O", "[#8][Si]")],
    "N": [("NO2", "[N+](=O)[O-]"), ("C#N", "[NX1]#C"), ("amide N", "[NX3]C=O"), ("aromatic N", "n"),
          ("amine N", "[NX3]")],
    "F": [("C-F", "F[#6]"), ("S-F / P-F / B-F", "F[S,P,B,Sb]")],
    "S": [("sulfonate/sulfone", "[#16](=O)(=O)"), ("thiophene S", "s"), ("thioether/thiol", "[SX2]"),
          ("sulfonium", "[S+]")],
}
_ENV = {el: [(name, Chem.MolFromSmarts(s)) for name, s in lst] for el, lst in ENV_SMARTS.items()}


def is_polymer(smiles):
    return smiles.count("*") == 2


def build_oligomer(repeat_smiles, n=1, cap="neighbour"):
    """Chain of n repeat units.  Returns (mol without explicit H, unit index per heavy atom)."""
    unit = Chem.MolFromSmiles(repeat_smiles)
    if unit is None:
        raise ValueError(f"Cannot read SMILES: {repeat_smiles}")
    dummies = [a.GetIdx() for a in unit.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        raise ValueError("A repeat unit needs exactly two * atoms (the chain ends)")
    for d in dummies:
        if unit.GetAtomWithIdx(d).GetDegree() != 1:
            raise ValueError("Each * must be bonded to exactly one atom")
    head = unit.GetAtomWithIdx(dummies[0]).GetNeighbors()[0].GetIdx()
    tail = unit.GetAtomWithIdx(dummies[1]).GetNeighbors()[0].GetIdx()
    nat = unit.GetNumAtoms()
    combo = Chem.Mol(unit)
    for _ in range(n - 1):
        combo = Chem.CombineMols(combo, unit)
    rw = Chem.RWMol(combo)
    for k in range(n - 1):
        rw.AddBond(tail + k * nat, head + (k + 1) * nat, Chem.BondType.SINGLE)
    for a in rw.GetAtoms():
        a.SetIntProp("unit", a.GetIdx() // nat)
    end_dummies = {dummies[0]: tail, dummies[1] + (n - 1) * nat: head}    # dummy -> atom the next unit would bring
    remove = []
    for a in list(rw.GetAtoms()):
        if a.GetAtomicNum() != 0:
            continue
        i = a.GetIdx()
        if i not in end_dummies or cap.upper() == "H":
            remove.append(i)
        elif cap.upper() in ("CH3", "ME", "METHYL"):
            a.SetAtomicNum(6); a.SetIntProp("unit", -1)
        else:                                  # "neighbour": the atom the next unit would attach, methyl-terminated
            z = unit.GetAtomWithIdx(end_dummies[i]).GetAtomicNum()
            a.SetAtomicNum(z); a.SetIntProp("unit", -1)
            if z != 6:
                c = rw.AddAtom(Chem.Atom(6))
                rw.GetAtomWithIdx(c).SetIntProp("unit", -1)
                rw.AddBond(i, c, Chem.BondType.SINGLE)
    for i in sorted(remove, reverse=True):
        rw.RemoveAtom(i)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    units = [a.GetIntProp("unit") for a in mol.GetAtoms()]
    return mol, units


def embed(mol, n_conf=10, seed=7):
    """Add H, generate conformers, MMFF (or UFF) optimise, return the lowest-energy one."""
    mh = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3(); ps.randomSeed = seed
    ids = list(AllChem.EmbedMultipleConfs(mh, n_conf, ps))
    if not ids:
        ps.useRandomCoords = True
        ids = list(AllChem.EmbedMultipleConfs(mh, n_conf, ps))
    if not ids:
        raise RuntimeError("3D embedding failed")
    ff = "MMFF94"
    if AllChem.MMFFHasAllMoleculeParams(mh):
        res = AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000)
    else:
        ff = "UFF"
        res = AllChem.UFFOptimizeMoleculeConfs(mh, maxIters=2000)
    best = int(np.argmin([e for _, e in res]))
    conf = mh.GetConformer(ids[best])
    xyz = np.array(conf.GetPositions())
    return mh, xyz, ff


def environment(mol_h, idx):
    a = mol_h.GetAtomWithIdx(idx)
    for name, patt in _ENV.get(a.GetSymbol(), []):
        for m in mol_h.GetSubstructMatches(patt):
            if m[0] == idx:
                return name
    nb = sorted(n.GetSymbol() for n in a.GetNeighbors())
    return f"{a.GetSymbol()} bonded to {','.join(nb)}" if nb else a.GetSymbol()


def equivalence_classes(mol_h, atoms):
    """Group atoms that are topologically equivalent (same canonical rank)."""
    ranks = list(Chem.CanonicalRankAtoms(mol_h, breakTies=False))
    groups = {}
    for i in atoms:
        groups.setdefault(ranks[i], []).append(i)
    return list(groups.values())


def prepare(smiles, n_units=1, cap="neighbour", elements=None, probe_unit="central", merge_equivalent=True, seed=7):
    """Everything the engine needs.  Returns a dict (JSON-serialisable except 'mol')."""
    poly = is_polymer(smiles)
    if poly:
        mol, units = build_oligomer(smiles, n_units, cap)
        centre = (n_units - 1) // 2
    else:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Cannot read SMILES: {smiles}")
        units, centre = [0] * mol.GetNumAtoms(), 0
    charge = Chem.GetFormalCharge(mol)
    mh, xyz, ff = embed(mol, seed=seed)
    nrad = sum(a.GetNumRadicalElectrons() for a in mh.GetAtoms())
    if nrad:
        raise ValueError("Radicals / open-shell molecules are not supported yet")
    symbols = [a.GetSymbol() for a in mh.GetAtoms()]
    heavy = [a.GetIdx() for a in mh.GetAtoms() if a.GetAtomicNum() > 1]
    cand = [i for i in heavy if (not poly or probe_unit == "all" or units[i] == centre)]
    if elements:
        cand = [i for i in cand if symbols[i] in elements]
    groups = equivalence_classes(mh, cand) if merge_equivalent else [[i] for i in cand]
    sites = [dict(atom=g[0], members=g, element=symbols[g[0]], env=environment(mh, g[0]), multiplicity=len(g))
             for g in groups]
    return dict(smiles=smiles, polymer=poly, n_units=n_units if poly else 1, cap=cap if poly else None,
                charge=charge, symbols=symbols, coords=xyz.tolist(), geometry=ff, sites=sites,
                units=units + [None] * (len(symbols) - len(units)), mol=mh)


def svg(mol_h, highlight=None, size=(520, 360)):
    """2D drawing with atom indices of the heavy atoms."""
    from rdkit.Chem.Draw import rdMolDraw2D
    m = Chem.RemoveHs(mol_h)
    # indices of heavy atoms are unchanged by RemoveHs when H were appended by AddHs
    AllChem.Compute2DCoords(m)
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    o = d.drawOptions(); o.addAtomIndices = True
    hl = [i for i in (highlight or []) if i < m.GetNumAtoms()]
    d.DrawMolecule(m, highlightAtoms=hl)
    d.FinishDrawing()
    return d.GetDrawingText()
