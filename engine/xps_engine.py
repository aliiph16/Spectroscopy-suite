"""Core-level binding energies from first principles (PySCF).

Two levels of theory, both all-electron Kohn-Sham DFT with the scalar-relativistic X2C Hamiltonian:

  preview : one ground-state SCF.  BE_i ~ -<phi_i|F|phi_i> for the core orbital localised on atom i.
            Initial-state (Koopmans-like) picture: no core-hole relaxation, so absolute values are
            ~20-30 eV too low for 1s, but shifts between atoms of one element are roughly right.
  dscf    : Delta-SCF.  BE_i = E(N-1 electrons, hole in the core orbital of atom i) - E(N).
            One extra SCF per probed atom, the hole is kept with the maximum-overlap method.

The energies are vertical, gas-phase, vacuum-level referenced values for the isolated model molecule.
"""
import json, os, sys, time
import numpy as np

HARTREE_EV = 27.211386245988

PRESETS = {
    # name: (xc, basis on probed atoms, basis elsewhere, density fitting)
    "fast":     dict(xc="pbe",  probe_basis="unc-pcseg-1", env_basis="def2-svp",  df=True,
                     note="GGA, small basis. Minutes per atom on an oligomer. Shifts only."),
    "standard": dict(xc="r2scan", probe_basis="cc-pcvtz", env_basis="def2-svp", df=True,
                     note="r2SCAN meta-GGA, core-valence triple-zeta on probed atoms."),
    "accurate": dict(xc="scan", probe_basis="cc-pcvtz", env_basis="def2-tzvp", df=True,
                     note="SCAN meta-GGA, larger environment basis."),
}

L_OF = {"s": 0, "p": 1, "d": 2, "f": 3}


def log(msg, fh=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n"); fh.flush()


def build_mol(symbols, coords, probe_idx, probe_basis, env_basis, charge=0, spin=0):
    """Molecule with the core-flexible basis on probed atoms only (labelled e.g. 'C@p')."""
    from pyscf import gto
    probe = set(probe_idx)
    atoms, basis = [], {}
    for i, (s, xyz) in enumerate(zip(symbols, coords)):
        if i in probe:
            lab = f"{s}1"
            basis[lab] = probe_basis
        else:
            lab = s
            basis[s] = env_basis
        atoms.append((lab, tuple(float(x) for x in xyz)))
    heavy = {s: env_basis for s in set(symbols) if gto.charge(s) > 36}      # def2 sets hold valence only beyond Kr
    mol = gto.M(atom=atoms, basis=basis, ecp=heavy, charge=charge, spin=spin, unit="Angstrom", verbose=0)
    return mol


# Scalar-relativistic shift of the binding energy (eV), added when a heavy atom's core potential rules out X2C.
# Same numbers as levels.py of the XPS predictor.
REL_CORR = {("B", 1): 0.04, ("C", 1): 0.09, ("N", 1): 0.19, ("O", 1): 0.35, ("F", 1): 0.58,
            ("Si", 2): -0.01, ("P", 2): 0.00, ("S", 2): 0.02, ("Cl", 2): 0.06}


def _make_mf(mol, xc, df, unrestricted, max_memory, x2c=True):
    from pyscf import dft
    mf = dft.UKS(mol) if unrestricted else dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = 3
    mf.max_memory = max_memory
    if x2c:
        mf = mf.x2c()
    if df:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.conv_tol = 1e-8
    mf.max_cycle = 150
    return mf


def dft_optimise(symbols, xyz, xc="pbe", basis="def2-svp", charge=0, maxsteps=60, log=None):
    """Geometry optimisation with PySCF + geomeTRIC (density-fitted)."""
    from pyscf import gto, dft
    from pyscf.geomopt.geometric_solver import optimize
    mol = gto.M(atom=[(s, tuple(c)) for s, c in zip(symbols, xyz)], basis=basis, charge=charge, verbose=0)
    mf = dft.RKS(mol); mf.xc = xc; mf.grids.level = 2
    mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    eq = optimize(mf, maxsteps=maxsteps)
    return eq.atom_coords(unit="Angstrom")


def atomic_core_orbital(mol, atom_id, n, l):
    """AO-space vectors (nao, 2l+1) of the free-atom (n,l) orbital sitting on atom `atom_id`.

    The free atom is solved in the same basis as the atom carries in the molecule; the result is only
    used as a projector to find/localise the molecular core orbital, so it does not enter the energy.
    """
    from pyscf import gto, scf
    sym = mol.atom_symbol(atom_id)
    pure = mol.atom_pure_symbol(atom_id)
    nelec = gto.charge(pure)
    atm = gto.M(atom=[(pure, (0, 0, 0))], basis=mol._basis[sym], spin=nelec % 2, verbose=0)
    from pyscf.scf import atom_hf
    amf = atom_hf.AtomSphAverageRHF(atm) if hasattr(atom_hf, "AtomSphAverageRHF") else None
    if amf is None:
        raise RuntimeError("This PySCF version lacks spherically averaged atomic HF")
    amf.verbose = 0
    amf.kernel()
    c, e = amf.mo_coeff, amf.mo_energy
    # classify atomic orbitals by l from their AO content
    ao_l = np.array([lab[2] for lab in _ao_l_labels(atm)])
    S = atm.intor("int1e_ovlp")
    found = {}
    order = np.argsort(e)
    counts = {}
    picked = []
    for k in order:
        w = np.array([(c[ao_l == ll, k] @ S[np.ix_(ao_l == ll, ao_l == ll)] @ c[ao_l == ll, k]) for ll in range(4)])
        lk = int(np.argmax(w))
        counts.setdefault(lk, []).append(k)
    # principal quantum number: shells of given l appear in groups of (2l+1), n = l + 1 + group index
    ks = counts.get(l, [])
    g = n - l - 1
    sel = ks[g * (2 * l + 1):(g + 1) * (2 * l + 1)]
    if len(sel) != 2 * l + 1:
        raise ValueError(f"{pure} has no {n}{'spdf'[l]} orbital in this basis")
    p0, p1 = mol.aoslice_by_atom()[atom_id][2:]
    out = np.zeros((mol.nao, 2 * l + 1))
    out[p0:p1, :] = c[:, sel]
    return out


def _ao_l_labels(mol):
    labs = []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        for _ in range(mol.bas_nctr(ib)):
            for m in range(2 * l + 1):
                labs.append((mol.bas_atom(ib), ib, l))
    return labs


def localise_core(mol, mo_occ_coeff, atom_id, n, l, m_index=0):
    """Rotate the occupied orbitals so that one of them is the (n,l) core orbital of one atom.

    Returns (C_rot, weight): column 0 of C_rot is the localised core orbital, the other columns span the
    rest of the occupied space.  `weight` is the norm of the projection (1.0 = a pure atomic core orbital).
    """
    S = mol.intor("int1e_ovlp")
    phi = atomic_core_orbital(mol, atom_id, n, l)[:, m_index]
    v = mo_occ_coeff.T @ S @ phi                    # overlap of each occupied MO with the atomic orbital
    weight = float(v @ v)
    v = v / np.linalg.norm(v)
    # orthonormal basis of the occupied space with v as first vector
    q, _ = np.linalg.qr(np.column_stack([v, np.eye(len(v))]))
    q = q[:, :len(v)]
    if q[:, 0] @ v < 0:
        q[:, 0] *= -1
    return mo_occ_coeff @ q, weight


def _core_hole_occ(hole_S, n_alpha, n_beta):
    """Occupation rule for the core-ionised state: the alpha orbital that overlaps most with the initial
    hole orbital stays empty, every other orbital is filled from the bottom (aufbau)."""
    def get_occ(mo_energy=None, mo_coeff=None):
        occ = np.zeros((2, len(mo_energy[0])))
        h = int(np.argmax((hole_S @ mo_coeff[0]) ** 2))
        order = [k for k in np.argsort(mo_energy[0]) if k != h]
        occ[0, order[:n_alpha]] = 1.0
        occ[1, np.argsort(mo_energy[1])[:n_beta]] = 1.0
        return occ
    return get_occ


def _shell_hole_occ(shell_S, nocc):
    """One alpha electron taken evenly out of the 2l+1 orbitals that make up the core shell."""
    def get_occ(mo_energy=None, mo_coeff=None):
        k = len(shell_S); occ = np.zeros((2, len(mo_energy[0])))
        core = np.argsort(-np.sum((shell_S @ mo_coeff[0]) ** 2, axis=0))[:k]
        others = [i for i in np.argsort(mo_energy[0]) if i not in set(core)]
        occ[0, core] = (k - 1) / k; occ[0, others[:nocc - k]] = 1.0
        occ[1, np.argsort(mo_energy[1])[:nocc]] = 1.0
        return occ
    return get_occ


def _ionise(mol, mf0, p, symbols, a, n, l, mode, F, C, Cocc, nocc, e0, max_memory, fh):
    """One core hole on atom a. A p hole is spread evenly over px, py and pz. A hole in just one of them makes the answer
    depend on how the molecule is turned (0.2 eV for dimethyl sulfide) and often fails to converge."""
    t1 = time.time()
    Crot, w = localise_core(mol, Cocc, a, n, l)
    hole = Crot[:, 0]
    be_init = -float(hole @ F @ hole) * HARTREE_EV
    rec = dict(atom=a, element=symbols[a], n=n, l=l, localisation=w, be_orbital=be_init)
    if mode == "dscf":
        mo = np.array([np.hstack([Crot, C[:, nocc:]])] * 2)
        occ = np.zeros((2, mol.nao)); occ[:, :nocc] = 1.0
        occ[0, 0] = 0.0                                       # alpha hole in the localised core orbital
        S = mol.intor("int1e_ovlp")
        mf1 = _make_mf(mol, p["xc"], p["df"], True, max_memory, p.get("x2c", True))
        if p["df"]:
            mf1.with_df = mf0.with_df                        # reuse the fitted integrals
        phi = atomic_core_orbital(mol, a, n, l)
        mf1.get_occ = _core_hole_occ(hole @ S, nocc - 1, nocc) if l == 0 else _shell_hole_occ(phi.T @ S, nocc)
        mf1.conv_tol = 1e-7
        mf1.max_cycle = 40
        if l:                                                  # start from the shared hole as well
            shell, _ = np.linalg.qr(Cocc.T @ S @ phi); rest = np.linalg.svd(np.eye(nocc) - shell @ shell.T)[0][:, :nocc - 2 * l - 1]
            mo[0] = np.hstack([Cocc @ np.hstack([shell, rest]), C[:, nocc:]]); occ[0, :2 * l + 1] = 2 * l / (2 * l + 1)
        dm_start = mf1.make_rdm1(mo, occ)
        e1 = mf1.kernel(dm_start)
        attempts = 1
        if not mf1.converged:        # near-degenerate valence levels: restart with a large level shift
            mf1.level_shift, mf1.damp, mf1.diis_start_cycle, mf1.max_cycle = 0.5, 0.3, 4, 80
            e1 = mf1.kernel(dm_start)
            attempts = 2
        core_like = mf1.mo_energy[0] < mf1.mo_energy[0][mf1.mo_occ[0] > 0].max()
        ca = mf1.mo_coeff[0][:, (mf1.mo_occ[0] == 0) & core_like]      # empty orbitals below the HOMO
        hole_w = float(np.sum((ca.T @ S @ phi) ** 2)) if l == 0 else float(
            (1 - mf1.mo_occ[0][core_like]) @ np.sum((mf1.mo_coeff[0][:, core_like].T @ S @ phi) ** 2, axis=1))
        rel = REL_CORR.get((symbols[a], n), 0.0) if mol.has_ecp() else 0.0
        rec.update(be=float((e1 - e0) * HARTREE_EV) + rel, converged=bool(mf1.converged), hole_weight=hole_w,
                   scf_attempts=attempts,
                   e_ion=float(e1))
        log(f"atom {a:3d} {symbols[a]}{n}{'spdf'[l]}  dSCF BE = {rec['be']:.2f} eV   orbital {be_init:.2f}   "
            f"hole {hole_w:.2f}  conv {mf1.converged}  ({time.time()-t1:.0f} s)", fh)
    else:
        rec.update(be=None)
        log(f"atom {a:3d} {symbols[a]}{n}{'spdf'[l]}  orbital BE = {be_init:.2f} eV", fh)
    return rec


def run(symbols, coords, probes, preset="standard", mode="dscf", charge=0, max_memory=2500,
        progress=None, chk=None, overrides=None):
    """Compute core-level binding energies.

    probes : list of dicts {atom: index, n: 1, l: 0}
    chk    : path of a JSON file where finished atoms are stored so an interrupted run resumes
    Returns a dict with ground-state energy and one entry per probe.
    """
    from pyscf import lib
    p = dict(PRESETS[preset]); p.update(overrides or {})
    fh = open(progress, "a") if progress else None
    done = {}
    if chk and os.path.exists(chk):
        done = json.load(open(chk))
    probe_idx = sorted({q["atom"] for q in probes})
    mol = build_mol(symbols, coords, probe_idx, p["probe_basis"], p["env_basis"], charge=charge)
    if mol.has_ecp(): p["x2c"] = False
    log(f"{mol.natm} atoms, {mol.nao} basis functions, {mol.nelectron} electrons, {lib.num_threads()} threads, "
        f"{p['xc']} / {p['probe_basis']} (probed) / {p['env_basis']}", fh)
    t0 = time.time()
    mf0 = _make_mf(mol, p["xc"], p["df"], False, max_memory, p.get("x2c", True))
    e0 = mf0.kernel()
    if not mf0.converged:
        raise RuntimeError("Ground-state SCF did not converge")
    log(f"ground state E = {e0:.8f} Ha  ({time.time()-t0:.0f} s)", fh)
    nocc = mol.nelectron // 2
    C, eps = mf0.mo_coeff, mf0.mo_energy
    Cocc = C[:, :nocc]
    F = mf0.get_fock()
    out = dict(preset=preset, settings=p, mode=mode, e_ground=float(e0), nao=int(mol.nao),
               natm=int(mol.natm), probes=[])
    for q in probes:
        a, n, l = q["atom"], q["n"], q["l"]
        key = f"{a}:{n}{l}:{mode}"
        if key in done:
            out["probes"].append(done[key]); continue
        t1 = time.time()
        rec = _ionise(mol, mf0, p, symbols, a, n, l, mode, F, C, Cocc, nocc, e0, max_memory, fh)
        rec["seconds"] = time.time() - t1
        out["probes"].append(rec)
        if chk:
            done[key] = rec
            json.dump(done, open(chk, "w"))
    out["seconds"] = time.time() - t0
    return out
