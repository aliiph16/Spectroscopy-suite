"""Runs one calculation.   python dft_worker.py <task folder>

Needs only Python, numpy, PySCF, pyscf-properties and geomeTRIC, so the same file works in WSL and on a cluster.
  task.json     what to do (structure, kind, level, options)
  progress.log  live log
  result.json   written at the end (XPS keeps finished atoms in chk.json, so a killed job resumes)
  error.txt     only if it failed
"""
import json, os, subprocess, sys, time, traceback, warnings
warnings.filterwarnings("ignore")
if len(sys.argv) > 1 and os.path.exists(os.path.join(sys.argv[1], "task.json")):
    _t = json.load(open(os.path.join(sys.argv[1], "task.json"))).get("threads")
    if _t: os.environ.setdefault("OMP_NUM_THREADS", str(_t))
import numpy as np

EV, BOHR, NM = 27.211386245988, 0.529177210903, 1239.841984
AMU = 1822.888486209


def free_memory():
    """60% of what is free, in MB. On a cluster this is what Slurm granted."""
    if os.environ.get("SLURM_MEM_PER_NODE"): return int(int(os.environ["SLURM_MEM_PER_NODE"]) * 0.8)
    try: return max(2000, int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 6 // 10240)
    except (OSError, StopIteration): pass
    try: import psutil; return max(2000, int(psutil.virtual_memory().available * 0.6 / 2**20))                   # Windows and Mac
    except ImportError: return 4000


def steady_krylov():
    """PySCF 2.15.1 now and then stops with "Singular matrix" in the response equations (IR, Raman, NMR), depending on rounding.
    Its fallback for nearly parallel right-hand sides lacks the check that the main solver has. Solve them one by one then."""
    from pyscf.lib import linalg_helper as lh
    old = getattr(lh, "_per_rhs_refine", None)
    if old is None or getattr(old, "steady", False): return

    def refine(aop, b, xs, ax, innerprod, c, g, tol, lindep, max_cycle, dot, hermi, max_memory, verbose, restart):
        try: return old(aop, b, xs, ax, innerprod, c, g, tol, lindep, max_cycle, dot, hermi, max_memory, verbose, restart)
        except np.linalg.LinAlgError:
            return np.array([np.ravel(lh.krylov(aop, bk[None], tol=tol, max_cycle=max_cycle, dot=dot, lindep=lindep, hermi=hermi,
                                                max_memory=max_memory, verbose=verbose, restart=restart)) for bk in b])
    refine.steady = True; lh._per_rhs_refine = refine


class Task:
    def __init__(self, folder):
        self.dir = os.path.abspath(folder)
        self.t = json.load(open(os.path.join(self.dir, "task.json")))
        self.level, self.opt = self.t["level"], self.t.get("options", {})
        self.symbols, self.coords = self.t["symbols"], np.array(self.t["coords"], float)
        self.charge, self.spin = self.t["charge"], self.t["multiplicity"] - 1
        self.memory = self.t.get("memory_mb") or free_memory()
        self.start, self.notes = time.time(), []

    def log(self, msg):
        with open(os.path.join(self.dir, "progress.log"), "a") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")

    def note(self, msg):
        self.notes.append(msg); self.log(msg)

    def save(self, data, done=True):
        out = dict(data, notes=self.notes, done=done, seconds=time.time() - self.start, level=self.level, kind=self.t["kind"], calc=self.t.get("calc"))
        tmp = os.path.join(self.dir, "result.tmp")
        json.dump(out, open(tmp, "w"))
        os.replace(tmp, os.path.join(self.dir, "result.json"))

    def mol(self, basis=None, coords=None, spin=None, charge=None):
        from pyscf import gto
        steady_krylov()
        c = self.coords if coords is None else coords
        basis = basis or self.level["basis"]
        ecp = {s: "def2-svp" for s in set(self.symbols) if gto.charge(s) > 36 and "def2" in str(basis)}
        return gto.M(atom=[(s, tuple(x)) for s, x in zip(self.symbols, c)], basis=basis, ecp=ecp,
                     charge=self.charge if charge is None else charge, spin=self.spin if spin is None else spin,
                     unit="Angstrom", verbose=0, max_memory=self.memory)

    def mf(self, mol, xc=None, grid=3, tol=1e-9, fit=True, x2c=False):
        from pyscf import dft
        m = dft.UKS(mol) if mol.spin else dft.RKS(mol)
        m.xc = xc or self.level["xc"]
        m.grids.level = grid
        if x2c: m = m.x2c()
        if fit: m = m.density_fit(auxbasis="def2-universal-jkfit")
        m.conv_tol, m.max_cycle = tol, 150
        return m

    def scf(self, m, dm=None):
        """Three attempts, each more careful. Raises if none converges."""
        e = m.kernel(dm) if dm is not None else m.kernel()
        if not m.converged:
            self.log("SCF did not converge, retrying with a level shift")
            m.level_shift, m.damp = 0.3, 0.3
            e = m.kernel(m.make_rdm1()); m.level_shift, m.damp = 0, 0
        if not m.converged:
            self.log("retrying with the second-order solver")
            n = m.newton(); n.max_cycle = 60; n.kernel(m.mo_coeff, m.mo_occ)
            m.mo_coeff, m.mo_occ, m.mo_energy, m.e_tot, m.converged = n.mo_coeff, n.mo_occ, n.mo_energy, n.e_tot, n.converged
            e = m.e_tot
        if not m.converged: raise RuntimeError("The SCF did not converge after three attempts.")
        return e

    def optimise(self, xc=None, basis=None, spin=None, coords=None, maxsteps=100):
        """Geometry optimisation. Returns angstrom coordinates."""
        from pyscf.geomopt.geometric_solver import kernel as geo
        m = self.mf(self.mol(basis, coords, spin), xc, grid=3 if "scan" in str(xc or self.level["xc"]).lower() else 2, tol=1e-8)
        self.log(f"optimising the geometry with {xc or self.level['xc']}/{basis or self.level['basis']}")
        ok, mol = geo(m, maxsteps=maxsteps)
        if not ok: self.log(f"the optimisation stopped at {maxsteps} steps without meeting every criterion")
        return mol.atom_coords(unit="Angstrom"), bool(ok)

    def geometry(self):
        if self.level.get("opt"):
            keep = os.path.join(self.dir, "geometry.json")
            if os.path.exists(keep): return np.array(json.load(open(keep)))
            xc, basis = self.level["opt"]
            c, _ = self.optimise(xc, basis)
            json.dump(np.asarray(c).tolist(), open(keep, "w"))
            return np.asarray(c)
        return self.coords


# ------------------------------------------------------------------ IR and Raman
def field_gradient(task, mol, field, dm0):
    """Analytic gradient (Ha/bohr) in a uniform electric field."""
    m = task.mf(mol, tol=1e-11)
    h0, r = mol.intor("int1e_kin") + mol.intor("int1e_nuc"), mol.intor_symmetric("int1e_r", comp=3)
    if mol.has_ecp(): h0 = h0 + mol.intor("ECPscalar")
    h = h0 + np.einsum("x,xij->ij", field, r)
    m.get_hcore = lambda *a, **k: h
    task.scf(m, dm0)
    g = m.nuc_grad_method(); g.verbose = 0
    if hasattr(g, "grid_response"): g.grid_response = True
    de = g.kernel()
    dm = m.make_rdm1()
    dm = dm if dm.ndim == 2 else dm[0] + dm[1]
    irp = mol.intor("int1e_irp", comp=9).reshape(3, 3, mol.nao, mol.nao)        # <i| r_x d/dy |j>
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        de[a] -= 2 * np.einsum("x,xyij,ji->y", field, irp[:, :, :, p0:p1], dm[p0:p1])
        de[a] -= mol.atom_charge(a) * np.asarray(field)
    return de


def vib(task):
    from pyscf import hessian
    coords, ok = task.optimise()
    json.dump(np.asarray(coords).tolist(), open(os.path.join(task.dir, "geometry.json"), "w"))
    mol = task.mol(coords=coords)
    m = task.mf(mol, tol=1e-10); task.scf(m); dm = m.make_rdm1()
    n = mol.natm
    task.log(f"second derivatives, {n} atoms, {mol.nao} basis functions")
    try:
        H = m.Hessian(); H.verbose = 0; hess = H.kernel().transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    except (MemoryError, NotImplementedError) as e:
        task.log(f"analytic second derivatives not possible ({type(e).__name__}), using finite differences")
        hess, h = np.zeros((3 * n, 3 * n)), 0.005
        for k in range(3 * n):
            g = []
            for s in (1, -1):
                c = mol.atom_coords().copy(); c[k // 3, k % 3] += s * h
                mm = task.mf(mol.set_geom_(c, unit="Bohr", inplace=False), tol=1e-10); task.scf(mm, dm)
                g.append(mm.nuc_grad_method().kernel().ravel())
            hess[k] = (g[0] - g[1]) / (2 * h)
    hess = 0.5 * (hess + hess.T)
    raman = task.opt.get("raman", True)
    F = 0.002
    task.log("dipole" + (" and polarizability" if raman else "") + " derivatives from gradients in small electric fields")
    E = np.eye(3) * F
    plus, minus = [field_gradient(task, mol, e, dm) for e in E], [field_gradient(task, mol, -e, dm) for e in E]
    dmu = -np.array([(p - q) / (2 * F) for p, q in zip(plus, minus)]).reshape(3, 3 * n)     # d mu_i / d R
    dal = None
    if raman:
        zero = field_gradient(task, mol, np.zeros(3), dm)
        dal = np.zeros((3, 3, 3 * n))
        for i in range(3): dal[i, i] = -((plus[i] + minus[i] - 2 * zero) / F**2).ravel()
        for i, j in ((0, 1), (0, 2), (1, 2)):
            pp, mm_ = field_gradient(task, mol, E[i] + E[j], dm), field_gradient(task, mol, -E[i] - E[j], dm)
            d = pp + mm_ - plus[i] - minus[i] - plus[j] - minus[j] + 2 * zero
            dal[i, j] = dal[j, i] = -(d / (2 * F**2)).ravel()
    mass = np.repeat(mol.atom_mass_list(isotope_avg=True), 3) * AMU
    x = mol.atom_coords(); x = x - np.average(x, axis=0, weights=mass[::3])
    tr = [np.sqrt(mass) * np.tile(np.eye(3)[k], n) for k in range(3)]
    tr += [np.sqrt(mass) * np.cross(np.eye(3)[k], x).ravel() for k in range(3)]
    u, s, _ = np.linalg.svd(np.array(tr).T, full_matrices=False); u = u[:, s > 1e-6 * s[0]]
    P = np.eye(3 * n) - u @ u.T
    w2, L = np.linalg.eigh(P @ (hess / np.sqrt(np.outer(mass, mass))) @ P)
    drop = np.argsort(np.abs(u.T @ L).max(axis=0))[::-1][:u.shape[1]]
    keep = np.setdiff1d(np.arange(3 * n), drop)
    w2, L = w2[keep], L[:, keep]
    freq = np.sign(w2) * np.sqrt(np.abs(w2)) * 219474.6313632
    cart = L / np.sqrt(mass)[:, None]                                    # d R / d Q, a.u.
    amu = np.sqrt(AMU)
    dq = dmu @ cart * amu                                                # e / sqrt(amu)
    ir = (dq**2).sum(0) * 974.8801                                       # km/mol, (e/sqrt amu)^2 -> km/mol
    out = dict(freqs=freq.tolist(), ir=ir.tolist(), coords=np.asarray(coords).tolist(),
               modes=cart.T.reshape(-1, n, 3).tolist(), expected=len(freq), optimised=ok)
    if raman:
        aq = np.einsum("ijk,km->ijm", dal, cart) * amu * BOHR**2         # A^2/sqrt(amu)
        iso = np.einsum("iim->m", aq) / 3
        an2 = 0.5 * ((aq[0, 0] - aq[1, 1])**2 + (aq[1, 1] - aq[2, 2])**2 + (aq[2, 2] - aq[0, 0])**2
                     + 6 * (aq[0, 1]**2 + aq[0, 2]**2 + aq[1, 2]**2))
        out["raman"] = (45 * iso**2 + 7 * an2).tolist()                  # A^4/amu
    task.save(out)


# ------------------------------------------------------------------ excited states
def tda(task, m, nstates, occ=None, tol=1e-5):
    """Singlet (or spin-conserving) TDA states with density fitting. `occ` limits the occupied orbitals, one list per
    spin, which gives core excitations. Exchange is built from transition amplitudes, so cost grows slowly.
    Returns energies (eV), oscillator strengths, converged flags."""
    from pyscf import lib, dft
    mol, ni = m.mol, m._numint
    two = np.ndim(m.mo_occ) == 2
    C, O, En = (m.mo_coeff, m.mo_occ, m.mo_energy) if two else ([m.mo_coeff], [m.mo_occ], [m.mo_energy])
    pick = [np.where(o > 0)[0] if occ is None else np.array(occ[s], int) for s, o in enumerate(O)]
    Co, Cv = [C[s][:, pick[s]] for s in range(len(C))], [C[s][:, O[s] == 0] for s in range(len(C))]
    gap = [En[s][O[s] == 0][None, :] - En[s][pick[s]][:, None] for s in range(len(C))]
    shape = [g.shape for g in gap]; cut = np.cumsum([0] + [a * b for a, b in shape])
    diag = np.concatenate([g.ravel() for g in gap])
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(m.xc, mol.spin)
    grid = dft.gen_grid.Grids(mol); grid.level = 1; grid.build()
    rho0, vxc, fxc = ni.cache_xc_kernel(mol, grid, m.xc, m.mo_coeff, m.mo_occ, 1 if two else 0)
    nao, spin2 = mol.nao, 1.0 if two else 2.0

    def blocks(om):
        if om:
            with m.with_df.range_coulomb(om) as d: yield from d.loop(160)
        else: yield from m.with_df.loop(160)

    def exchange(X, om):                                    # sum_jb (ij|ab) X_jb for every trial vector
        out = [np.zeros_like(x) for x in X]
        for L in blocks(om):
            L = lib.unpack_tril(np.asarray(L))
            for s in range(len(C)):
                no, W = Co[s].shape[1], np.einsum("xjb,mb->mxj", X[s], Cv[s], optimize=True)
                nx = X[s].shape[0]
                U = lib.dot(L.reshape(-1, nao), W.reshape(nao, -1)).reshape(-1, nao, nx, no)   # P m x j
                Bo = lib.dot(L.reshape(-1, nao), Co[s]).reshape(-1, nao, no)
                Bij = np.einsum("mi,Pmj->Pij", Co[s], Bo, optimize=True)
                T = lib.dot(Bij.transpose(1, 0, 2).reshape(no, -1), U.transpose(0, 3, 1, 2).reshape(-1, nao * nx))
                out[s] += np.einsum("imx,ma->xia", T.reshape(no, nao, nx), Cv[s], optimize=True)
        return out

    def apply(zs):
        zs = np.asarray(zs); nx = len(zs)
        X = [zs[:, cut[s]:cut[s + 1]].reshape(nx, *shape[s]) for s in range(len(C))]
        dm = [spin2 * np.einsum("xia,pa,qi->xpq", X[s], Cv[s], Co[s], optimize=True) for s in range(len(C))]
        tot = sum(dm); vj = m.with_df.get_jk(0.5 * (tot + tot.transpose(0, 2, 1)), hermi=1, with_k=False)[0].reshape(nx, nao, nao)
        if two: vx = ni.nr_uks_fxc(mol, grid, m.xc, None, np.array(dm), 0, 0, rho0, vxc, fxc).reshape(2, nx, nao, nao)
        else: vx = [ni.nr_rks_fxc(mol, grid, m.xc, None, dm[0], 0, 0, rho0, vxc, fxc).reshape(nx, nao, nao)]
        K = [np.zeros_like(x) for x in X]
        if abs(hyb) > 1e-10: K = [a + hyb * b for a, b in zip(K, exchange(X, 0))]
        if omega and abs(alpha - hyb) > 1e-10: K = [a + (alpha - hyb) * b for a, b in zip(K, exchange(X, omega))]
        out = [gap[s] * X[s] + np.einsum("xpq,pa,qi->xia", vj + vx[s], Cv[s], Co[s], optimize=True) - K[s] for s in range(len(C))]
        return np.hstack([o.reshape(nx, -1) for o in out])

    nstates = min(nstates, diag.size)
    order = np.argsort(diag)[:min(diag.size, nstates + 8)]
    guess = np.zeros((len(order), diag.size)); guess[np.arange(len(order)), order] = 1
    pre = lambda r, e, *a: r / np.where(abs(diag - e) < 1e-3, 1e-3, diag - e)
    conv, e, x = lib.davidson1(lambda z: list(apply(z)), list(guess), pre, tol=tol**2 * 10, tol_residual=tol**0.5 * 0.3 if tol > 1e-5 else 1e-3,
                               nroots=nstates, max_cycle=60, max_space=12 * nstates, verbose=0)
    r = mol.intor_symmetric("int1e_r", comp=3); f = []
    d = [np.einsum("kpq,pi,qa->kia", r, Co[s], Cv[s], optimize=True) for s in range(len(C))]
    for ek, xk in zip(e, x):
        t = sum((d[s] * xk[cut[s]:cut[s + 1]].reshape(shape[s])).sum((1, 2)) for s in range(len(C)))
        f.append(float(2 / 3 * ek * (t**2).sum() * spin2))
    return np.array(e) * EV, np.array(f), np.atleast_1d(conv)


def excited(task):
    mol = task.mol(coords=task.geometry())
    m = task.mf(mol); task.scf(m)
    ns = task.opt.get("states", 30)
    task.log(f"{ns} excited states, {mol.natm} atoms, {mol.nao} basis functions")
    e, f, c = tda(task, m, ns)
    task.save(dict(energies=e[c].tolist(), f=f[c].tolist(), expected=len(e), alpha=static_alpha(m), natm=mol.natm))


def static_alpha(m):
    """Isotropic static polarizability (bohr^3) from finite fields on the dipole."""
    mol, F, a = m.mol, 0.002, []
    r, h0 = mol.intor_symmetric("int1e_r", comp=3), m.get_hcore()
    for k in range(3):
        d = []
        for s in (1, -1):
            n = m.copy(); n.get_hcore = lambda *x, _h=h0 + s * F * r[k], **y: _h
            n.kernel(m.make_rdm1()); d.append(n.dip_moment(unit="AU", verbose=0)[k])
        a.append((d[0] - d[1]) / (2 * F) * -1)
    return float(abs(np.mean(a)))


# ------------------------------------------------------------------ core levels
def core_mos(mol, m, element):
    """Occupied orbitals that are the 1s of `element`, as (spin, index)."""
    lab = [(i, l[0]) for i, l in enumerate(mol.ao_labels(fmt=None)) if l[1].rstrip("0123456789") == element and l[2] == "1s"]
    S = mol.intor("int1e_ovlp"); out = []
    C = m.mo_coeff if np.ndim(m.mo_occ) == 2 else [m.mo_coeff]
    occ = m.mo_occ if np.ndim(m.mo_occ) == 2 else [m.mo_occ]
    en = m.mo_energy if np.ndim(m.mo_occ) == 2 else [m.mo_energy]
    n = sum(1 for a in range(mol.natm) if mol.atom_pure_symbol(a) == element)
    ao = [i for i, _ in lab]
    for s in range(len(C)):
        w = [((S[ao] @ C[s][:, k])**2).sum() if occ[s][k] > 0 else -1 for k in range(C[s].shape[1])]
        out.append(sorted(np.argsort(w)[::-1][:n].tolist()))
    return out


def nexafs(task):
    el = task.opt["element"]
    from pyscf import gto
    basis = {s: task.level["basis"] for s in set(task.symbols)}; basis[el] = task.level["probe_basis"]
    mol = task.mol(basis, task.geometry()); m = task.mf(mol); task.scf(m)
    core = core_mos(mol, m, el)
    ns = min(task.opt.get("states", 12) * len(core[0]), 400)
    task.log(f"{el} K-edge, {len(core[0])} atoms, {ns} states, {mol.nao} basis functions")
    e, f, c = tda(task, m, ns, core, tol=1e-4)
    task.save(dict(energies=e[c].tolist(), f=f[c].tolist(),
                   element=el, expected=len(e)))


def ground(task):
    """Occupied orbital energies for valence photoemission, and one-electron X-ray emission."""
    mol = task.mol(coords=task.geometry()); m = task.mf(mol); task.scf(m)
    two = np.ndim(m.mo_occ) == 2
    C, occ, en = (m.mo_coeff, m.mo_occ, m.mo_energy) if two else ([m.mo_coeff], [m.mo_occ], [m.mo_energy])
    val, xes, cores = [], {}, {}
    dip = mol.intor_symmetric("int1e_r", comp=3)
    for s in range(len(C)):
        val += (np.asarray(en[s])[occ[s] > 0] * EV).tolist()
    for el in sorted(set(task.symbols) & {"C", "N", "O", "F"}):
        core = core_mos(mol, m, el); x, y = [], []
        cores[el] = [float(en[s][c] * EV) for s in range(len(C)) for c in core[s]]
        for s in range(len(C)):
            v = [k for k in np.where(occ[s] > 0)[0] if en[s][k] * EV > -60 and k not in core[s]]
            for c in core[s]:
                t = np.einsum("i,xij,jv->xv", C[s][:, c], dip, C[s][:, v])
                de = np.asarray(en[s])[v] - en[s][c]
                x += (de * EV).tolist(); y += ((t**2).sum(0) * de**3).tolist()
        xes[el] = [x, y]
    task.save(dict(levels=val, weight=1.0 if two else 2.0, xes=xes, cores=cores, expected=len(val)))


def xps(task):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import xps_engine as engine                          # the XPS predictor's engine.py, unchanged
    if task.spin: raise RuntimeError("XPS by delta-SCF is set up for closed-shell structures only.")
    coords, chk = task.geometry(), os.path.join(task.dir, "chk.json")      # finished atoms are kept there
    probes = [dict(atom=s["atom"], n=s["n"], l=s["l"]) for s in task.opt["sites"]]
    r = engine.run(task.symbols, coords, probes, preset=task.level["preset"], charge=task.charge,
                   max_memory=task.memory, progress=os.path.join(task.dir, "progress.log"), chk=chk)
    out = [dict(s, be=p["be"], converged=p["converged"] and p["hole_weight"] > 0.5) for s, p in zip(task.opt["sites"], r["probes"])]
    task.save(dict(sites=out, expected=len(out)))


# ------------------------------------------------------------------ magnetic resonance
TMS = [["C", -0.4085, -1.2132, -1.4163], ["Si", -0.0, 0.0, 0.0], ["C", 0.0082, 1.786, -0.6744], ["C", -1.3184, -0.1562, 1.3719], ["C", 1.7188, -0.4166, 0.7188], ["H", -1.3824, -1.0035, -1.8486], ["H", -0.4213, -2.2409, -1.0659], ["H", 0.3239, -1.1498, -2.2155], ["H", 0.2378, 2.5034, 0.1078], ["H", -0.9573, 2.056, -1.0918], ["H", 0.749, 1.9097, -1.4586], ["H", -2.3105, 0.0747, 0.9956], ["H", -1.3495, -1.1627, 1.7783], ["H", -1.1154, 0.5222, 2.1951], ["H", 1.7488, -1.4284, 1.1122], ["H", 2.494, -0.3373, -0.0374], ["H", 1.9829, 0.2565, 1.529]]

REFS = {"F": ["CFCl3", [["F", -0.0039, -0.0261, 1.4078], ["C", -0.0002, -0.0013, 0.0707], ["Cl", 1.5184, -0.71, -0.5019], ["Cl", -1.38, -0.9448, -0.5144], ["Cl", -0.1343, 1.6822, -0.4622]]], "N": ["nitromethane", [["C", -0.6292, -0.0856, -0.0134], ["N", 0.8266, 0.1084, -0.0046], ["O", 1.5101, -0.8642, 0.1945], ["O", 1.2334, 1.2292, -0.181], ["H", -0.9957, 0.0486, 1.0047], ["H", -0.8565, -1.097, -0.3425], ["H", -1.0888, 0.6605, -0.6577]]]}


def nmr(task):
    """Isotropic shieldings. With options.reference the standards (TMS, and CFCl3 or nitromethane if needed) are calculated in the same job, at the same level."""
    if task.spin: raise RuntimeError("NMR shieldings are set up for closed-shell structures only.")
    out = dict(sigma=shieldings(task, task.geometry()), expected=len(task.symbols))
    if task.opt.get("reference"):
        keep = task.symbols, task.charge
        task.symbols, task.charge = [t[0] for t in TMS], 0
        task.log("now the TMS reference")
        c = np.array([t[1:] for t in TMS])
        if task.level.get("opt"): c, _ = task.optimise(*task.level["opt"], coords=c)
        s = shieldings(task, c)
        out["reference"] = {el: float(np.mean([v for v, t in zip(s, TMS) if t[0] == el])) for el in ("H", "C", "Si")}
        for el, (name, ref) in REFS.items():
            if el not in keep[0]: continue
            task.log(f"now the {name} reference"); task.symbols = [t[0] for t in ref]; c = np.array([t[1:] for t in ref])
            if task.level.get("opt"): c, _ = task.optimise(*task.level["opt"], coords=c)
            out["reference"][el] = float(np.mean([v for v, t in zip(shieldings(task, c), ref) if t[0] == el]))
        task.symbols, task.charge = keep
    task.save(out)


def shieldings(task, coords):
    mol = task.mol(coords=coords)
    guess = task.mf(mol, tol=1e-7); task.scf(guess)                     # cheap start, then exact integrals
    m = task.mf(mol, fit=False); task.scf(m, guess.make_rdm1())
    task.log(f"shieldings of {mol.natm} nuclei, {mol.nao} basis functions")
    if os.environ.get("SUITE_EXTRA"):                      # the installed app carries this module itself
        import pyscf; pyscf.__path__.append(os.path.join(os.environ["SUITE_EXTRA"], "pyscf"))
    from pyscf.prop.nmr import rks
    from pyscf.dft import numint
    loop = numint.NumInt.block_loop                     # pyscf-properties asks for block sizes that newer PySCF refuses
    def patched(self, *a, **k):
        if k.get("blksize"): k["blksize"] = max(k["blksize"] // numint.BLKSIZE, 1) * numint.BLKSIZE
        k.pop("buf", None); return loop(self, *a, **k)
    numint.NumInt.block_loop = patched
    from pyscf.prop.nmr import rhf
    def gen_vind(mf, C, occ):                           # same reason: the solver now sends one direction at a time
        resp, o = mf.gen_response(singlet=True, hermi=2), C[:, occ > 0]
        def vind(x):
            d = np.array([C @ (y * 2) @ o.T for y in x.reshape(-1, C.shape[1], o.shape[1])])
            return np.einsum("xpq,pi,qj->xij", resp(d - d.transpose(0, 2, 1)), C, o, optimize=True).ravel()
        return vind
    rhf.gen_vind = gen_vind
    calc = rks.NMR(m); calc.verbose = 0; calc.cphf = True
    s = np.asarray(calc.kernel())
    return [float(np.trace(x) / 3) for x in s]


def epr(task):
    """Isotropic hyperfine couplings from the spin density at each nucleus (Fermi contact)."""
    from pyscf.data import nist
    from pyscf.dft import numint
    if not task.spin: raise RuntimeError("This structure has no unpaired electron, so it has no EPR spectrum. Choose a radical.")
    basis = {}
    from pyscf import gto
    for s in set(task.symbols):
        try: gto.basis.load(task.level["basis"], s); basis[s] = task.level["basis"]
        except Exception:
            basis[s] = "def2-tzvp"; task.note(f"{s} uses def2-TZVP, because {task.level['basis']} does not cover it")
    mol = task.mol(basis, task.geometry()); m = task.mf(mol, tol=1e-10, fit=True); task.scf(m)
    dm = m.make_rdm1(); ao = numint.eval_ao(mol, mol.atom_coords())
    rho = np.einsum("pi,ij,pj->p", ao, dm[0] - dm[1], ao)                # bohr^-3
    G = {"H": (5.58569468, "1H"), "C": (1.4048236, "13C"), "N": (0.40376100, "14N"), "F": (5.257736, "19F"),
         "P": (2.26320, "31P"), "O": (-0.757516, "17O"), "S": (0.4292141, "33S"), "Cl": (0.5479162, "35Cl")}
    # A(MHz) = (8 pi/3) (g_e/g_e) g_e mu_B g_N mu_N rho / (2S) ; 1420.4 MHz for the H atom fixes the constant
    k = 1420.405752 / (5.58569468 * (1 / np.pi) * 0.99946)
    S2 = m.spin_square()[0]; ideal = task.spin / 2 * (task.spin / 2 + 1)
    A = [float(k * G[s][0] * r / task.spin) if s in G else None for s, r in zip(task.symbols, rho)]
    task.save(dict(A_MHz=A, isotope=[G[s][1] if s in G else None for s in task.symbols], spin_square=float(S2),
                   spin_ideal=ideal, expected=len(A), symbols=task.symbols))


def triplet(task):
    """Lowest triplet: relax it, then the vertical drop to the ground state at that geometry."""
    if task.spin: raise RuntimeError("Phosphorescence is set up for closed-shell structures only.")
    s0, _ = task.optimise(coords=task.geometry())            # same method for both states, or the difference is biased
    e_s0 = task.scf(task.mf(task.mol(coords=s0)))
    t1, ok = task.optimise(spin=2, coords=s0)
    mt = task.mf(task.mol(coords=t1, spin=2)); e_t1 = task.scf(mt)
    e_v = task.scf(task.mf(task.mol(coords=t1)))
    task.save(dict(vertical=float((e_t1 - e_v) * EV), adiabatic=float((e_t1 - e_s0) * EV),
                   spin_square=float(mt.spin_square()[0]), expected=1, optimised=ok))


# ------------------------------------------------------------------ fast UV-Vis with sTDA
# Twice the atomic hardness in hartree, H to Rn (Ghosh and Islam, 2010), as used by Grimme, J. Chem. Phys. 138, 244104 (2013)
HARDNESS = [.4726, .9220, .1745, .2570, .3395, .4220, .5044, .5869, .6693, .7519, .1796, .2216, .2635, .3054, .3473, .3892, .4312, .4731,
            .1711, .2028, .2101, .2174, .2247, .2320, .2393, .2467, .2540, .2613, .2686, .2759, .3076, .3393, .3724, .4027, .4345, .4661,
            .1559, .1865, .1936, .2006, .2077, .2148, .2218, .2289, .2360, .2431, .2501, .2572, .2878, .3185, .3491, .3798, .4104, .4411,
            .0502, .0676, .0850, .1025, .1199, .1373, .1548, .1722, .1896, .2070, .2245, .2419, .2593, .2768, .2942, .3116, .3290, .3459,
            .3639, .3813, .3988, .4161, .4336, .4510, .4685, .4858, .1253, .1427, .1601, .1776, .1950, .2124]


def simple_tda(m, max_ev=8.0, ax=0.38, beta=1.86, alpha=0.90, limit=5000):
    """Simplified Tamm-Dancoff states (Grimme 2013) from a finished closed-shell SCF. The integrals are point charges on the
    atoms, so this takes seconds. Defaults are the published ones for CAM-B3LYP. Returns energies (eV) and oscillator strengths."""
    from scipy.linalg import eigh
    mol = m.mol; C, e = m.mo_coeff, m.mo_energy; o = np.where(m.mo_occ > 0)[0]; v = np.where(m.mo_occ == 0)[0]
    w, u = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp")); L = (u * np.sqrt(w)) @ u.T @ C          # Loewdin orbitals
    top = max_ev / EV; reach = 2 * (1 + 0.8 * ax) * top                             # orbitals that can matter in this range
    o, v = o[e[o] > e[v[0]] - reach], v[e[v] < e[o[-1]] + reach]
    eta = np.array([HARDNESS[mol.atom_charge(a) + mol.atom_nelec_core(a) - 1] for a in range(mol.natm)])
    eta = 0.5 * (eta[:, None] + eta[None, :]); r = mol.atom_coords(); r = np.linalg.norm(r[:, None] - r[None], axis=2)
    gj = (r**beta + (ax * eta)**-beta)**(-1 / beta); gk = (r**alpha + eta**-alpha)**(-1 / alpha)
    ao = [slice(p0, p1) for _, _, p0, p1 in mol.aoslice_by_atom()]
    q = lambda a, b: np.array([L[s][:, a].T @ L[s][:, b] for s in ao])              # charges of orbital pairs, atom by atom
    qoo, qvv, qov = q(o, o), q(v, v), q(o, v)
    J, K = np.einsum("AB,Bab->Aab", gj, qvv), np.einsum("AB,Bia->Aia", gk, qov)
    gap = e[v][None, :] - e[o][:, None]
    diag = gap + 2 * np.einsum("Aia,Aia->ia", qov, K) - np.einsum("Aii,Aaa->ia", qoo, J)
    i, a = np.unravel_index(np.argsort(diag, axis=None)[:limit], diag.shape);
    if not len(i): return np.zeros(0), np.zeros(0)
    A = 2 * qov[:, i, a].T @ K[:, i, a]
    for n in range(len(i)): A[n] -= np.einsum("Aj,Aj->j", qoo[:, i[n], i], J[:, a[n], a])
    A[np.diag_indices(len(i))] += gap[i, a]
    x, X = eigh(A, subset_by_value=(0, top)); d = mol.intor_symmetric("int1e_r", comp=3)
    t = np.sqrt(2) * np.einsum("kpq,pi,qa->kia", d, C[:, o], C[:, v], optimize=True)[:, i, a] @ X
    return x * EV, 2 / 3 * x * (t**2).sum(0)


def stda(task):
    home = os.path.expanduser(task.opt.get("bin", "~/stda"))
    if not sys.platform.startswith("linux") or not os.path.exists(os.path.join(home, "stda")):      # the xTB version exists for Linux only
        m = task.mf(task.mol(basis="def2-svp"), "camb3lyp", grid=1, tol=1e-7); task.log("CAM-B3LYP orbitals for the fast UV-Vis"); task.scf(m)
        x, f = simple_tda(m, task.opt.get("max_ev", 9))
        task.note("The sTDA-xTB program exists for Linux only, so this used sTDA with CAM-B3LYP/def2-SVP orbitals.")
        return task.save(dict(energies=x.tolist(), f=f.tolist(), expected=len(x), alpha=task.opt.get("alpha")))
    with open(os.path.join(task.dir, "mol.xyz"), "w") as f:
        f.write(f"{len(task.symbols)}\n\n" + "\n".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(task.symbols, task.coords)))
    env = dict(os.environ, XTB4STDAHOME=home, OMP_STACKSIZE="1G")
    go = lambda a: subprocess.run(a, cwd=task.dir, env=env, capture_output=True, text=True)
    a = go([os.path.join(home, "xtb4stda"), "mol.xyz", "-chrg", str(task.charge), "-uhf", str(task.spin)])
    if not os.path.exists(os.path.join(task.dir, "wfn.xtb")): raise RuntimeError("xtb4stda failed:\n" + (a.stdout + a.stderr)[-800:])
    b = go([os.path.join(home, "stda"), "-xtb", "-e", str(task.opt.get("max_ev", 8))])
    f = os.path.join(task.dir, "tda.dat")
    if not os.path.exists(f): raise RuntimeError("stda failed:\n" + (b.stdout + b.stderr)[-800:])
    e, s, on = [], [], False
    for l in open(f):
        if l.strip().upper().startswith("DATXY"): on = True; continue
        p = l.split()
        if on and len(p) >= 3: e.append(float(p[1])); s.append(float(p[2]))
    task.save(dict(energies=e, f=s, expected=len(e), alpha=task.opt.get("alpha")))


KINDS = dict(vib=vib, excited=excited, nexafs=nexafs, ground=ground, xps=xps, nmr=nmr, epr=epr, triplet=triplet, stda=stda)


def main(folder):
    task = Task(folder); err = os.path.join(task.dir, "error.txt")
    if os.path.exists(err): os.remove(err)
    try:
        task.log(f"start: {task.t['kind']}, level {task.level}")
        KINDS[task.t["kind"]](task)
        task.log(f"finished in {time.time() - task.start:.0f} s")
    except Exception as e:
        open(err, "w").write(f"{e}\n\n{traceback.format_exc()}"); task.log(f"failed: {e}"); sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
