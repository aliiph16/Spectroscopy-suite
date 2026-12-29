"""Quantum-chemistry back ends. Each returns a Result: optimised geometry, harmonic frequencies,
IR intensities (km/mol) and Cartesian normal modes.

xTB  : GFN2-xTB / GFN1-xTB semi-empirical tight binding, or the GFN-FF force field (seconds to minutes).
ORCA : DFT (B3LYP-D3, r2SCAN-3c, ...), analytic or numerical Hessian (minutes to hours).
"""
from dataclasses import dataclass, field
import hashlib, json, os, re, shutil, subprocess, tempfile, time
import numpy as np

from .structure import Structure

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONFIG = os.path.join(ROOT, "engine_paths.json")


@dataclass
class Result:
    symbols: list
    coords: np.ndarray           # optimised geometry, angstrom
    freqs: np.ndarray            # cm-1, unscaled; imaginary modes are negative
    intens: np.ndarray           # km/mol
    modes: np.ndarray            # (nmodes, natoms, 3) or empty
    method: str
    engine: str
    n_imag: int = 0
    seconds: float = 0.0
    log_tail: str = ""
    warnings: list = field(default_factory=list)

    def to_json(self):
        d = dict(self.__dict__)
        for k in ("coords", "freqs", "intens", "modes"):
            d[k] = np.asarray(d[k]).tolist()
        return d

    @staticmethod
    def from_json(d):
        d = dict(d)
        for k in ("coords", "freqs", "intens", "modes"):
            d[k] = np.array(d[k], dtype=float)
        return Result(**d)


# ---------------------------------------------------------------- locating executables
def load_paths():
    try:
        return json.load(open(CONFIG))
    except Exception:
        return {}


def save_path(engine, path):
    p = load_paths()
    p[engine] = path
    json.dump(p, open(CONFIG, "w"), indent=1)


def find_exe(engine):
    """engine: 'xtb' or 'orca'. Order: engine_paths.json, env var, bundled folder next to the app, PATH."""
    cands = [load_paths().get(engine), os.environ.get(engine.upper() + "_EXE")]
    for sub in (engine, engine + "-dist"):
        for exe in (engine + ".exe", engine):
            cands.append(os.path.join(ROOT, sub, "bin", exe))
            cands.append(os.path.join(ROOT, sub, exe))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return shutil.which(engine)


# ---------------------------------------------------------------- xTB
XTB_METHODS = {"GFN2-xTB": ["--gfn", "2"], "GFN1-xTB": ["--gfn", "1"], "GFN-FF (force field)": ["--gfnff"]}


def parse_vibspectrum(text):
    freqs, intens = [], []
    for line in text.splitlines():
        if line.startswith(("$", "#")) or not line.strip():
            continue
        p = line.split()
        try:                                     # columns: mode [symmetry] wavenumber intensity selection
            nums = [float(x) for x in p[1:] if re.fullmatch(r"-?\d+\.\d+", x)]
            f, i = nums[0], nums[1]
        except (ValueError, IndexError):
            continue
        freqs.append(f)
        intens.append(i)
    return np.array(freqs), np.array(intens)


def parse_g98(text, natoms):
    """Normal modes from the Gaussian-98-style file xtb writes. Returns (freqs, modes[nm, natoms, 3])."""
    lines = text.splitlines()
    freqs, modes = [], []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("Frequencies --"):
            fs = [float(x) for x in lines[i].split("--")[1].split()]
            j = i
            while not lines[j].lstrip().startswith("Atom"):
                j += 1
            block = np.array([[float(x) for x in lines[j + 1 + a].split()[2:]] for a in range(natoms)])
            for k, f in enumerate(fs):
                freqs.append(f)
                modes.append(block[:, 3 * k:3 * k + 3])
            i = j + natoms
        i += 1
    return np.array(freqs), np.array(modes)


def _read_xyz(text):
    L = text.splitlines()
    n = int(L[0].split()[0])
    sym = [l.split()[0] for l in L[2:2 + n]]
    xyz = np.array([[float(v) for v in l.split()[1:4]] for l in L[2:2 + n]])
    return sym, xyz


def run_xtb(s: Structure, method="GFN2-xTB", solvent=None, threads=None, exe=None, opt_level="tight",
            keep_dir=None, timeout=None):
    exe = exe or find_exe("xtb")
    if not exe:
        raise FileNotFoundError("xtb executable not found. Run setup_xtb_windows.bat or set its path in the sidebar.")
    threads = threads or os.cpu_count() or 1
    work = keep_dir or tempfile.mkdtemp(prefix="ftir_xtb_")
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OMP_STACKSIZE="2G")
    share = os.path.join(os.path.dirname(os.path.dirname(exe)), "share", "xtb")
    if os.path.isdir(share):
        env.setdefault("XTBPATH", share)
    base = [exe, "in.xyz", "--ohess", opt_level, "--chrg", str(s.charge), "--uhf", str(s.multiplicity - 1),
            "-P", str(threads)] + XTB_METHODS[method]
    if solvent:
        base += ["--alpb", solvent]
    xyz, t0, log, warns = s.to_xyz(), time.time(), "", []
    for attempt in range(3):                     # re-optimise along imaginary modes if xtb finds any
        for f in ("vibspectrum", "g98.out", "xtbopt.xyz", "xtbhess.xyz", "hessian", ".xtboptok"):
            fp = os.path.join(work, f)
            if os.path.exists(fp):
                os.remove(fp)
        open(os.path.join(work, "in.xyz"), "w").write(xyz)
        p = subprocess.run(base, cwd=work, env=env, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        log = p.stdout + "\n" + p.stderr
        open(os.path.join(work, "xtb.log"), "w", encoding="utf-8").write(log)
        if not os.path.exists(os.path.join(work, "vibspectrum")):
            raise RuntimeError("xtb did not finish. Last lines of its log:\n" + "\n".join(log.splitlines()[-25:]))
        distorted = os.path.join(work, "xtbhess.xyz")
        if os.path.exists(distorted) and attempt < 2:
            xyz = open(distorted).read()
            continue
        break
    sym, coords = _read_xyz(open(os.path.join(work, "xtbopt.xyz")).read())
    freqs, intens = parse_vibspectrum(open(os.path.join(work, "vibspectrum"), encoding="utf-8", errors="replace").read())
    gf, modes = parse_g98(open(os.path.join(work, "g98.out"), encoding="utf-8", errors="replace").read(), len(sym))
    keep = np.abs(freqs) > 1e-3                   # drop the 5-6 translations/rotations
    freqs, intens = freqs[keep], intens[keep]
    if len(gf) != len(freqs):
        modes = np.zeros((0, len(sym), 3))
        warns.append("Normal modes could not be matched to the frequency list; band assignments unavailable.")
    n_imag = int((freqs < 0).sum())
    if n_imag:
        warns.append(f"{n_imag} imaginary mode(s) remain after re-optimisation (lowest {freqs.min():.0f} cm-1): "
                     "the geometry is a saddle point, usually a floppy torsion. Bands above ~400 cm-1 are unaffected.")
    if method.startswith("GFN-FF"):
        warns.append("GFN-FF is a force field, not first principles: use it only as a quick preview.")
    return Result(sym, coords, freqs, intens, modes, method + (f" / ALPB({solvent})" if solvent else ""), "xtb",
                  n_imag, time.time() - t0, "\n".join(log.splitlines()[-15:]), warns)


# ---------------------------------------------------------------- ORCA
ORCA_METHODS = {
    # label: (simple-input keywords, typical harmonic scale factor)
    "B3LYP-D3(BJ)/def2-SVP": ("B3LYP D3BJ def2-SVP", 0.965),
    "B3LYP-D3(BJ)/def2-TZVP": ("B3LYP D3BJ def2-TZVP", 0.968),
    "r2SCAN-3c": ("r2SCAN-3c", 1.0),
    "PBE0-D3(BJ)/def2-TZVP": ("PBE0 D3BJ def2-TZVP", 0.955),
    "PBE-D3(BJ)/def2-SVP (cheap, good for metals)": ("PBE D3BJ def2-SVP", 0.99),
}


def orca_input(s: Structure, keywords, nprocs=1, maxcore_mb=2000, solvent=None, numfreq=False, extra=""):
    freq = "NumFreq" if numfreq else "Freq"
    cpcm = f" CPCM({solvent})" if solvent else ""
    lines = [f"! {keywords} TightOpt TightSCF {freq}{cpcm}",
             f"%pal nprocs {nprocs} end", f"%maxcore {maxcore_mb}"]
    if extra.strip():
        lines.append(extra.strip())
    lines.append(f"* xyz {s.charge} {s.multiplicity}")
    lines += [f"{a:2s} {x:16.8f} {y:16.8f} {z:16.8f}" for a, (x, y, z) in zip(s.symbols, s.coords)]
    lines.append("*")
    return "\n".join(lines) + "\n"


def parse_orca_ir(text):
    """IR SPECTRUM block of an ORCA output. Handles ORCA 5/6 (eps, Int columns) and ORCA 4 (T**2 in km/mol)."""
    idx = text.rfind("IR SPECTRUM")
    if idx < 0:
        raise ValueError("No IR SPECTRUM block in the ORCA output (did the frequency job finish?).")
    block = text[idx:idx + 400000].splitlines()
    new_format = any("Int" in l and "eps" in l for l in block[:8])
    modes_idx, freqs, intens = [], [], []
    started = False
    for l in block[1:]:
        m = re.match(r"\s*(\d+):\s+(-?\d+\.\d+)\s+(\S+)\s+(\S+)", l)
        if m:
            started = True
            modes_idx.append(int(m.group(1)))
            freqs.append(float(m.group(2)))
            intens.append(float(m.group(4) if new_format else m.group(3)))
        elif started and not l.strip():
            break
    return np.array(modes_idx), np.array(freqs), np.array(intens)


def parse_orca_hess(text, natoms):
    """Normal modes from an ORCA .hess file -> array (3N, natoms, 3), column k = mode k."""
    i = text.find("$normal_modes")
    if i < 0:
        raise ValueError("no $normal_modes")
    L = text[i:].splitlines()[2:]
    n = 3 * natoms
    M = np.zeros((n, n))
    r = 0
    while r < len(L):
        cols = L[r].split()
        if not cols or not all(c.isdigit() for c in cols):
            break
        cols = [int(c) for c in cols]
        for k in range(n):
            p = L[r + 1 + k].split()
            M[int(p[0]), cols] = [float(v) for v in p[1:]]
        r += n + 1
        if cols[-1] == n - 1:
            break
    return M.T.reshape(n, natoms, 3)


def parse_orca_job(out_text, hess_text=None, xyz_text=None, fallback: Structure = None, method="ORCA"):
    idx, freqs, intens = parse_orca_ir(out_text)
    warns = []
    if xyz_text:
        sym, coords = _read_xyz(xyz_text)
    elif fallback is not None:
        sym, coords = fallback.symbols, fallback.coords
        warns.append("Optimised geometry file not supplied: assignments use the input geometry.")
    else:
        raise ValueError("Need the optimised .xyz or the input structure.")
    modes = np.zeros((0, len(sym), 3))
    if hess_text:
        try:
            modes = parse_orca_hess(hess_text, len(sym))[idx]
        except Exception as e:
            warns.append(f"Could not read normal modes from the .hess file ({e}); band assignments unavailable.")
    n_imag = int((freqs < 0).sum())
    if n_imag:
        warns.append(f"{n_imag} imaginary mode(s): the geometry is not a true minimum.")
    if "ORCA TERMINATED NORMALLY" not in out_text:
        warns.append("ORCA output does not end with normal termination.")
    return Result(sym, coords, freqs, intens, modes, method, "orca", n_imag, 0.0,
                  "\n".join(out_text.splitlines()[-12:]), warns)


def run_orca(s: Structure, method="B3LYP-D3(BJ)/def2-SVP", nprocs=None, maxcore_mb=2000, solvent=None,
             numfreq=False, extra="", exe=None, keep_dir=None, timeout=None):
    exe = exe or find_exe("orca")
    if not exe:
        raise FileNotFoundError("ORCA executable not found. Set its full path in the sidebar "
                                "(ORCA must be called by full path for parallel runs).")
    nprocs = nprocs or 1
    work = keep_dir or tempfile.mkdtemp(prefix="ftir_orca_")
    os.makedirs(work, exist_ok=True)
    open(os.path.join(work, "job.inp"), "w").write(
        orca_input(s, ORCA_METHODS[method][0], nprocs, maxcore_mb, solvent, numfreq, extra))
    t0 = time.time()
    with open(os.path.join(work, "job.out"), "w", encoding="utf-8") as fo:
        subprocess.run([os.path.abspath(exe), "job.inp"], cwd=work, stdout=fo, stderr=subprocess.STDOUT, timeout=timeout)
    out = open(os.path.join(work, "job.out"), encoding="utf-8", errors="replace").read()
    rd = lambda f: open(os.path.join(work, f), errors="replace").read() if os.path.exists(os.path.join(work, f)) else None
    last = os.path.join(ROOT, "outputs", "last_orca_run")       # keep the key files where they are easy to find
    try:
        os.makedirs(last, exist_ok=True)
        for f in ("job.inp", "job.out", "job.hess", "job.xyz"):
            if os.path.exists(os.path.join(work, f)):
                shutil.copyfile(os.path.join(work, f), os.path.join(last, f))
    except OSError:
        pass
    try:
        r = parse_orca_job(out, rd("job.hess"), rd("job.xyz"), s, method + (f" / CPCM({solvent})" if solvent else ""))
    except ValueError as e:
        raise RuntimeError(f"{e}\nLast lines of the ORCA output ({work}):\n" + "\n".join(out.splitlines()[-25:]))
    r.seconds = time.time() - t0
    return r


# ---------------------------------------------------------------- cache
def cache_key(s: Structure, engine, method, solvent, extra=""):
    h = hashlib.sha1()
    h.update(json.dumps([s.symbols, np.round(s.coords, 4).tolist(), s.charge, s.multiplicity,
                         engine, method, solvent or "", extra]).encode())
    return h.hexdigest()[:16]


def cached_run(s, engine, method, solvent=None, cache_dir=None, **kw):
    cache_dir = cache_dir or os.path.join(ROOT, "outputs", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    fp = os.path.join(cache_dir, cache_key(s, engine, method, solvent, kw.get("extra", "")) + ".json")
    if os.path.exists(fp):
        return Result.from_json(json.load(open(fp))), True
    r = (run_xtb if engine == "xtb" else run_orca)(s, method=method, solvent=solvent, **kw)
    json.dump(r.to_json(), open(fp, "w"))
    return r, False
