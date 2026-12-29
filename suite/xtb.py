"""Fast methods that run xTB directly on this PC: geometry, Raman, valence levels, lowest triplet."""
from __future__ import annotations
import json, os, re, shutil, subprocess, tempfile, time
import numpy as np
from . import ir                                                   # puts suite/vendor on the path
from ftir_predictor.engines import _read_xyz, find_exe, parse_vibspectrum, parse_g98
from .core import Species

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _call(sp: Species, args, coords=None, spin=None, keep=("xtbopt.xyz",), cancel=None):
    """Runs xtb once in a scratch folder. Returns (log, {file: text})."""
    exe = find_exe("xtb")
    if not exe: raise RuntimeError(ir.ready())
    work = tempfile.mkdtemp(prefix="suite_xtb_")
    try:
        n = os.environ.get("SUITE_THREADS") or str(os.cpu_count() or 1)
        env = dict(os.environ, OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OMP_STACKSIZE="2G")
        share = os.path.join(os.path.dirname(os.path.dirname(exe)), "share", "xtb")
        if os.path.isdir(share): env.setdefault("XTBPATH", share)
        c = sp.coords if coords is None else coords
        with open(os.path.join(work, "in.xyz"), "w") as f:
            f.write(f"{len(sp.symbols)}\n\n" + "".join(f"{s} {x:.8f} {y:.8f} {z:.8f}\n" for s, (x, y, z) in zip(sp.symbols, c)))
        uhf = sp.multiplicity - 1 if spin is None else spin
        log = os.path.join(work, "log.txt")
        with open(log, "w") as out:
            p = subprocess.Popen([exe, "in.xyz", *args, "--chrg", str(sp.charge), "--uhf", str(uhf)], cwd=work, env=env,
                                 stdout=out, stderr=subprocess.STDOUT, creationflags=FLAGS)
            while p.poll() is None:
                if cancel and cancel(): p.kill(); p.wait(); raise RuntimeError("Stopped.")
                time.sleep(0.1)
        text = open(log, encoding="utf-8", errors="replace").read()
        got = {k: open(os.path.join(work, k), encoding="utf-8", errors="replace").read() for k in keep if os.path.exists(os.path.join(work, k))}
    finally: shutil.rmtree(work, ignore_errors=True)
    if keep and keep[0] not in got:
        raise RuntimeError("xTB did not finish. Last lines of its log:\n" + "\n".join(text.splitlines()[-15:]))
    return text, got


def optimise(sp: Species, spin=None, cancel=None):
    """GFN2-xTB geometry. Returns (coords, energy in Ha, polarizability in bohr^3)."""
    log, got = _call(sp, ["--opt", "tight"], spin=spin, cancel=cancel)
    e = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)", log)
    a = re.findall(r"\(0\) /au\s*:\s*(\d+\.\d+)", log)
    return _read_xyz(got["xtbopt.xyz"])[1].tolist(), float(e[-1]), float(a[-1]) if a else None


def levels(sp: Species, cancel=None):
    coords, _, alpha = optimise(sp, cancel=cancel)
    _, got = _call(sp, ["--json"], coords, keep=("xtbout.json",), cancel=cancel)
    d = json.loads(got["xtbout.json"].replace("\\", "/"))           # on Windows xtb writes its own path there without escaping it
    occ = np.array(d["fractional occupation"]); e = np.array(d["orbital energies / eV"])
    return dict(levels=e[occ > 0.5].tolist(), weight=2.0, xes={}, cores={}, coords=coords, alpha=alpha)


def triplet(sp: Species, cancel=None):
    if sp.multiplicity != 1: raise RuntimeError("Phosphorescence needs a closed-shell structure.")
    s0, e0, _ = optimise(sp, cancel=cancel)
    t1, et, _ = optimise(sp, spin=2, cancel=cancel)
    log, _ = _call(sp, [], t1, spin=0, keep=(), cancel=cancel)
    ev = float(re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)", log)[-1])
    return dict(vertical=(et - ev) * 27.211386, adiabatic=(et - e0) * 27.211386, coords=t1)


def raman(sp: Species, cancel=None):
    """GFN2 vibrations with PTB polarizability derivatives. Relaxed first, because xtb skips that step when PTB is on."""
    c = optimise(sp, cancel=cancel)[0]
    log, got = _call(sp, ["--ptb", "--raman", "--hess"], c, keep=("vibspectrum", "g98.out"), cancel=cancel)
    rows = []
    for l in got["vibspectrum"].splitlines():
        p = l.replace("YES", " ").replace("NO", " ").replace("a ", " ", 1).split()
        if l.startswith(("$", "#")) or len(p) < 4: continue
        v = [float(z) for z in p[1:] if re.fullmatch(r"-?\d+\.\d+(E[+-]?\d+)?", z)]
        if len(v) >= 3: rows.append(v[:3])
    if not rows: raise RuntimeError("This copy of xTB cannot calculate Raman intensities. Use a DFT method for Raman.")
    f, i, r = np.array(rows).T
    _, modes = parse_g98(got.get("g98.out", ""), len(sp.symbols))
    k = np.abs(f) > 1e-3
    return dict(freqs=f[k].tolist(), ir=i[k].tolist(), raman=r[k].tolist(), coords=np.asarray(c).tolist(),
                modes=np.asarray(modes).tolist() if len(modes) == k.sum() else [], expected=int(k.sum()))
