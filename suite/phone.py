"""Curves with standard settings: thumbnails in the saved list, and the file that the phone page opens."""
from __future__ import annotations
import json, os, secrets, socket, subprocess, sys, time
from pathlib import Path
import numpy as np
from . import curves as C

W = "Wavelength (nm)"
U = dict(lo=2.5, hi=8.0, fwhm=0.4, shift=0.0, nm=True, film=True, units=1)
V = dict(lo=500, hi=3800, scale=None, fwhm=15.0, units=1, laser=532)


def views(c, density: float) -> list[tuple]:
    """(technique, x title, y title, reversed axis, function) for every spectrum one calculation gives."""
    k, d = c.method.kind, dict(density=density)
    if k in ("xvib", "vib", "xraman"):
        out = [] if k == "xraman" else [("IR", "Wavenumber (cm\u207b\u00b9)", "Absorbance", True, lambda: C.vibrations(c, V))]
        return out + ([("Raman", "Raman shift (cm\u207b\u00b9)", "Intensity", False, lambda: C.vibrations(c, V, True))] if c.result.get("raman") else [])
    if k in ("stda", "excited"):
        return [("UV-Vis", W, "Absorbance per \u00b5m", False, lambda: C.uvvis(c, {**U, **d})), ("Refractive index n", W, "n", False, lambda: C.nk(c, {**U, **d, "lo": 1.9}, "n")),
                ("Energy loss", "Energy loss (eV)", "Im(\u22121/\u03b5)", False, lambda: C.eels(c, {**U, **d, "lo": 1.0, "hi": 45.0}))]
    if k == "euv": return [("EUV absorption", W, "Absorption (1/\u00b5m)", False, lambda: C.euv(c, dict(d, lo=5.0, hi=25.0, thickness=40.0)))]
    if k in ("xps", "xpstable"):
        els = sorted({s.get("element") or s["level"].split()[0] for s in c.result["sites"]})
        return [(f"XPS {e}", "Binding energy (eV)", "Intensity", True, lambda e=e: C.xps(c, dict(fwhm=1.1, align=True), e)) for e in els]
    if k == "nexafs": return [(f"NEXAFS {c.result['element']}", "Photon energy (eV)", "Strength", False, lambda: C.nexafs(c, dict(fwhm=0.8, shift=0.0, span=6.0)))]
    if k in ("ground", "xlevels"):
        return [("Valence band", "Energy below vacuum (eV)", "Density of states", True, lambda: C.ups(c, dict(lo=6.0, hi=25.0, fwhm=0.8)))] + \
               [(f"XES {e}", "Emission energy (eV)", "Intensity", False, lambda e=e: C.xes(c, dict(fwhm=1.0), e)) for e in c.result["xes"]]
    if k == "nmr":
        return [(f"NMR {C.NUCLEI[e][0]}", f"{C.NUCLEI[e][0]} shift (ppm)", "Intensity", True, lambda e=e: C.nmr(c, dict(centre=True, fwhm=dict.fromkeys(C.NUCLEI, 0.05 if e == "H" else 1.0)), e))
                for e in C.NUCLEI if e in c.sp.symbols]
    if k in ("epr", "eprdb"): return [("EPR", "Magnetic field (mT)", "dI/dB", False, lambda: C.epr(c, dict(ghz=9.43, g=2.0055, width=0.1, span=10.0)))]
    if k in ("triplet", "xtriplet"): return [("Phosphorescence", W, "Intensity", False, lambda: C.t1(c, dict(nm=True, fwhm=0.4)))]
    return []


def spark(c, density=1.2) -> list[float]:
    """60 points for a thumbnail."""
    try:
        cv = views(c, density)[0][4](); o = np.argsort(cv.x); x, y = cv.x[o], cv.y[o]
        y = np.interp(np.linspace(x[0], x[-1], 900), x, y).reshape(60, 15); y = y[np.arange(60), np.abs(y).argmax(1)]
        return (y / (np.abs(y).max() or 1)).round(3).tolist()
    except Exception: return []


def items(c, density=1.2, points=700) -> list[dict]:
    out = []
    for tech, xt, yt, flip, f in views(c, density):
        try: cv = f()
        except ValueError: continue
        if len(cv.x) < 2: continue
        o = np.argsort(cv.x); x = np.linspace(cv.x.min(), cv.x.max(), points); y = np.interp(x, cv.x[o], cv.y[o]); m = float(np.abs(y).max()) or 1
        out.append(dict(id=f"{c.id}:{tech}", label=c.label, method=c.method.label, tech=tech, xt=xt, yt=yt, flip=flip, x0=float(x[0]), x1=float(x[-1]), max=float(f"{m:.4g}"),
                        y=(y / m).round(4).tolist(), columns=list(cv.columns), rows=[[v if isinstance(v, str) else float(v) for v in r] for r in cv.rows[:12]], note=cv.note))
    return out


def export(calcs, path: Path) -> int:
    data = [i for c, density in calcs for i in items(c, density)]
    Path(path).write_text(json.dumps(dict(format="spectroscopy-suite-phone-1", made=time.strftime("%Y-%m-%d %H:%M"), items=data), separators=(",", ":")), encoding="utf-8")
    return len(data)


def serve() -> None:
    """Opens the full app to phones on the same network, behind a one-time access code."""
    code = f"{secrets.randbelow(10**6):06d}"
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect(("192.0.2.1", 9)); ip = s.getsockname()[0]
    except OSError: ip = "this-PC"
    finally: s.close()
    print(f"\n  On your phone, on the same Wi-Fi, open   http://{ip}:8502\n  Access code   {code}\n\n"
          "  The page is not encrypted, so use it on a network you trust. Close this window to stop it.\n", flush=True)
    root = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", "8502", "--server.headless", "true"],
                   cwd=root, env=dict(os.environ, SUITE_CODE=code))


if __name__ == "__main__": serve()
