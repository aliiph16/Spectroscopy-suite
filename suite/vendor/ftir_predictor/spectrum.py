"""Stick spectrum -> broadened FTIR spectrum, band table, and band assignment from the normal modes."""
import numpy as np
from rdkit import Chem

PT = Chem.GetPeriodicTable()
LN10 = np.log(10.0)
STRETCH_WEIGHT = 8.0

# Typical harmonic scale factors. xTB values are left at 1.0: there is no accepted universal factor.
SCALE_DEFAULTS = {"GFN2-xTB": 1.0, "GFN1-xTB": 1.0, "GFN-FF (force field)": 1.0}


def lineshape(x, x0, fwhm, kind="Lorentzian"):
    """Area-normalised band profile (per cm-1)."""
    if kind == "Gaussian":
        sig = fwhm / (2 * np.sqrt(2 * np.log(2)))
        return np.exp(-0.5 * ((x - x0) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
    g = fwhm / 2
    return (g / np.pi) / ((x - x0) ** 2 + g ** 2)


def molar_absorptivity(freqs, intens, scale=1.0, fwhm=15.0, kind="Lorentzian", xmin=400.0, xmax=4000.0, step=1.0):
    """Decadic molar absorption coefficient eps(v) in L mol-1 cm-1.
    Integrated intensity A [km/mol] = ln(10)/100 * integral eps dv, so eps = 100 A / ln10 * lineshape."""
    x = np.arange(xmin, xmax + step, step)
    y = np.zeros_like(x)
    for f, a in zip(freqs, intens):
        if f > 0 and a > 0:
            y += 100.0 * a / LN10 * lineshape(x, f * scale, fwhm, kind)
    return x, y


def film_absorbance(eps, density_g_cm3, molar_mass, thickness_nm):
    """Beer-Lambert absorbance of a film at normal incidence (no reflection or interference).
    eps is per mole of the computed molecule/oligomer, so use that molecule's molar mass."""
    conc = density_g_cm3 / molar_mass * 1000.0          # mol/L
    return eps * conc * thickness_nm * 1e-7             # path in cm


def connectivity(symbols, coords, tol=1.25):
    n = len(symbols)
    rc = np.array([PT.GetRcovalent(s) for s in symbols])
    d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if d[i, j] < tol * (rc[i] + rc[j])], d


def _bond_label(i, j, symbols, d, nbrs):
    a, b = sorted((symbols[i], symbols[j]), key=lambda s: (s == "H", s != "C", s))
    ia, ib = (i, j) if symbols[i] == a else (j, i)
    r = d[i, j]
    if b == "H":
        if a == "C":
            return {3: "aromatic/vinyl C-H", 2: "alkyne C-H"}.get(len(nbrs[ia]), "aliphatic C-H")
        return f"{a}-H"
    pair = {a, b}
    if pair == {"C", "O"}:
        return "C=O" if r < 1.27 else "C-O"
    if pair == {"C"}:
        return "C≡C" if r < 1.25 else ("C=C / aromatic ring" if r < 1.45 else "C-C")
    if pair == {"C", "N"}:
        return "C≡N" if r < 1.20 else ("C=N / aromatic C-N" if r < 1.38 else "C-N")
    return f"{a}-{b}"


def assign_modes(symbols, coords, modes, top=2):
    """Describe each normal mode by the internal coordinates that move most.
    Returns one string per mode, e.g. 'C=O stretch' or 'aliphatic C-H bend'."""
    symbols, coords = list(symbols), np.asarray(coords, float)
    bonds, d = connectivity(symbols, coords)
    nbrs = {i: [] for i in range(len(symbols))}
    for i, j in bonds:
        nbrs[i].append(j)
        nbrs[j].append(i)
    blabel = [_bond_label(i, j, symbols, d, nbrs) for i, j in bonds]
    angles = [(i, c, k) for c in nbrs for a, i in enumerate(nbrs[c]) for k in nbrs[c][a + 1:]]
    out = []
    for D in modes:
        nrm = np.sqrt((D ** 2).sum())
        if nrm < 1e-12:
            out.append("")
            continue
        h = 0.02 / np.abs(D).max()
        p, m = coords + h * D, coords - h * D
        ds = {}
        for (i, j), lab in zip(bonds, blabel):
            dr = (np.linalg.norm(p[i] - p[j]) - np.linalg.norm(m[i] - m[j])) / 2
            ds[lab] = ds.get(lab, 0.0) + dr * dr
        db = {}
        for i, c, k in angles:
            def ang(x):
                u, v = x[i] - x[c], x[k] - x[c]
                return np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))
            rr = 0.5 * (d[i, c] + d[k, c])
            da = rr * (ang(p) - ang(m)) / 2
            ends = sorted((symbols[i], symbols[k]))
            lab = f"{ends[0]}-{symbols[c]}-{ends[1]}"
            db[lab] = db.get(lab, 0.0) + da * da
        # Redundant angles over-count bends, and a stretch stores ~8x the energy of a bend of the same
        # arc length (k_stretch ~ 5 mdyn/A vs k_bend ~ 0.6 mdyn A/rad2), so compare energy-weighted sums.
        S, B = STRETCH_WEIGHT * sum(ds.values()), sum(db.values())
        total = (h * nrm) ** 2
        if S + B < 0.05 * total:
            out.append("torsion / out-of-plane / skeletal")
            continue
        src, kind = (ds, "stretch") if S >= B else (db, "bend")
        ranked = sorted(src.items(), key=lambda kv: -kv[1])
        tot = sum(src.values())
        names = [k for k, v in ranked[:top] if v > 0.25 * tot] or [ranked[0][0]]
        mixed = " (mixed with bend)" if kind == "stretch" and B > 0.6 * S else (
            " (mixed with stretch)" if kind == "bend" and S > 0.6 * B else "")
        out.append(" + ".join(names) + " " + kind + mixed)
    return out


def band_table(result, scale=1.0, min_rel=0.02, xmin=400.0, xmax=4000.0):
    """Rows for bands above min_rel of the strongest band inside the window."""
    f = np.asarray(result.freqs) * scale
    a = np.asarray(result.intens)
    inwin = (f >= xmin) & (f <= xmax)
    if not inwin.any():
        return []
    amax = a[inwin].max() or 1.0
    labels = assign_modes(result.symbols, result.coords, result.modes) if len(result.modes) == len(f) else [""] * len(f)
    rows = [dict(wavenumber=round(float(f[k]), 1), intensity_km_mol=round(float(a[k]), 2),
                 relative=round(float(a[k] / amax), 3), assignment=labels[k])
            for k in np.argsort(-a) if inwin[k] and a[k] >= min_rel * amax]
    return rows


def read_experimental(text):
    """Two-column text/CSV: wavenumber, signal. Returns x ascending and y. Skips header lines."""
    xs, ys = [], []
    for line in text.splitlines():
        p = line.replace(",", " ").replace(";", " ").replace("\t", " ").split()
        try:
            x, y = float(p[0]), float(p[1])
        except (ValueError, IndexError):
            continue
        xs.append(x)
        ys.append(y)
    if len(xs) < 5:
        raise ValueError("Could not read two numeric columns (wavenumber, signal) from the file.")
    o = np.argsort(xs)
    return np.array(xs)[o], np.array(ys)[o]
