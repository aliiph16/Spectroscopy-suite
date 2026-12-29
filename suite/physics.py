"""Raw results -> curves. Everything here is instant, so moving a slider never starts a new calculation."""
from __future__ import annotations
import math
import numpy as np

HC = 1239.841984                    # eV nm
BOHR_CM, HA, NA = 0.529177210903e-8, 27.211386245988, 6.02214076e23
LN2 = math.log(2)


def gauss(x, x0, fwhm):
    return math.sqrt(4 * LN2 / math.pi) / fwhm * np.exp(-4 * LN2 * ((x - x0) / fwhm) ** 2)


def lorentz(x, x0, fwhm):
    return fwhm / (2 * math.pi) / ((x - x0) ** 2 + (fwhm / 2) ** 2)


def lines(x, centres, areas, g, l=0.0):
    """True Voigt lines. g and l are the full widths of the Gaussian and Lorentzian parts, area = areas."""
    from scipy.special import voigt_profile
    y = np.zeros_like(x, float)
    for c, a in zip(centres, areas): y += a * voigt_profile(x - c, max(g, 1e-9) / 2.354820045, l / 2)
    return y


# ---------------------------------------------------------------- vibrations
def raman_intensity(freqs, activity, laser_nm=532.0, T=298.0):
    """Stokes intensity from the scattering activity: (v0 - v)^4 / v / (1 - exp(-hcv/kT))."""
    f, s = np.asarray(freqs, float), np.asarray(activity, float)
    ok = f > 5
    v0, out = 1e7 / laser_nm, np.zeros_like(f)
    out[ok] = s[ok] * ((v0 - f[ok]) / 1e4) ** 4 / f[ok] / (1 - np.exp(-1.438777 * f[ok] / T))
    return out


# ---------------------------------------------------------------- electronic absorption
def molar_absorptivity(E, energies, f, fwhm):
    """Decadic epsilon in L/mol/cm. Integral of epsilon over wavenumber = f / 4.32e-9."""
    return lines(np.asarray(E, float), energies, np.asarray(f) / 4.319e-9 / 8065.544, fwhm)


def film_absorbance(eps, density, molar_mass):
    """Decadic absorbance of 1 um of film."""
    return eps * 1000 * density / molar_mass * 1e-4


def _band(w, w0, f, fwhm):
    """Complex polarizability of one Gaussian band (atomic units). The real part is its exact Kramers-Kronig partner, so
    transparent films stay transparent below the gap, which Lorentzian tails would spoil."""
    from scipy.special import dawsn
    s = fwhm / (2 * math.sqrt(LN2)); a = math.sqrt(math.pi) * f / (2 * s * w0)
    im = np.exp(-((w - w0) / s) ** 2) - np.exp(-((w + w0) / s) ** 2)
    return a * (2 / math.sqrt(math.pi) * (dawsn((w + w0) / s) - dawsn((w - w0) / s)) + 1j * im)


def dielectric(E, energies, f, alpha0, valence_electrons, volume_cm3, fwhm=0.4):
    """Calculated bands + two broad high-energy ones that restore the static polarizability and the electron
    count, turned into a film through Lorentz-Lorenz. Returns complex epsilon."""
    w = np.asarray(E, float) / HA
    en, f = np.asarray(energies, float) / HA, np.asarray(f, float)
    alpha = np.zeros_like(w, complex)
    wide = fwhm / HA * (1 + np.maximum(np.asarray(energies, float) - 7.5, 0))    # states above ionisation are short lived, so broad
    for e0, fj, b in zip(en, f, wide): alpha += _band(w, e0, fj, b)
    static = lambda e0, fj, b: float(_band(np.zeros(1), e0, fj, b).real[0])
    left_a = alpha0 - sum(static(e0, fj, b) for e0, fj, b in zip(en, f, wide)); left_f = valence_electrons - float(f.sum())
    if left_f > 0:
        left_a = max(left_a, left_f / (30 / HA) ** 2)           # never lose the remaining electrons, whatever the bands took up
        # 60% of the rest near the plasmon, 40% in a tail 2.5 times higher
        e1 = math.sqrt(left_f / left_a * (0.6 + 0.4 / 6.25) * static(1.0, 1.0, 0.55))
        for part, k in ((0.6, 1.0), (0.4, 2.5)): alpha += _band(w, k * e1, part * left_f, 0.55 * k * e1)
    x = 4 * math.pi / 3 * alpha / (volume_cm3 / BOHR_CM**3)
    return (1 + 2 * x) / (1 - x)


def nk(eps):
    n = np.sqrt(eps); n = np.where(n.imag < 0, -n, n)
    return n.real, n.imag


def loss(eps):
    return (-1 / eps).imag


# ---------------------------------------------------------------- 13.5 nm and soft X-rays
def euv(formula: str, density: float, energy_ev):
    """n, k and linear absorption (1/um) from the tabulated atomic scattering factors (CXRO)."""
    from periodictable import xsf
    e = np.atleast_1d(np.asarray(energy_ev, float))
    idx = np.array([xsf.index_of_refraction(formula, density=density, energy=float(v) / 1000) for v in e])
    n, k = idx.real, np.abs(idx.imag)
    return n, k, 4 * math.pi * k / (HC / e) * 1000


# ---------------------------------------------------------------- magnetic resonance
MHZ_MT = 28.02495                   # g_e mu_B / h
SPIN = {"1H": .5, "13C": .5, "14N": 1, "19F": .5, "31P": .5, "17O": 2.5, "33S": 1.5, "35Cl": 1.5}


def average(values, groups):
    """Mean over symmetry-equivalent atoms."""
    v, g = np.asarray(values, float), np.asarray(groups)
    return np.array([v[g == k].mean() for k in g])


def epr(couplings, g=2.0055, ghz=9.43, width_mt=0.1, lorentz_part=0.5, span=None, points=6000):
    """First-derivative isotropic spectrum. couplings = [(A in mT, spin I, number of equivalent nuclei)]."""
    b0 = ghz * 1e3 / (MHZ_MT * g / 2.0023193)
    total = sum(abs(a) * i * 2 * n for a, i, n in couplings)
    half = span / 2 if span else max(total / 2 * 1.25 + 6 * width_mt, 1.0)
    d = np.linspace(-half, half, points); step = d[1] - d[0]
    pos, amp = np.array([0.0]), np.array([1.0])
    for a, i, n in couplings:
        for _ in range(int(n)):
            m = np.arange(-i, i + 0.5)
            pos = (pos[:, None] + abs(a) * m[None, :]).ravel(); amp = np.repeat(amp, len(m)) / len(m)
            r = np.round(pos / (step / 4)).astype(int); u, inv = np.unique(r, return_inverse=True)
            amp = np.bincount(inv, amp); pos = u * step / 4
    y = np.zeros_like(d)
    for p, w in zip(pos, amp):
        x = d - p; s = width_mt / 2; sg = s                         # width = peak to peak
        y += w * ((1 - lorentz_part) * -x / sg**2 * np.exp(-x**2 / (2 * sg**2)) / (sg * math.sqrt(2 * math.pi))
                  + lorentz_part * -2 * x * (s * math.sqrt(3)) / math.pi / (x**2 + 3 * s**2) ** 2)
    return b0 + d, y / (np.abs(y).max() or 1)
