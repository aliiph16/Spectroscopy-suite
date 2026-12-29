"""Core levels, spin-orbit splittings and photoionisation cross-sections.

The Delta-SCF energy is scalar-relativistic, i.e. the spin-orbit average of a p or d level.  The doublet is
restored with the experimental atomic spin-orbit splitting below (the only empirical number used for peak
positions).  Cross-sections are Scofield values for Al K-alpha (1486.6 eV) relative to C 1s = 1
(J. H. Scofield, J. Electron Spectrosc. 8, 129 (1976)); edit RSF in the app for other photon energies.
These tables were entered by hand: spot-check a value before relying on it for quantification.
"""

# element: (n, l, label)
DEFAULT_LEVEL = {
    "B": (1, 0), "C": (1, 0), "N": (1, 0), "O": (1, 0), "F": (1, 0),
    "Si": (2, 1), "P": (2, 1), "S": (2, 1), "Cl": (2, 1),
}
VALIDATED = {"C", "N", "O", "F"}          # elements with a benchmark in validation/

# spin-orbit splitting in eV (j = l-1/2 minus j = l+1/2)
SO_SPLIT = {("Si", 2, 1): 0.61, ("P", 2, 1): 0.86, ("S", 2, 1): 1.18, ("Cl", 2, 1): 1.60}

# Scofield Al K-alpha, total for the subshell
RSF = {("B", 1, 0): 0.486, ("C", 1, 0): 1.00, ("N", 1, 0): 1.80, ("O", 1, 0): 2.93, ("F", 1, 0): 4.43,
       ("Si", 2, 1): 0.817, ("P", 2, 1): 1.192, ("S", 2, 1): 1.68, ("Cl", 2, 1): 2.285}


def level_name(el, n, l):
    return f"{el} {n}{'spdf'[l]}"


def split_lines(el, n, l, be):
    """[(label, BE, statistical weight)] for one scalar-relativistic energy."""
    if l == 0:
        return [(level_name(el, n, l), be, 1.0)]
    d = SO_SPLIT.get((el, n, l), 0.0)
    jhi, jlo = l + 0.5, l - 0.5
    whi, wlo = (2 * jhi + 1), (2 * jlo + 1)
    tot = whi + wlo
    name = level_name(el, n, l)
    return [(f"{name}{int(2*jhi)}/2", be - d * wlo / tot, whi / tot),
            (f"{name}{int(2*jlo)}/2", be + d * whi / tot, wlo / tot)]

# Scalar-relativistic shift of the binding energy in eV, added to the non-relativistic ORCA result.
# Computed here as Delta-SCF(X2C) minus Delta-SCF(non-relativistic) with the PySCF standard preset on the
# hydrides BH3, CH4, NH3, H2O, HF, SiH4, PH3, H2S, HCl (validation/relativistic_corrections.json).
REL_CORR = {("B", 1, 0): 0.04, ("C", 1, 0): 0.09, ("N", 1, 0): 0.19, ("O", 1, 0): 0.35, ("F", 1, 0): 0.58,
            ("Si", 2, 1): -0.01, ("P", 2, 1): 0.00, ("S", 2, 1): 0.02, ("Cl", 2, 1): 0.06}
