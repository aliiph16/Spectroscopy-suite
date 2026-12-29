"""Starting points for the drawing window. Nothing here is special to the code: any repeat unit works."""
FAMILIES = {
    "Scission and self-developing": {
        "PMMA": "*CC(*)(C)C(=O)OC",
        "ZEP-type chloroacrylate": "*CC(*)(Cl)C(=O)OC",
        "Poly(butene sulfone)": "*CC(CC)S(*)(=O)=O",
        "Polyphthalaldehyde (PPA)": "*OC1OC(*)c2ccccc12",
        "Poly(phenyl glyoxal) (PPG)": "*OC(*)C(=O)c1ccccc1",
    },
    "Chemically amplified": {
        "Polyhydroxystyrene (PHS)": "*CC(*)c1ccc(O)cc1",
        "t-BOC styrene": "*CC(*)c1ccc(OC(=O)OC(C)(C)C)cc1",
        "Hexafluoroalcohol styrene": "*CC(*)c1ccc(C(O)(C(F)(F)F)C(F)(F)F)cc1",
    },
    "Reference and high absorption": {
        "Polystyrene": "*CC(*)c1ccccc1",
    },
    "Blank": {"Two-carbon chain, draw the rest": "*CC*"},
}
ALL = {name: smi for fam in FAMILIES.values() for name, smi in fam.items()}
