"""The public web version: programs the free server lacks, and limits that keep it alive for everyone."""
from __future__ import annotations
import hashlib, json, os, tarfile, tempfile, urllib.request
from pathlib import Path
import streamlit as st
from .core import Tier

HOME = Path.home() / ".spectroscopy_suite" / "web"
XTB = HOME / "xtb-dist" / "bin" / "xtb"
STDA = Path.home() / "stda"
G, R = "https://github.com/grimme-lab", "https://raw.githubusercontent.com/grimme-lab/xtb4stda/master"
FILES = [                                                           # address, where to, sha256
    (f"{G}/xtb/releases/download/v6.7.1/xtb-6.7.1-linux-x86_64.tar.xz", None, "62a8d18778286e815292ee53d76ce447daf460a4dea3782c0f25cbac7019b5df"),
    (f"{G}/xtb4stda/releases/download/v1.0/xtb4stda", STDA / "xtb4stda", "7ece5b7b8959a8a4067709f6df23480eb302c48e57a20b1d77367c76336d302b"),
    (f"{G}/stda/releases/download/v1.6.3/stda_v1.6.3", STDA / "stda", "9701f1d08e79dd560f44fbae61d126eaacd944eb8f67fca0820621b90033af80"),
    (f"{R}/.param_stda1.xtb", STDA / ".param_stda1.xtb", "51932398d21887a846b5e3d8c7b0039594db0f2ee0bf9846313a3440fe0856e3"),
    (f"{R}/.param_stda2.xtb", STDA / ".param_stda2.xtb", "070c732715329a961780e6e3f14bc316db8a25b9579bf2605d47efa8917b8323"),
]
SPEED = {Tier.FAST: "Fast, seconds to minutes", Tier.LOCAL_DFT: "DFT, within the limits of this server"}
# Most atoms per DFT technique, from measured time and memory on two cores. The server has 2.7 GB for everyone together.
DFT = dict(ups=60, xes=60, uvvis=26, nk=26, eels=26, nmr=0)
FAST_MOST, DFT_MOST = 120, 16                                       # everything not named above


def ready() -> bool:
    if XTB.exists(): os.environ["XTB_EXE"] = str(XTB)
    return XTB.exists() and all(p.exists() for _, p, _ in FILES if p)


@st.cache_resource(show_spinner=False)
def programs() -> bool:
    """Downloads xTB and sTDA from their authors, checks them and puts them in place. One visitor does it, the others wait."""
    HOME.mkdir(parents=True, exist_ok=True); STDA.mkdir(exist_ok=True)
    for url, to, want in FILES:
        if (to or XTB).exists(): continue
        with tempfile.TemporaryDirectory(dir=HOME) as d:
            tmp = Path(d) / "file"
            with urllib.request.urlopen(url, timeout=120) as r: tmp.write_bytes(r.read())
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != want: raise RuntimeError(f"{url} is not the file this app expects.")
            if to: tmp.chmod(0o755); tmp.replace(to); continue
            with tarfile.open(tmp) as t: t.extractall(d, [m for m in t if m.name.startswith(("xtb-dist/bin/xtb", "xtb-dist/share/xtb"))], filter="data")
            (Path(d) / "xtb-dist").rename(HOME / "xtb-dist")
    return ready()


def theme() -> None:
    """The colors of .streamlit/config.toml, in case that hidden folder was lost during the upload."""
    if st.get_option("theme.base") != "light":
        for k, v in dict(base="light", primaryColor="#2563EB", backgroundColor="#F8FAFC", secondaryBackgroundColor="#EEF2F7", textColor="#0F172A",
                         borderColor="#E2E8F0", baseRadius="0.6rem").items(): st._config.set_option(f"theme.{k}", v)
        st.rerun()


def most(key: str, tier: Tier) -> int: return FAST_MOST if tier == Tier.FAST else DFT.get(key, DFT_MOST)


def blocked(key: str, tier: Tier, sp) -> str:
    if sp is None: return ""
    if most(key, tier) == 0: return "Needs too much memory here"
    return f"Up to {most(key, tier)} atoms here" if len(sp.symbols) > most(key, tier) else ""


def too_big(tier: Tier, sp) -> bool: return sp is not None and len(sp.symbols) > (FAST_MOST if tier == Tier.FAST else DFT_MOST)


def advice(tier: Tier, sp, units: int, published: bool) -> str:
    n = len(sp.symbols)
    if tier == Tier.FAST: return f"This model has {n} atoms, and the free server stops at {FAST_MOST}. " + ("Use a shorter sequence in box 2." if units > 1 else "Draw a smaller model.")
    return (f"This model has {n} atoms, so some DFT methods are off on this free server. " + ("**Set Sequence to A** in box 2 to calculate a single unit, which turns more of them on. " if units > 1 and n > 26 else "")
            + ("Ready-made DFT results are under **Saved results**. " if published else "") + "The fast methods work for all of it.")


def library(into: Path) -> dict[str, str]:
    """Results the owner of the app published in the folder "library": id -> name. They are put where the app looks for finished work."""
    out = {}
    for f in sorted((Path(__file__).resolve().parent.parent / "library").glob("*.json")):
        try: out[f.stem] = json.loads(f.read_text(encoding="utf-8"))["calc"]["label"]
        except (ValueError, KeyError): continue
        into.mkdir(parents=True, exist_ok=True)
        if not (into / f.name).exists(): (into / f.name).write_bytes(f.read_bytes())
    return out
