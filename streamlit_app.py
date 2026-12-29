"""Start file of the public web version. The same app as app.py, with the limits of a free shared server."""
import os
os.environ.update(SUITE_WEB="1", SUITE_THREADS="2", SUITE_MAX_SECONDS="2700", SUITE_MEMORY_MB="900", SUITE_KILL_MB="1900", SUITE_RESULTS="/tmp/spectroscopy_suite_results")
import hashlib, html, os, platform, secrets, shutil, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Spectroscopy suite", layout="wide")
WEB = bool(os.environ.get("SUITE_WEB"))                         # a public link on a free server, see streamlit_app.py
if WEB:
    from suite import web
    web.theme()
    if not web.ready():
        with st.spinner("Setting up the server. This happens only after it has been asleep, and takes about a minute."): web.programs()
from suite import cluster, curves, depict, ir, phone, physics, polymer, spintrap, states
from suite import techniques as T
from suite.core import Species, Tier
from suite.draw import draw
from suite.manager import ACTIVE, HERE, Calc, Manager
from suite.presets import ALL, FAMILIES
from rdkit import Chem
from ftir_predictor.spectrum import read_experimental

RESULTS = Path(os.environ.get("SUITE_RESULTS") or HERE / "results")            # the installed app keeps results outside its own folder
PHONE = (RESULTS if os.environ.get("SUITE_RESULTS") else HERE) / "Phone library.json"
LIBRARY = (RESULTS if os.environ.get("SUITE_RESULTS") else HERE / "Web version") / "library"
COLORS = ["#000000", "#e60000", "#0000e6", "#008000", "#b000b0", "#d08000", "#008b8b", "#7a4a1e"]     # Origin order
SHORT = {Tier.FAST: "Fast", Tier.LOCAL_DFT: "DFT", Tier.HPC: "HPC DFT"}


@st.cache_resource
def manager(): return Manager(RESULTS / "calculations")


@st.cache_resource
def traps(): return spintrap.load()


@st.cache_data(show_spinner=False)
def base(kind, label, smiles, second, pattern, cap):
    """(molecule, central-unit atoms, formula without caps)"""
    if kind == "molecule":
        m = Chem.MolFromSmiles(smiles)
        if m is None: raise ValueError("not a valid structure")
        if len(Chem.GetMolFrags(m)) > 1: raise ValueError("there is more than one molecule in the drawing")
        return m, None, None
    units = polymer.sequence(pattern, smiles, second)
    m, owner = polymer.oligomer(units, cap)
    return m, tuple(i for i, u in enumerate(owner) if u == len(units) // 2), polymer.formula(units)


@st.cache_data(show_spinner=False)
def species(_mol, smiles, label, key, dmpo, probe): return states.build(_mol, label, key, dmpo, probe)


@st.cache_resource
def door(): return dict(wrong=0, until=0.0)


CODE = os.environ.get("SUITE_CODE")                             # set by run_app_phone.bat
if CODE and not st.session_state.get("inside"):
    st.title("Spectroscopy suite"); d = door()
    typed = st.text_input("Access code from the PC window", type="password")
    if time.time() < d["until"]: st.error("Too many wrong codes. Wait a minute.")
    elif typed and secrets.compare_digest(typed.encode(), CODE.encode()): st.session_state.inside = True; d["wrong"] = 0; st.rerun()
    elif typed:
        d["wrong"] += 1; st.error("That is not the code.")
        if d["wrong"] >= 5: d.update(wrong=0, until=time.time() + 60)
    st.stop()

M, S = manager(), st.session_state
READY_MADE = web.library(RESULTS / "calculations") if WEB else {}
S.setdefault("series", []); S.setdefault("mine", {})               # calculation id -> name given in this browser window
ME = id(S.mine) if not WEB else S.setdefault("who", secrets.token_hex(8))
if "engine" not in S:
    with st.spinner("Looking for the DFT programs"): S.engine = M.check_engine()

names = {t.key: t.name for t in T.ALL}
st.html("""<style>
[class*="st-key-card"]{background:#fff}
.block-container{padding-top:4rem;max-width:1320px}
[data-testid="stMetricValue"]{font-size:1.45rem;font-variant-numeric:tabular-nums}
@media(max-width:640px){.block-container{padding:4rem .8rem 2rem}}
</style>""")
if S.pop("go", None): S.page = "Compare"
with st.sidebar:
    st.markdown("### Spectroscopy suite")
    st.caption("Draw any polymer or molecule, choose how carefully to calculate it, and compare the spectra.")
    samples = st.container()
    if WEB: st.caption("This runs on a free shared server, so big jobs wait their turn. Results last while this page is open, so download what you want to keep. Do not draw confidential structures here.")
if ir.ready(): st.error(ir.ready())
build_tab, compare_tab, saved_tab = st.tabs(["Build", "Compare", "Saved results"], key="page", on_change="rerun")


def card(name): return st.container(border=True, key="card_" + name)


def add(calc, techs, label, density):
    """Puts a calculation in the comparison, next to others on the same structure at the same speed."""
    who = hashlib.sha1(repr((calc.sp.symbols, calc.sp.coords, calc.sp.charge, calc.sp.multiplicity, label, int(calc.tier))).encode()).hexdigest()[:10]
    s = next((s for s in S.series if s["uid"] == who), None)
    if s is None:
        used = [x["color"] for x in S.series]
        s = dict(uid=who, label=label, tier=calc.tier, color=next((c for c in COLORS if c not in used), "#808080"), calcs={}, density=density)
        S.series.append(s)
    s["density"] = density
    for t in techs: s["calcs"][t] = calc.id
    S.mine[calc.id] = label; calc.users.add(ME)


def feeds(method, tier, options=None): return [t.key for t in T.ALL if t.methods.get(tier) == method and not (t.key == "raman" and (options or {}).get("raman") is False)] or (["epr"] if method.kind == "epr" else [])


# ------------------------------------------------------------------ Build tab
def build_page():
    left, right = st.columns([3, 2], gap="medium")
    with left, card("draw"):
        st.subheader("1. Structure")
        a, b = st.columns(2)
        family = a.selectbox("Family", list(FAMILIES))
        name = b.selectbox("Start from", list(FAMILIES[family]))
        v = draw(FAMILIES[family][name], key="window") or {}
    sp, problem, formula, kind, pattern, density = None, None, None, "molecule" if v.get("ends") == 0 else "polymer", "A", 1.2
    with right, card("model"):
        st.subheader("2. Model")
        try: same = Chem.CanonSmiles(v.get("smiles", "")) == Chem.CanonSmiles(FAMILIES[family][name])
        except Exception: same = False
        c1, c2 = st.columns([2, 1])
        was, now = S.get("auto_name"), name if same else "My structure"
        if S.get("name") in (None, "", was): S["name"] = now          # follow the preset until a name is typed
        S.auto_name = now
        label = c1.text_input("Name", key="name") or now
        density = c2.number_input("g/cm\u00b3", 0.5, 8.0, 1.2, 0.05, help="Film density. Used for optical constants, film absorbance and EUV absorption.")
        second, cap = None, "CH3"
        if kind == "polymer":
            c1, (c2, c3) = st.container(), st.columns(2)
            other = c1.selectbox("Second unit (copolymer)", ["None"] + [k for k in ALL if ALL[k] != "*CC*"])
            second = ALL.get(other)
            pattern = c2.text_input("Sequence", "ABA" if second else "AAA", key=f"seq_{bool(second)}", max_chars=8,
                                    help="A is the drawn unit, B the second one. AAA is a three-unit chain. One unit (A) is much faster with DFT.")
            cap = c3.selectbox("End caps", ["CH3", "H"])
        if not v.get("atoms"): problem = "Nothing is drawn yet."
        else:
            try:
                mol, probe, formula = base(kind, label, v["smiles"], second, pattern, cap)
                opts = states.options(mol, probe)
                state = st.selectbox("State", list(opts), help="Radicals and ions of the central unit, for EPR and for the exposed film.")
                dmpo = st.checkbox("Trapped with DMPO", disabled=not state.startswith("Radical")) and state.startswith("Radical")
                sp = species(mol, Chem.MolToSmiles(mol), label, opts[state], dmpo, probe)
                problem = ir.supports(sp)
            except ValueError as e: problem = str(e)[0].upper() + str(e)[1:].rstrip(".") + "."
        if problem: st.warning(problem)
        if sp is not None:
            seen = st.segmented_control("Drawing", ["Repeat unit", "Calculated model"], default="Repeat unit", required=True, label_visibility="collapsed", key="drawing") if kind == "polymer" else ""
            if seen == "Repeat unit":
                both = second and "B" in pattern.upper()
                st.html(depict.page([depict.repeat_unit(v["smiles"], "x" if both else "n")] + ([depict.repeat_unit(second, "y")] if both else [])))
            else: st.html(depict.model(sp.smiles, sp.probe if kind == "polymer" else None))
            st.caption(f"{len(sp.symbols)} atoms, charge {f'{sp.charge:+d}' if sp.charge else 0}, spin multiplicity {sp.multiplicity}" + (". The analysed unit is shaded." if seen == "Calculated model" and sp.probe and len(pattern) > 1 else ""))
            if opts[state]: label = f"{label}, {state.split(':')[0].split(' (')[0].lower()}" + (" + DMPO" if dmpo else "")
            if opts[state] or kind == "molecule": formula = curves.composition(sp)[0]


    with card("calc"):
        st.subheader("3. Calculate")
        tier = Tier(st.radio("Method", [int(t) for t in Tier if not (WEB and t == Tier.HPC)], format_func=lambda t: web.SPEED[Tier(t)] if WEB else T.SPEED[Tier(t)], horizontal=True))
        mode, why = S.engine
        if tier == Tier.LOCAL_DFT and not mode or (tier == Tier.FAST and not mode and platform.system() == "Windows"):
            text = f"{why} " + ("Fast UV-Vis and everything built from it need it too. The rest of the fast methods work now." if tier == Tier.FAST
                                else "DFT on this computer needs a one-time setup of about 10 minutes.")
            (st.info if tier == Tier.FAST else st.warning)(text)
            c1, c2, _ = st.columns([1, 1, 3])
            if platform.system() == "Windows" and not CODE and c1.button("Open the DFT setup"):
                subprocess.Popen(["cmd", "/c", "start", "", str(HERE / "engine" / "setup_dft_windows.bat")], cwd=HERE / "engine")
            if c2.button("Check again"): S.engine = M.check_engine(); st.rerun()

        profile = cluster.load()
        if tier == Tier.HPC:
            on = M.cluster.connected
            with st.expander(f"Cluster: connected to {M.cluster.p['host']}" if on else "Cluster: not connected", expanded=not on):
                c = st.columns(4)
                profile["host"] = c[0].text_input("Login address", profile["host"], placeholder="login node of your cluster").strip()
                profile["user"] = c[1].text_input("User name", profile["user"]).strip()
                profile["account"] = c[2].text_input("Allocation", profile["account"], help="The account name that jobs are charged to.").strip()
                profile["partition"] = c[3].text_input("Queue (partition)", profile["partition"]).strip()
                c = st.columns(4)
                profile["cores"] = c[0].number_input("Cores per job", 1, 256, int(profile["cores"]))
                profile["mem_gb"] = c[1].number_input("Memory per job (GB)", 2, 2000, int(profile["mem_gb"]))
                profile["hours"] = c[2].number_input("Time limit (h)", 0.25, 168.0, float(profile["hours"]), 0.25)
                profile["setup"] = c[3].text_input("Commands before Python", profile["setup"], help="For example: module load python")
                if not CODE:                                          # a phone session may look, never change the cluster settings
                    if profile != cluster.load(): cluster.save(profile)
                    if on: M.cluster.p = dict(profile)
                if on:
                    c1, c2, c3 = st.columns(3)
                    if c1.button("Install the DFT programs there", disabled=bool(CODE), help="Once per cluster. Makes a private Python environment in your home folder."):
                        with st.spinner("Installing on the cluster, this takes a few minutes"):
                            code, out = M.cluster.install((HERE / "engine" / "setup_dft.sh").read_text(encoding="utf-8"))
                        (st.error if code else st.success)(out.strip()[-800:] or "Done.")
                    if c2.button("Pick up jobs sent earlier"): st.toast(f"{M.reattach()} job(s) found")
                    if c3.button("Disconnect"): M.cluster.close(); st.rerun()
                elif CODE: st.info("For safety the cluster login works only on the PC itself. Connect there, then calculate from the phone.")
                else:
                    with st.form("login", clear_on_submit=True, border=False):
                        c1, c2, c3 = st.columns(3)
                        pw = c1.text_input("Password", type="password"); code = c2.text_input("Two-factor code (if asked)", type="password")
                        trust = c3.checkbox("I trust this machine", help="Needed the first time, after you compare its fingerprint with the one your cluster publishes.")
                        go_ = st.form_submit_button("Connect")
                    st.caption("The password and code are used once for this login and are not saved.")
                    if go_:
                        try:
                            with st.spinner("Connecting"): M.cluster.connect(profile, pw, code, trust)
                            cluster.save(M.cluster.p); M.reattach(); st.rerun()
                        except cluster.NewHost as e:
                            st.warning(f"First connection to {profile['host']}. Its fingerprint is `{e}`. Compare it with the one on your cluster's help page, "
                                       "tick **I trust this machine** and connect again.")
                        except (OSError, ValueError, EOFError) as e: st.error(f"Could not connect. {e}")
                        except Exception as e: st.error(f"Could not connect. {type(e).__name__}: {e}")
                    st.caption("No account yet? Download the job files below, run them on any Slurm cluster and load the results here.")
                up = st.file_uploader("Load finished results (result.json)", type="json", accept_multiple_files=True)
                for f in up or []:
                    if f.file_id in S.setdefault("loaded", set()): continue
                    S.loaded.add(f.file_id)
                    try: new = M.import_result(f.getvalue().decode()); S.setdefault("incoming", []).append(new.id)
                    except (ValueError, KeyError) as e: st.error(f"{f.name}: {e}")


        for i in S.pop("incoming", []):
            c = M.calcs[i]; add(c, feeds(c.method, c.tier, c.options), c.label, c.density)

        if WEB and web.too_big(tier, sp): st.info(web.advice(tier, sp, len(pattern) if kind == "polymer" else 1, bool(READY_MADE)))
        picked, cols = [], st.columns(3)
        for i, t in enumerate(T.ALL):
            reason = T.blocked(t, tier, sp)
            if not reason and tier == Tier.FAST and t.methods[tier].where == "dft" and not mode: reason = "Needs the DFT programs."
            if not reason and WEB: reason = web.blocked(t.key, tier, sp)
            key = f"t_{t.key}_{int(tier)}"
            if reason: S[key] = False
            if cols[i % 3].checkbox(f"**{t.name}**  \n:gray[{reason or T.method(t, tier, sp).label}]", key=key, disabled=bool(reason), help=f"{t.tells} {t.trust}"): picked.append(t)

        keys = [t.key for t in picked]
        options, entry = {}, None
        if sp is not None:
            c = st.columns(2)
            if "xps" in keys and tier != Tier.FAST:
                have = [e for e in ("C", "N", "O", "F", "Si", "P", "S", "Cl") if e in sp.symbols]
                options["xps"] = c[0].multiselect("XPS elements", have, have, help="Carbon is always calculated, because it sets the energy scale.")
            if "nexafs" in keys:
                have = [e for e in ("C", "N", "O", "F") if e in sp.symbols]
                options["nexafs"] = c[1].multiselect("NEXAFS edges", have, [e for e in have if e in "CO"])
        if "epr" in keys and tier == Tier.FAST:
            if not traps(): st.warning(f"The spin-trap table was not found at {spintrap.FILE}")
            else:
                c = st.columns([1, 2, 3])
                trap = c[0].selectbox("Spin trap", ["DMPO", "PBN", "MNP", "DEPMPO"])
                word = c[1].text_input("Radical contains", "benzoyl", help="Try OH, CH3, phenyl, benzoyl, CO2-.").lower()
                hits = [e for e in traps() if e["trap"] == trap and word in (e["radical"] + " " + e["comment"]).lower()]
                entry = c[2].selectbox(f"{len(hits)} measured adducts", hits, format_func=lambda e: f"{e['radical']}, aN {e['aN']:.2f}" + (f", aH {e['aH']:.2f}" if e["aH"] else "")
                                       + f" mT, {e['solvent']}" + (f" ({e['comment'][:40]})" if e["comment"] else "")) if hits else None
                if not hits: c[2].info("No entry matches.")

        if tier != Tier.FAST and not WEB and sp is not None and len(sp.symbols) > 30:
            st.info(f"{len(sp.symbols)} atoms is a lot for DFT" + (". Set the sequence to A for a single unit" if kind == "polymer" and len(pattern) > 1 else "")
                    + ". Time grows roughly with the third power of the size.")


        def plan():
            """The calculations behind the ticked techniques. IR and Raman share one, UV-Vis, n,k and loss share one."""
            jobs = {}
            for t in picked:
                m = T.method(t, tier, sp)
                if m.kind == "eprdb":
                    if entry:
                        d = Species("adduct", ("H",), ((0.0, 0.0, 0.0),), 0, 2, None, "[H]")
                        jobs.setdefault("eprdb", (Calc(f"{entry['trap']}\u2013{entry['radical']}", d, m, tier, entry), []))[1].append("epr")
                    continue
                for el in (options.get("nexafs", []) if m.kind == "nexafs" else [None]):
                    o = {}
                    if el: o = dict(element=el)
                    elif m.kind == "nmr" and tier == Tier.HPC: o = dict(reference=True)
                    elif m.kind == "euv": o = dict(formula=formula)
                    elif m.kind == "vib" and "raman" not in keys: o = dict(raman=False)      # half the work
                    elif m.kind == "xps":
                        from suite import sites
                        o = dict(sites=sites.sites(sp, set(options["xps"]) | {"C"}))
                    j = jobs.setdefault((m, el), (Calc(label, sp, m, tier, o), []))
                    j[1].append(f"nexafs:{el}" if el else t.key)
            return list(jobs.values())


        ready = sp is not None and not problem and picked and len(S.series) < len(COLORS)
        only_db = picked and all(t.methods[tier].kind == "eprdb" for t in picked) and entry
        c1, c2, _ = st.columns([1, 1, 2])
        can = ready and not (tier == Tier.LOCAL_DFT and not mode) and not (tier == Tier.HPC and not M.cluster.connected)
        if c1.button("Calculate", type="primary", disabled=not (can or only_db), width="stretch"):
            for calc, techs in plan(): calc.density = density; add(M.submit(calc), techs, calc.label, density)
            S.show = plan()[0][1][0].split(":")[0]; S.go = True
            st.rerun()
        if tier == Tier.HPC:
            if c2.button("Prepare job files", disabled=not ready, width="stretch", help="A zip with everything needed to run these jobs on a Slurm cluster by hand."):
                with st.spinner("Relaxing the starting geometry with xTB"): S.zip = M.package([c for c, _ in plan()], profile)
            if S.get("zip"): c2.download_button("Download job files (zip)", S.zip, "spectroscopy_jobs.zip", width="stretch")
        if len(S.series) >= len(COLORS): st.caption(f"The comparison holds {len(COLORS)} entries. Remove one to add another.")


# ------------------------------------------------------------------ sidebar: the loaded samples
WORDS = {"waiting": "waiting", "running": "running", "queued": "in the cluster queue", "failed": "failed", "done": "done", "stopped": "stopped"}


def busy(): return any(M.calcs[i].state in ACTIVE for s in S.series for i in s["calcs"].values())


def nice(t): return names[t.split(":")[0]] + (f" {t.split(':')[1]}" if ":" in t else "")


@st.fragment(run_every=2 if busy() else None)
def sample_list():
    st.markdown("**Loaded samples**")
    if not S.series: st.caption("Nothing yet. Pick a structure under Build and press Calculate."); return
    was = S.get("was_busy", False); S.was_busy = busy()
    for s in list(S.series):
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        s["show"] = c1.checkbox(f"{s['label']}, {SHORT[s['tier']]}", s.get("show", True), key="v" + s["uid"])
        if c2.button("\u00d7", key="x" + s["uid"], help="Remove from the comparison. The results stay saved.", type="tertiary"):
            for i in s["calcs"].values():
                M.calcs[i].users.discard(ME)
                if M.calcs[i].state in ACTIVE and not (WEB and M.calcs[i].users): M.cancel(M.calcs[i])      # someone else may want it too
            S.series.remove(s); st.rerun()
        lines = []
        for i in dict.fromkeys(s["calcs"].values()):
            c = M.calcs[i]
            if c.state == "done": continue
            t = f", {c.seconds:.0f} s" if c.seconds < 120 else f", {c.seconds / 60:.0f} min"
            lines.append("; ".join(nice(k) for k, j in s["calcs"].items() if j == i) + f": {WORDS[c.state]}" + (t if c.state == "running" else ""))
            if c.state in ("running", "queued") and c.message: lines.append(c.message[-90:])
            if c.state == "failed": st.error(f"{lines.pop()}. {c.message[-600:]}")
            if c.state in ("failed", "stopped") and st.button("Try again", key="r" + s["uid"] + i): M.submit(Calc(c.label, c.sp, c.method, c.tier, c.options)); st.rerun()
        st.html(f"<div style='border-left:4px solid {s['color']};padding-left:8px;font-size:.8rem;color:#64748b'>" + ("<br>".join(map(html.escape, lines)) or f"{len(s['calcs'])} {'spectrum' if len(s['calcs']) == 1 else 'spectra'} ready") + "</div>")
    if was and not S.was_busy or any(M.calcs[i].state == "done" and i not in S.setdefault("seen", set()) for s in S.series for i in s["calcs"].values()):
        S.setdefault("seen", set()).update(i for s in S.series for i in s["calcs"].values() if M.calcs[i].state == "done"); st.rerun()


# ------------------------------------------------------------------ Compare tab
def kpis(k, cv, o):
    """The three numbers people look for first."""
    r = cv.rows
    if not r: return []
    if k in ("ir", "raman"): return [(("Strongest", "Second", "Third")[i], f"{x[0]:.0f} cm\u207b\u00b9", str(x[2])) for i, x in enumerate(r[:3])]
    if k == "uvvis":
        top = max(r, key=lambda x: x[2]); u = " per \u00b5m" if o["film"] else ""
        return [("Strongest band", f"{top[0]:.0f} nm", "")] + [(f"{'Absorbance' if o['film'] else 'Absorptivity'} at {w} nm", (f"{cv.extra['at'][w]:.2f}" if o['film'] else f"{cv.extra['at'][w]:,.0f}") + u, "") for w in (248, 193) if w in cv.extra["at"]]
    if k == "nk": return [(f"n at {x[0]} nm", f"{x[1]:.3f}", f"k = {x[2]:.4f}") for x in r[:3]]
    if k == "eels": return [("Loss peak", f"{x[0]:.1f} eV", "") for x in sorted(r, key=lambda x: -x[1])[:3]]
    if k == "euv": return [("Absorption at 13.5 nm", f"{r[0][3]:.2f} /\u00b5m", ""), (f"Absorbed in {o['thickness']:.0f} nm", r[0][4], ""), ("\u03b2 at 13.5 nm", f"{r[0][2]:.4f}", f"\u03b4 = {r[0][1]}")]
    if k == "xps": return [(x[1], f"{x[2]:.2f} eV", x[0]) for x in sorted(r, key=lambda x: -x[3])[:3]]
    if k == "nexafs": return [(("First resonance", "Next", "Next")[i], f"{x[0]:.1f} eV", "") for i, x in enumerate(r[:3])]
    if k == "ups": return [("Ionisation threshold", f"{r[0][0]:.2f} eV", "From the highest occupied level")]
    if k == "xes": return [("Highest emission line", f"{r[0][0]:.1f} eV", "")]
    if k == "nmr": return [(x[2], f"{x[0]:.2f} ppm", f"{x[1]} nuclei") for x in sorted(r, key=lambda x: -x[1])[:3]]
    if k == "epr": return [(f"a({x[0]})" + (f", {x[1]} nuclei" if x[1] > 1 else ""), f"{abs(x[2]):.3f} mT", f"{abs(x[3]):.2f} gauss") for x in r[:3]]
    if k == "t1": return [("Emission", f"{r[0][1]} nm", f"{r[0][0]} eV"), ("Triplet energy", f"{r[0][2]:.2f} eV", "Relaxed triplet above the ground state")]
    return []


def compare_page():
    live = [M.calcs[i] for s in S.series for i in s["calcs"].values() if M.calcs[i].state in ACTIVE]
    if live: st.caption(f":blue-badge[{len({c.id for c in live})} job(s) running or waiting] The sidebar shows the details.")
    tabs = [t for t in T.ALL if any(k.split(":")[0] == t.key and M.calcs[i].state == "done" for s in S.series for k, i in s["calcs"].items())]
    if not tabs:
        with card("empty"): st.info("Calculating. The first spectrum appears here as soon as it is ready." if S.series else "Nothing calculated yet. Start under Build, or load something from Saved results.")
        return
    if S.get("show") not in [t.key for t in tabs]: S.show = tabs[0].key
    tech = T.BY_KEY[st.segmented_control("Technique", [t.key for t in tabs], format_func=names.get, key="show", required=True, label_visibility="collapsed")]
    k = tech.key


    def done(key): return [(s, M.calcs[s["calcs"][key]]) for s in S.series if s.get("show", True) and key in s["calcs"] and M.calcs[s["calcs"][key]].state == "done"]


    # ---- settings of each technique, and the function that makes one curve
    o, sub = {}, None
    panel = card("plot")
    with panel:
        title = st.empty(); figure = st.empty(); under = st.container()
    c = st.columns(5)
    num = lambda i, text, lo, hi, val, step=None, fmt=None, **kw: c[i].number_input(text, lo, hi, val, step, format=fmt, key=f"{k}_{text}", **kw)
    if k in ("ir", "raman"):
        o["lo"], o["hi"] = c[0].slider("Range (cm\u207b\u00b9)", 50, 4000, (600, 3800) if k == "ir" else (100, 3400), 50, key=k + "rng", help="Go below 400 for far-IR and terahertz bands. Those depend on packing, so trust them less.")
        o["fwhm"] = num(1, "Band width (cm\u207b\u00b9)", 1.0, 100.0, 15.0)
        auto = c[2].checkbox("Automatic frequency scale", True, key=k + "auto", help="1.000 for xTB and 0.965 for B3LYP.")
        o["scale"] = None if auto else num(3, "Frequency scale", 0.90, 1.05, 1.0, 0.005, "%.3f")
        if k == "raman": o["laser"] = c[4].selectbox("Laser (nm)", [532, 633, 785, 1064])
        make = lambda s, x: curves.vibrations(x, {**o, "units": 1}, k == "raman")
        xt, yt, flip = "Wavenumber (cm\u207b\u00b9)" if k == "ir" else "Raman shift (cm\u207b\u00b9)", "Absorbance" if k == "ir" else "Intensity", k == "ir"
    elif k in ("uvvis", "nk", "eels"):
        top = 9.0 if k != "eels" else 45.0
        rng = c[0].slider("Range (eV)", 1.0, 50.0 if k == "eels" else 12.0, (2.0 if k != "eels" else 1.0, 8.0 if k != "eels" else 45.0), 0.5, key=k + "rng")
        o.update(lo=rng[0], hi=rng[1], fwhm=num(1, "Band width (eV)", 0.05, 2.0, 0.4, 0.05), shift=num(2, "Energy shift (eV)", -2.0, 2.0, 0.0, 0.1))
        o["nm"] = k != "eels" and c[3].selectbox("Axis", ["Wavelength (nm)", "Energy (eV)"], key=k + "ax").startswith("W")
        xt, flip = "Wavelength (nm)" if o["nm"] else "Energy (eV)" if k != "eels" else "Energy loss (eV)", False
        if k == "uvvis":
            o["film"] = c[4].selectbox("Show", ["Film absorbance per \u00b5m", "Molar absorptivity"]).startswith("Film")
            make, yt = lambda s, x: curves.uvvis(x, {**o, "density": s["density"], "units": 1}), "Absorbance per \u00b5m" if o["film"] else "\u03b5 (L mol\u207b\u00b9 cm\u207b\u00b9)"
        elif k == "nk":
            which = c[4].selectbox("Show", ["n", "k"]); make, yt = lambda s, x: curves.nk(x, {**o, "density": s["density"]}, which), which
        else: make, yt = lambda s, x: curves.eels(x, {**o, "density": s["density"]}), "Loss function, Im(\u22121/\u03b5)"
    elif k == "euv":
        o["lo"], o["hi"] = c[0].slider("Range (nm)", 1.0, 40.0, (5.0, 25.0), 0.5)
        o["thickness"] = num(1, "Film thickness (nm)", 1.0, 1000.0, 40.0, 5.0)
        make, xt, yt, flip = lambda s, x: curves.euv(x, {**o, "density": s["density"]}), "Wavelength (nm)", "Absorption (1/\u00b5m)", False
    elif k == "xps":
        els = sorted({q.get("element") or q["level"].split()[0] for _, x in done("xps") for q in x.result["sites"]})
        el = c[0].selectbox("Element", els); o["fwhm"] = num(1, "Peak width (eV)", 0.2, 4.0, 1.1, 0.1)
        o["align"] = c[2].checkbox("Line up C 1s", True, help="Puts the hydrocarbon C 1s at 285.0 eV. Off shows the calculated values from the vacuum level.")
        make, xt, yt, flip = lambda s, x: curves.xps(x, o, el), "Binding energy (eV)", "Intensity", True
    elif k == "nexafs":
        els = sorted({q.split(":")[1] for s in S.series for q in s["calcs"] if q.startswith("nexafs:")})
        sub = c[0].selectbox("Edge", els, format_func=lambda e: f"{e} K")
        o.update(fwhm=num(1, "Peak width (eV)", 0.2, 4.0, 0.8, 0.1), shift=num(2, "Extra energy shift (eV)", -5.0, 5.0, 0.0, 0.1), span=num(3, "Range above the first peak (eV)", 2.0, 15.0, 6.0, 1.0))
        make, xt, yt, flip = lambda s, x: curves.nexafs(x, o), "Photon energy (eV)", f"Strength per {sub}", False
    elif k == "ups":
        o["lo"], o["hi"] = c[0].slider("Range (eV)", 4.0, 40.0, (6.0, 25.0), 1.0); o["fwhm"] = num(1, "Peak width (eV)", 0.1, 3.0, 0.8, 0.1)
        make, xt, yt, flip = lambda s, x: curves.ups(x, o), "Energy below vacuum (eV)", "Density of states", True
    elif k == "xes":
        els = sorted({e for _, x in done("xes") for e in x.result["xes"]}); el = c[0].selectbox("Element", els); o["fwhm"] = num(1, "Peak width (eV)", 0.2, 4.0, 1.0, 0.1)
        make, xt, yt, flip = lambda s, x: curves.xes(x, o, el), "Emission energy (eV)", "Intensity", False
    elif k == "nmr":
        els = [e for e in curves.NUCLEI if any(e in x.sp.symbols for _, x in done("nmr"))]
        el = c[0].selectbox("Nucleus", els, format_func=lambda e: curves.NUCLEI[e][0]); w = num(1, "Line width (ppm)", 0.01, 5.0, 0.05 if el == "H" else 1.0)
        o.update(fwhm={e: w for e in els}, centre=c[2].checkbox("Central unit only", True, help="Leaves out the end groups of the model."))
        make, xt, yt, flip = lambda s, x: curves.nmr(x, o, el), f"{curves.NUCLEI[el][0]} shift (ppm)", "Intensity", True
    elif k == "epr":
        o.update(ghz=num(0, "Microwave frequency (GHz)", 1.0, 300.0, 9.43, 0.01), g=num(1, "g", 1.9, 2.1, 2.0055, 0.0001, "%.4f"),
                 width=num(2, "Line width, peak to peak (mT)", 0.005, 1.0, 0.1, 0.01, "%.3f"), span=num(3, "Sweep width (mT)", 0.5, 100.0, 10.0, 1.0))
        make, xt, yt, flip = lambda s, x: curves.epr(x, o), "Magnetic field (mT)", "dI/dB", False
    else:
        o["fwhm"] = num(0, "Band width (eV)", 0.1, 1.5, 0.4, 0.05); o["nm"] = c[1].selectbox("Axis", ["Wavelength (nm)", "Energy (eV)"]).startswith("W")
        make, xt, yt, flip = lambda s, x: curves.t1(x, o), "Wavelength (nm)" if o["nm"] else "Energy (eV)", "Intensity", False

    key = f"nexafs:{sub}" if sub else k
    got, seen = [], {}
    for s, x in done(key):
        try: cv = make(s, x)
        except ValueError as e: st.warning(f"{s['label']}: {e}"); continue
        if not len(cv.x):
            if cv.note: st.caption(f"{s['label']}: {cv.note}")
            continue
        n = s["label"] + (f", {SHORT[s['tier']]}" if len({q["tier"] for q, _ in done(key) if q["label"] == s["label"]}) > 1 else "")
        seen[n] = seen.get(n, 0) + 1; got.append((n + (f" ({seen[n]})" if seen[n] > 1 else ""), s, cv))
    if not got: st.info("There is nothing to plot for this choice."); return

    fixed = k in ("nk", "euv", "eels", "epr", "uvvis")
    c = st.columns(5)
    norm = c[0].checkbox("Scale each to 1", not fixed, key=k + "norm")
    stack = c[1].checkbox("Stack the curves", False, key=k + "stack")
    bars = c[2].checkbox("Show sticks", False, key=k + "sticks") if any(g[2].sticks for g in got) else False
    parts = c[3].checkbox("Fill each site", len(got) == 1, key="parts") if k == "xps" and not stack else False
    diff, mix, part, up = "Nothing", None, 0.0, None
    with st.expander("Compare with a measurement, subtract, or mix two samples"):
        c1, c2 = st.columns(2)
        up = c1.file_uploader("Measured data (two columns)", type=["csv", "txt", "dat", "dpt", "xy"], key=k + "up")
        if len(got) > 1:
            ns = [g[0] for g in got]
            diff = c2.selectbox("Subtract", ["Nothing"] + ns, key=k + "diff", help="Plots every other curve minus this one, for example exposed minus unexposed.")
            if k not in ("nk", "eels", "epr"):
                a_, b_ = c2.columns(2)
                pair = a_.selectbox("Mix", ns, 0, key=k + "ma"), b_.selectbox("into", ns, 1, key=k + "mb")
                part = c2.slider("Conversion (%)", 0, 100, 0, 5, key=k + "part", help="Weighted sum of the two samples, one molecule for one. A simple stand-in for a partly exposed film.") / 100
                mix = pair if part and diff == "Nothing" else None

    lo, hi = min(g[2].x.min() for g in got), max(g[2].x.max() for g in got)
    grid = np.linspace(lo, hi, 6000)
    data = {n: np.interp(grid, *(v[np.argsort(cv.x)] for v in (cv.x, cv.y)), left=np.nan if k in ("nk", "euv") else 0, right=np.nan if k in ("nk", "euv") else 0) for n, _, cv in got}
    base_y = dict(data)
    if norm: data = {n: y / (np.nanmax(np.abs(y)) or 1) for n, y in data.items()}
    if diff != "Nothing": data = {f"{n} \u2212 {diff}": y - data[diff] for n, y in data.items() if n != diff}
    raw = {n: cv for n, _, cv in got}
    if mix:
        a, b = mix; y = (1 - part) * base_y[a] + part * base_y[b]; m_ = f"{100 * part:.0f}% converted"
        data[m_] = y / (np.nanmax(np.abs(y)) or 1) if norm else y
    fig = go.Figure(); step = 1.1 * max(np.nanmax(np.abs(y)) for y in data.values()) if stack else 0
    hue = {n: s["color"] for n, s, _ in got}
    for i, (n, y) in enumerate(data.items()):
        col = hue.get(n.split(" \u2212 ")[0], "#000000")
        fig.add_scatter(x=grid, y=y + i * step, name=n, mode="lines", line=dict(color="#64748b" if n not in hue and diff == "Nothing" else col, width=1.8, dash="dash" if n not in hue and diff == "Nothing" else None))
        if parts and n in raw and diff == "Nothing" and raw[n].sticks:
            big = np.nanmax(np.abs(base_y[n])) or 1; r_, g_, b_ = (int(col[j:j + 2], 16) for j in (1, 3, 5))
            for x0, area in raw[n].sticks:
                yy = physics.lines(grid, [x0], [area], o["fwhm"], 0.15) / (big if norm else 1)
                fig.add_scatter(x=grid, y=yy + i * step, mode="lines", line=dict(width=0.6, color=col), fill="tozeroy" if not step else None, fillcolor=f"rgba({r_},{g_},{b_},0.12)", showlegend=False, hoverinfo="skip")
        if bars and diff == "Nothing" and n in raw:
            q = raw[n].sticks; m = max((abs(b) for _, b in q), default=1) or 1; h = np.nanmax(np.abs(y)) * 0.5
            X = [w for a, _ in q for w in (a, a, None)]; Y = [w for _, b in q for w in (i * step, i * step + abs(b) / m * h, None)]
            fig.add_scatter(x=X, y=Y, mode="lines", line=dict(color=col, width=1), showlegend=False, hoverinfo="skip")
    if up is not None:
        try:
            ex, ey = read_experimental(up.getvalue().decode("utf-8", "replace")); q = (ex >= lo) & (ex <= hi)
            if not q.any(): raise ValueError(f"The measured file covers {ex.min():.4g} to {ex.max():.4g}, outside this plot.")
            m = max(np.nanmax(y) for y in data.values()); ey = (ey - ey[q].min()) / (np.ptp(ey[q]) or 1) * (2 * m if k == "epr" else m) - (m if k == "epr" else 0)
            fig.add_scatter(x=ex[q], y=ey[q], name="Measured (scaled)", mode="lines", line=dict(color="#808080", width=1.5, dash="dot"))
        except ValueError as e: st.error(str(e))
    axis = dict(showline=True, mirror="ticks", linecolor="black", linewidth=1.5, ticks="inside", tickcolor="black", showgrid=False,
                zeroline=False, title_font=dict(size=18, color="black"), tickfont=dict(size=15, color="black"))
    if xt == "Wavelength (nm)" and hi > 380 and lo < 750:               # colour strip for the visible range
        import colorsys
        for w in range(380, 750, 10):
            if w >= hi or w < lo: continue
            hue_ = 0.78 - 0.78 * min((w - 380) / 270, 1); r_, g_, b_ = colorsys.hsv_to_rgb(max(hue_, 0), 0.75, 0.95)
            fig.add_shape(type="rect", xref="x", yref="paper", x0=w, x1=min(w + 10, hi), y0=0, y1=0.018, line_width=0, fillcolor=f"rgb({r_*255:.0f},{g_*255:.0f},{b_*255:.0f})", layer="below")
    fig.update_layout(font=dict(family="Arial", color="black"), plot_bgcolor="white", paper_bgcolor="white", height=460, showlegend=True,
                      margin=dict(l=70, r=20, t=20, b=60), legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.8)", font=dict(size=14, color="black")),
                      xaxis=dict(axis, title=xt, range=[hi, lo] if flip else [lo, hi]), yaxis=dict(axis, title=yt + (" (a.u.)" if norm or k in ("ir", "raman", "xps", "xes", "ups", "nmr", "t1", "epr") else ""), showticklabels=not stack))
    V = np.concatenate([y[np.isfinite(y)] + i * step for i, y in enumerate(data.values())]); room = (np.ptp(V) or 1)
    fig.update_yaxes(range=[V.min() - 0.04 * room, V.max() + (0.08 + 0.07 * min(len(data) + (up is not None), 5)) * room])      # space for the legend
    title.markdown(f"#### {tech.name}"); figure.plotly_chart(fig, width="stretch", theme=None, config=dict(displaylogo=False))
    with under:
        st.caption(tech.trust)
        for n, _, cv in got:
            if cv.note: st.caption(f"{n}: {cv.note}")
            for w in M.calcs[next(s for m, s, _ in got if m == n)["calcs"][key]].result.get("notes") or []: st.caption(f"{n}: {w}")
        st.download_button("Download curves (CSV for Origin)", pd.DataFrame({xt: grid, **data}).to_csv(index=False), f"{k}_curves.csv")

    i = st.selectbox("Details for", range(len(got)), format_func=lambda i: got[i][0], key=k + "tab") if len(got) > 1 else 0
    cv = got[i][2]
    for box, (a, b, more) in zip(st.columns(3), kpis(k, cv, o)):
        with box: st.metric(a, b, border=True, help=more or None)
    if cv.rows:
        with card("table"): st.dataframe(pd.DataFrame(cv.rows, columns=cv.columns), hide_index=True, width="stretch")



# ------------------------------------------------------------------ Saved results tab
@st.cache_data(show_spinner=False)
def thumbnail(id): return phone.spark(M.load(id))


def saved_page():
    old = M.saved()
    if WEB: old = [dict(d, label=S.mine.get(d["id"]) or READY_MADE[d["id"]]) for d in old if d["id"] in S.mine or d["id"] in READY_MADE]     # visitors see only their own, and what the owner published
    with card("saved"):
        st.subheader(f"Saved results ({len(old)})")
        if READY_MADE: st.caption(f"{len(READY_MADE)} of these are ready-made. Tick them and add them to the comparison.")
        if not old: st.caption("Finished calculations from this visit appear here." if WEB else "Every finished calculation is kept here."); return
        word = st.text_input("Search", placeholder="name, method or technique").lower()
        rows = []
        for d in old:
            m = Calc.from_meta(d); el = d["options"].get("element"); what = ", ".join(names[t] for t in feeds(m.method, m.tier, m.options)) + (f" {el}" if el else "")
            if word in f"{d['label']} {what} {d['method']}".lower(): rows.append(dict(id=d["id"], Sample=d["label"], Spectrum=thumbnail(d["id"]), Techniques=what, Method=d["method"]))
        if not rows: st.caption("Nothing matches."); return
        ev = st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", row_height=48, column_order=["Sample", "Spectrum", "Techniques", "Method"], on_select="rerun", selection_mode="multi-row",
                          column_config={"Spectrum": st.column_config.LineChartColumn(width="medium")}, key="pick" + word)
        pick = [rows[i]["id"] for i in ev.selection.rows if i < len(rows)]
        c1, c2, c3 = st.columns(3)
        if c1.button("Add to the comparison", type="primary", disabled=not pick, width="stretch"):
            for i in pick:
                c = M.load(i); el = c.options.get("element"); add(c, [f"nexafs:{el}"] if el else feeds(c.method, c.tier, c.options), S.mine.get(i, c.label), c.density)
            S.go = True; st.rerun()
        if not WEB and c3.button("Publish to the web version", disabled=not pick, width="stretch", help=f"Copies the ticked results to {LIBRARY}. Upload that folder to your GitHub repository, and everyone with the link can open them."):
            LIBRARY.mkdir(parents=True, exist_ok=True)
            for i in pick: shutil.copyfile(RESULTS / "calculations" / f"{i}.json", LIBRARY / f"{i}.json")
            st.success(f"{len(pick)} result(s) copied to {LIBRARY}. They become public once you upload that folder to GitHub.")
        if not WEB and c2.button("Save for the phone page", width="stretch", help=f"Writes {PHONE}. Put it where your phone can reach it, then open it in the phone page."):
            dens = {i: s["density"] for s in S.series for i in s["calcs"].values()}
            n = phone.export([(M.load(i), dens.get(i) or M.load(i).density) for i in (pick or [r["id"] for r in rows])], PHONE)
            st.success(f"{n} spectra saved in {PHONE}")
    with st.expander("Techniques that are not included, and why"):
        st.dataframe(pd.DataFrame(T.NOT_BUILT, columns=["Technique", "Reason"]), hide_index=True, width="stretch")


with build_tab: build_page()
with samples: sample_list()
if compare_tab.open:
    with compare_tab: compare_page()
if saved_tab.open:
    with saved_tab: saved_page()
