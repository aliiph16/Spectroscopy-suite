"""Runs calculations: xTB and DFT on this computer (DFT in WSL if PySCF is only there), DFT on a cluster."""
from __future__ import annotations
import importlib.util
import hashlib, io, json, os, platform, re, shutil, subprocess, sys, threading, time, weakref, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from . import ir, physics, sites, xtb
from .cluster import Cluster, script
from .core import Species, Tier
from .techniques import Method

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / "engine"
RUNS = Path(os.environ.get("SUITE_RUNS") or Path.home() / ".spectroscopy_suite" / "runs")       # outside OneDrive
WSL_PY = "~/xps-venv/bin/python"                                                                # shared with the XPS predictor
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CHECK = "import pyscf, geometric, basis_set_exchange, pyscf.prop.nmr"
EXTRA = "import os, pyscf; pyscf.__path__.append(os.path.join(os.environ['SUITE_EXTRA'], 'pyscf')); "       # the NMR module, which conda-forge lacks
LIVE = weakref.WeakSet()                                                                         # every Manager in this process
ACTIVE = ("waiting", "running", "queued")
LIMIT = float(os.environ.get("SUITE_MAX_SECONDS") or 0)          # set on the free web server only
MOST_MB = float(os.environ.get("SUITE_KILL_MB") or 0)
TOO_BIG = "This needs more memory than the free server has. Use a smaller model or a faster method, or install the app on your own computer."
TOO_LONG = "This passed the {:.0f} minute limit of the free server. Use a smaller model or a faster method, or install the app on your own computer."


def wsl_path(p) -> str:
    p = str(p)
    return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/") if re.match(r"^[A-Za-z]:", p) else p


def _env() -> dict:
    """For DFT on this computer: half of the threads, so the computer stays usable."""
    n = os.environ.get("SUITE_THREADS") or str(max(1, ((os.cpu_count() or 2) + 1) // 2))
    return dict(os.environ, OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, SUITE_EXTRA=str(ENGINE / "extra"), PYTHONUTF8="1")


def find_dft() -> tuple[str | None, str]:
    """('native' | 'wsl' | None, explanation)."""
    if importlib.util.find_spec("pyscf") and subprocess.run([sys.executable, "-c", EXTRA + CHECK], capture_output=True, env=_env(), creationflags=FLAGS).returncode == 0:
        return "native", "PySCF on this computer"
    if platform.system() != "Windows": return None, "PySCF is not installed. Run engine/setup_dft.sh."
    if not shutil.which("wsl"): return None, "WSL is not installed."
    try: r = subprocess.run(["wsl", "-e", "bash", "-lc", f"{WSL_PY} -c '{CHECK}'"], capture_output=True, timeout=90, creationflags=FLAGS)
    except (OSError, subprocess.TimeoutExpired): return None, "WSL did not answer."
    if r.returncode == 0: return "wsl", "PySCF inside WSL"
    return None, "WSL is there, but the DFT programs are not installed in it yet."


def _dump(p: Path, data) -> None:
    p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(".tmp"); t.write_text(json.dumps(data), encoding="utf-8")
    for wait in (0.2, 0.5, 1, 2, None):                      # OneDrive can hold a file for a moment while it syncs
        try: os.replace(t, p); return
        except PermissionError:
            if wait is None: raise
            time.sleep(wait)


class Calc:
    """One calculation. `result` holds raw physics, never broadened curves."""
    def __init__(self, label, sp: Species, method: Method, tier: Tier, options=None):
        self.label, self.sp, self.method, self.tier, self.options = label, sp, method, Tier(tier), options or {}
        self.density = 1.2                                      # only a label: not part of the id
        self.state, self.message, self.result, self.started, self.slurm, self.stop = "waiting", "", None, None, None, False
        body = [sp.symbols, np.round(sp.coords, 4).tolist(), sp.charge, sp.multiplicity, method.kind, method.level, self.options]
        self.users = set()                                      # browser sessions waiting for it, on the web server
        self.id = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]

    def meta(self) -> dict:
        s = self.sp
        return dict(label=self.label, tier=int(self.tier), kind=self.method.kind, method=self.method.label, where=self.method.where,
                    level=[list(x) for x in self.method.level], options=self.options, slurm=self.slurm, density=self.density,
                    species=dict(label=s.label, symbols=s.symbols, coords=s.coords, charge=s.charge, multiplicity=s.multiplicity,
                                 smiles=s.smiles, probe=s.probe))

    @staticmethod
    def from_meta(m: dict) -> "Calc":
        d = m["species"]; tup = lambda v: tuple(v) if isinstance(v, list) else v
        sp = Species(d["label"], tuple(d["symbols"]), tuple(tuple(c) for c in d["coords"]), d["charge"], d["multiplicity"], None, d["smiles"],
                     tuple(d["probe"]) if d["probe"] else None)
        c = Calc(m["label"], sp, Method(m["kind"], m["method"], m["where"], tuple((k, tup(v)) for k, v in m["level"])), m["tier"], m["options"])
        c.slurm, c.density = m.get("slurm"), m.get("density", 1.2); return c

    @property
    def seconds(self): return self.result.get("seconds", 0) if self.result else time.time() - self.started if self.started else 0


class Manager:
    def __init__(self, results: Path, poll_every: float = 20):
        self.dir = Path(results); self.calcs: dict[str, Calc] = {}
        self.fast, self.dft, self.net = ThreadPoolExecutor(1), ThreadPoolExecutor(1), ThreadPoolExecutor(1)
        self.cluster, self.engine, self.every = Cluster(), (None, "not checked yet"), poll_every
        self.wake = threading.Event(); LIVE.add(self)
        threading.Thread(target=self._watch, daemon=True).start()

    def busy(self) -> bool:
        """Something is being calculated on this computer. Cluster jobs go on without the app."""
        return any(c.state in ("waiting", "running") and not c.slurm for c in list(self.calcs.values()))

    def check_engine(self): self.engine = find_dft(); return self.engine

    # ------------------------------------------------------------ public
    def submit(self, c: Calc) -> Calc:
        old = self.calcs.get(c.id)
        if old and not old.stop and old.state in ACTIVE + ("done",): return old
        self.calcs[c.id] = c
        f = self.dir / f"{c.id}.json"
        if f.exists(): c.result, c.state = json.loads(f.read_text(encoding="utf-8"))["result"], "done"; return c
        if c.tier == Tier.HPC: self.net.submit(self._guard, c, self._send)
        elif c.method.where == "dft": self.dft.submit(self._guard, c, self._local)
        else: self.fast.submit(self._guard, c, self._fast)
        return c

    def cancel(self, c: Calc) -> None:
        c.stop = True
        if c.state == "waiting": c.state = "stopped"
        if c.slurm and c.state in ("queued", "running") and self.cluster.connected:
            self.cluster.cancel(c.slurm); self._forget(c); c.state = "stopped"

    def saved(self) -> list[dict]:
        out = []
        for f in sorted(self.dir.glob("*.json"), key=lambda p: -p.stat().st_mtime):
            try: d = json.loads(f.read_text(encoding="utf-8")); out.append(dict(d["calc"], id=f.stem))
            except (ValueError, KeyError): continue
        return out

    def load(self, id: str) -> Calc:
        if id not in self.calcs or self.calcs[id].state != "done":
            d = json.loads((self.dir / f"{id}.json").read_text(encoding="utf-8"))
            c = Calc.from_meta(d["calc"]); c.result, c.state = d["result"], "done"; self.calcs[c.id] = c; return c
        return self.calcs[id]

    # ------------------------------------------------------------ running
    def _guard(self, c: Calc, job) -> None:
        if c.stop: c.state = "stopped"; return
        c.state, c.started = "running", time.time()
        try:
            r = job(c)
            if r is not None: self._finish(c, r)
        except Exception as e:
            late = LIMIT and not c.stop and time.time() - c.started > LIMIT
            c.state = "stopped" if c.stop else "failed"; c.message = TOO_LONG.format(LIMIT / 60) if late else str(e)

    def _finish(self, c: Calc, r: dict) -> None:
        r.setdefault("seconds", time.time() - (c.started or time.time()))
        _dump(self.dir / f"{c.id}.json", dict(calc=c.meta(), result=r))
        c.result, c.state = r, "done"

    def _fast(self, c: Calc):
        k, sp, stop = c.method.kind, c.sp, lambda: c.stop or bool(LIMIT) and time.time() - c.started > LIMIT
        if k == "euv": return dict(expected=1)
        if k == "xpstable": return dict(sites=[dict(s, converged=True) for s in sites.table_xps(sp)], notes=[])
        if k == "eprdb": return dict(entry=c.options)
        if k == "xlevels": return xtb.levels(sp, stop)
        if k == "xtriplet": return xtb.triplet(sp, stop)
        if k == "xraman": return xtb.raman(sp, stop)
        if k == "xvib":
            s = ir.run(sp, str(self.dir / "xtb"), timeout=LIMIT or None)
            return dict(freqs=s.x, ir=s.intensity, assignment=s.assignment, expected=s.expected, seconds=s.provenance["seconds"],
                        notes=[s.provenance["note"]] if s.provenance["note"] else [] if s.status == "complete" else s.provenance["warnings"])
        raise RuntimeError(f"Unknown method {k}")

    def files(self, c: Calc) -> dict[str, str]:
        """Everything the DFT worker needs. The starting geometry comes from xTB."""
        sp, extra = c.sp, {}
        try: coords, _, alpha = xtb.optimise(sp, cancel=lambda: c.stop)
        except RuntimeError:
            if c.stop: raise
            coords, alpha = sp.coords, None
        if c.method.kind == "stda": extra["alpha"] = alpha
        task = dict(kind=c.method.kind, symbols=sp.symbols, coords=coords, charge=sp.charge, multiplicity=sp.multiplicity,
                    level=c.method.settings, options={**c.options, **extra}, id=c.id, calc=c.meta())
        if os.environ.get("SUITE_MEMORY_MB") and c.tier != Tier.HPC: task["memory_mb"] = int(os.environ["SUITE_MEMORY_MB"])
        out = {"task.json": json.dumps(task), "dft_worker.py": (ENGINE / "dft_worker.py").read_text(encoding="utf-8")}
        if c.method.kind == "xps": out["xps_engine.py"] = (ENGINE / "xps_engine.py").read_text(encoding="utf-8")
        return out

    def _local(self, c: Calc):
        mode, why = self.engine if self.engine[0] else self.check_engine()
        if not mode: raise RuntimeError(why)
        d = RUNS / c.id; d.mkdir(parents=True, exist_ok=True)
        for n in ("result.json", "error.txt"): (d / n).unlink(missing_ok=True)
        if not (d / "task.json").exists():
            for n, t in self.files(c).items(): (d / n).write_text(t, encoding="utf-8", newline="\n")
        else:                                                        # a stopped job keeps its geometry and finished atoms
            (d / "dft_worker.py").write_text((ENGINE / "dft_worker.py").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        if mode == "native": cmd, where = [sys.executable, "dft_worker.py", "."], dict(cwd=d, env=_env())
        else:
            (d / "run.sh").write_text(f'cd "{wsl_path(d)}"\nexport OMP_NUM_THREADS=$(( ($(nproc)+1)/2 ))\necho $$ > pid\n'
                                      f'exec {WSL_PY} dft_worker.py .\n', encoding="utf-8", newline="\n")
            cmd, where = ["wsl", "-e", "bash", "-l", wsl_path(d / "run.sh")], {}
        with open(d / "stdout.log", "w") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=FLAGS, **where)
            while p.poll() is None:
                if c.stop:
                    if mode == "native": p.kill()
                    else: subprocess.run(["wsl", "-e", "bash", "-c", f'kill $(cat "{wsl_path(d)}/pid")'], capture_output=True, creationflags=FLAGS)
                    p.wait(20); raise RuntimeError("Stopped.")
                if LIMIT and time.time() - c.started > LIMIT: p.kill(); p.wait(20); raise RuntimeError(TOO_LONG.format(LIMIT / 60))
                if MOST_MB and _memory(p.pid) > MOST_MB: p.kill(); p.wait(20); raise RuntimeError(TOO_BIG)
                c.message = _last(d / "progress.log"); time.sleep(0.5)
        return self._collect(c, lambda n: (d / n).read_text(encoding="utf-8", errors="replace") if (d / n).exists() else None, "stdout.log")

    def _collect(self, c, read, log):
        r = read("result.json")
        if r:
            r = json.loads(r); r.pop("calc", None)
            if r.get("done"): return r
        why = read("error.txt")
        if why: raise RuntimeError(why.split("\n\n")[0])
        tail = "\n".join((read(log) or "").strip().splitlines()[-6:])
        raise RuntimeError("The job ended without a result" + (f". Last lines of its log:\n{tail}" if tail else ", probably out of memory or time."))

    # ------------------------------------------------------------ cluster
    def _pending(self, c) -> Path: return RUNS.parent / "cluster_jobs" / f"{c.id}.json"
    def _forget(self, c): self._pending(c).unlink(missing_ok=True)

    def _send(self, c: Calc):
        if not self.cluster.connected: raise RuntimeError("Not connected to a cluster. Connect first, or download the job files.")
        c.message = "sending to the cluster"
        c.slurm = self.cluster.submit(c.id, self.files(c)); _dump(self._pending(c), c.meta())
        c.state, c.message = "queued", f"job {c.slurm}"; self.wake.set()

    def reattach(self) -> int:
        """After a restart, pick up jobs that were sent earlier."""
        n = 0
        for f in (RUNS.parent / "cluster_jobs").glob("*.json"):
            c = Calc.from_meta(json.loads(f.read_text(encoding="utf-8")))
            if c.id not in self.calcs or self.calcs[c.id].state not in ACTIVE + ("done",):
                c.state, c.message, c.started = "queued", f"job {c.slurm}", time.time(); self.calcs[c.id] = c; n += 1
        self.wake.set(); return n

    def _watch(self):
        while True:
            self.wake.wait(self.every); self.wake.clear()
            jobs = [c for c in list(self.calcs.values()) if c.slurm and c.state in ("queued", "running")]
            if not jobs or not self.cluster.connected: continue
            try: now = self.cluster.poll([c.slurm for c in jobs])
            except Exception: continue                               # connection trouble is not a failed job
            for c in jobs:
                s = now.get(c.slurm)
                try:
                    if s == "ended":
                        self._finish(c, self._collect(c, lambda n: self.cluster.fetch(c.id, n), "slurm.log")); self._forget(c)
                    elif s == "running" and c.state == "running": c.message = (self.cluster.fetch(c.id, "progress.log") or "").strip().split("\n")[-1]
                    elif s and s != c.state: c.state = s; c.started = time.time() if s == "running" else c.started
                except (OSError, EOFError): continue
                except Exception as e: c.state, c.message = "failed", str(e); self._forget(c)

    # ------------------------------------------------------------ without a connection
    def package(self, calcs: list[Calc], profile: dict) -> bytes:
        buf = io.BytesIO(); py = "$HOME/spectroscopy_suite/venv/bin/python"
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("setup_dft.sh", (ENGINE / "setup_dft.sh").read_text(encoding="utf-8"))
            for c in calcs:
                for n, t in {**self.files(c), "job.sh": script(profile, c.id, py)}.items(): z.writestr(f"{c.id}/{n}", t)
            z.writestr("submit_all.sh", "cd \"$(dirname \"$0\")\"\nfor d in */; do (cd \"$d\" && sbatch job.sh); done\n")
            z.writestr("README.txt", "1. Once per cluster:  VENV=$HOME/spectroscopy_suite/venv bash setup_dft.sh\n"
                       "2. bash submit_all.sh\n3. When the jobs end, load each result.json in the app (HPC, Load finished results).\n\n"
                       + "\n".join(f"{c.id}  {c.label}, {c.method.label}" for c in calcs) + "\n")
        return buf.getvalue()

    def import_result(self, text: str) -> Calc:
        r = json.loads(text)
        if not r.get("done") or "calc" not in r: raise ValueError("This is not a finished result from this app.")
        c = Calc.from_meta(r.pop("calc")); self._finish(c, r); self.calcs[c.id] = c; return c


def _memory(pid: int) -> float:
    try: import psutil; return psutil.Process(pid).memory_info().rss / 2**20
    except Exception: return 0


def _last(p: Path) -> str:
    try: return p.read_text(encoding="utf-8", errors="replace").strip().split("\n")[-1]
    except OSError: return ""
