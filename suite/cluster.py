"""One SSH session to a Slurm cluster. The password and code are used once to log in and never stored."""
from __future__ import annotations
import base64, hashlib, json, os, re, shlex, socket, threading
from pathlib import Path

CONFIG = Path.home() / ".spectroscopy_suite" / "cluster.json"
DEFAULT = dict(host="", user="", account="", partition="", cores=16, mem_gb=32, hours=8.0,
               folder="spectroscopy_suite", setup="module load python")


def load() -> dict:
    try: return {**DEFAULT, **json.loads(CONFIG.read_text())}
    except (OSError, ValueError): return dict(DEFAULT)


def save(profile: dict) -> None:
    keep = {k: v for k, v in profile.items() if k in DEFAULT or k == "fingerprint"}
    CONFIG.parent.mkdir(parents=True, exist_ok=True); CONFIG.write_text(json.dumps(keep, indent=1))


class NewHost(Exception):
    """The machine has not been seen before, or its key changed."""


SBATCH = """#!/bin/bash
#SBATCH --job-name=spec_{id}
{account}{partition}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cores}
#SBATCH --mem={mem_gb}G
#SBATCH --time={hh:02d}:{mm:02d}:00
#SBATCH --output=slurm.log
cd "$SLURM_SUBMIT_DIR"
{setup}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
{python} dft_worker.py .
"""


def script(p: dict, id: str, python: str) -> str:
    m = round(float(p["hours"]) * 60)
    line = lambda flag, v: f"#SBATCH --{flag}={v}\n" if v else ""
    return SBATCH.format(id=id, account=line("account", p["account"]), partition=line("partition", p["partition"]), cores=p["cores"],
                         mem_gb=p["mem_gb"], hh=m // 60, mm=m % 60, setup=p["setup"], python=python)


class Cluster:
    def __init__(self): self.client, self.p, self.lock = None, None, threading.RLock()

    @property
    def connected(self) -> bool:
        t = self.client
        return bool(t and t.is_active())

    def connect(self, profile: dict, password: str, code: str = "", trust: bool = False, port: int = 22) -> None:
        import paramiko
        for k in ("host", "user"):
            if not profile.get(k): raise ValueError(f"Fill in the {k} first.")
        t = paramiko.Transport(socket.create_connection((profile["host"], port), timeout=20))
        try:
            t.start_client(timeout=20)
            print_ = "SHA256:" + base64.b64encode(hashlib.sha256(t.get_remote_server_key().asbytes()).digest()).decode().rstrip("=")
            if profile.get("fingerprint") != print_:
                if not trust: raise NewHost(print_)
                profile["fingerprint"] = print_

            def answer(title, text, prompts):
                return [password if "assword" in q or not code else code for q, _ in prompts]
            done = False
            try: t.auth_interactive(profile["user"], answer); done = t.is_authenticated()
            except paramiko.BadAuthenticationType: pass
            if not done:
                left = t.auth_password(profile["user"], password, fallback=False)
                if left and not t.is_authenticated(): t.auth_interactive(profile["user"], answer)
            if not t.is_authenticated(): raise ValueError("The login was not accepted.")
            t.set_keepalive(60)
        except paramiko.AuthenticationException:
            t.close(); raise ValueError("The login was not accepted. Check the user name, password and code.")
        except Exception:
            t.close(); raise
        self.client, self.p = t, dict(profile)

    def close(self):
        if self.client: self.client.close()
        self.client = None

    def run(self, cmd: str, timeout: float = 60) -> tuple[int, str]:
        with self.lock:
            if not self.connected: raise ConnectionError("Not connected to the cluster.")
            ch = self.client.open_session(timeout=30); ch.settimeout(timeout); ch.set_combine_stderr(True)
            ch.exec_command("bash -lc " + shlex.quote(cmd)); out = b""
            while True:
                b = ch.recv(65536)
                if not b: break
                out += b
            return ch.recv_exit_status(), out.decode("utf-8", "replace")

    def _sftp(self):
        import paramiko
        return paramiko.SFTPClient.from_transport(self.client)

    def put(self, folder: str, files: dict[str, str]) -> None:
        with self.lock:
            code, out = self.run(f"mkdir -p {shlex.quote(folder)}")
            if code: raise RuntimeError(out)
            s = self._sftp()
            try:
                for n, text in files.items():
                    with s.open(f"{folder}/{n}", "w") as f: f.write(text.encode())
            finally: s.close()

    def get(self, path: str) -> str | None:
        with self.lock:
            s = self._sftp()
            try:
                with s.open(path) as f: f.prefetch(); return f.read().decode("utf-8", "replace")
            except FileNotFoundError: return None
            finally: s.close()

    # ------------------------------------------------------------ jobs
    @property
    def python(self) -> str: return f"$HOME/{self.p['folder']}/venv/bin/python"

    def ready(self) -> bool:
        return self.run(f"{self.python} -c 'import pyscf, geometric, pyscf.prop.nmr, basis_set_exchange'", 90)[0] == 0

    def install(self, setup_script: str) -> tuple[int, str]:
        self.put(self.p["folder"], {"setup_dft.sh": setup_script})
        return self.run(f"cd {shlex.quote(self.p['folder'])} && {self.p['setup'] or 'true'}\nVENV=$PWD/venv bash setup_dft.sh", 1800)

    def submit(self, id: str, files: dict[str, str]) -> str:
        d = f"{self.p['folder']}/runs/{id}"
        self.put(d, {**files, "job.sh": script(self.p, id, self.python)})
        code, out = self.run(f"cd {shlex.quote(d)} && rm -f result.json error.txt && sbatch --parsable job.sh")
        m = re.search(r"^(\d+)(;\S+)?\s*$", out, re.M)
        if code or not m: raise RuntimeError("The cluster refused the job:\n" + out.strip()[-600:])
        return m.group(1)

    def poll(self, jobs: list[str]) -> dict[str, str]:
        if not jobs: return {}
        code, out = self.run(f"squeue -h -o '%i %T' -u {shlex.quote(self.p['user'])}")
        if code: raise RuntimeError(out)                            # never mistake a failed squeue for a finished job
        seen = {l.split()[0]: l.split()[1] for l in out.splitlines() if len(l.split()) == 2}
        return {j: {"PENDING": "queued", "CONFIGURING": "queued"}.get(seen[j], "running") if j in seen else "ended" for j in jobs}

    def fetch(self, id: str, name: str) -> str | None: return self.get(f"{self.p['folder']}/runs/{id}/{name}")

    def cancel(self, job: str) -> None: self.run(f"scancel {shlex.quote(job)}")
