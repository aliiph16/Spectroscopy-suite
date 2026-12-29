"""Runs the app for the desktop icon, and ends by itself 3 minutes after the last window is closed.
Calculations that are still running on this computer are finished first."""
import os, sys, threading, time

IDLE, NEVER = float(os.environ.get("SUITE_IDLE", 180)), 900         # seconds without a window; without ever having had one


def busy() -> bool:
    m = sys.modules.get("suite.manager")
    return any(x.busy() for x in list(m.LIVE)) if m else False


def windows() -> int:
    from streamlit import runtime
    return runtime.get_instance()._session_mgr.num_active_sessions() if runtime.exists() else 0


def watch() -> None:
    """Counts only while the computer is awake, so waking from sleep never closes the app."""
    empty, had = 0.0, False
    while True:
        time.sleep(5)
        try: n = windows()
        except Exception: n = 1                                    # unsure, so keep running
        had = had or n > 0
        empty = 0.0 if n or busy() else empty + 5
        if empty >= (IDLE if had else NEVER): os._exit(0)


if __name__ == "__main__":
    from streamlit.web import cli
    threading.Thread(target=watch, daemon=True).start()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, here); os.chdir(here)
    sys.argv = ["streamlit", "run", os.path.join(here, "app.py"), "--server.port", sys.argv[1], "--server.headless", "true",
                "--server.address", "localhost", "--server.fileWatcherType", "none", "--client.toolbarMode", "minimal"]
    cli.main()
