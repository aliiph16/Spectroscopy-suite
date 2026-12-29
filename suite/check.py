"""Used by the launchers and the installer: succeeds only if everything the app needs is installed. With "all", DFT too."""
import sys
import ase, pandas, paramiko, periodictable, plotly, pyarrow, scipy, streamlit    # noqa: F401
from . import ir, manager, polymer                               # noqa: F401
if tuple(map(int, streamlit.__version__.split(".")[:2])) < (1, 68): raise SystemExit("Streamlit is too old: " + streamlit.__version__)
print("imports ok, streamlit", streamlit.__version__, "| xTB:", ir.ready() or "found")
if "all" in sys.argv:
    mode, why = manager.find_dft()
    print("DFT:", why)
    if ir.ready() or not mode: raise SystemExit("Something is missing.")
