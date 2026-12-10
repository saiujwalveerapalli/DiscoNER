import os, sys, tempfile
from pathlib import Path
_tmp = tempfile.mkdtemp(prefix="disconer-test-")
os.environ["DISCONER_DATA"] = _tmp
os.environ.pop("DISCONER_DB", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
