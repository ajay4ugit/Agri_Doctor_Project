import runpy
import sys
from pathlib import Path


repository_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repository_root))
runpy.run_path(str(repository_root / "streamlit_app.py"), run_name="__main__")
