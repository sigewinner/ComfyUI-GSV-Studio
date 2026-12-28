"""Run GSV Studio's HP5 worker with the local zero-initialized UVR implementation."""
from pathlib import Path
import runpy
import sys
root = Path(__file__).resolve().parent
sys.path.insert(0,str(root/'uvr'))
import vr
runpy.run_path(str(root.parent/'worker.py'),run_name='__main__')
