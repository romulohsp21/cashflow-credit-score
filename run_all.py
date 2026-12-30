"""Run the whole project end to end.

    python run_all.py              # download data (if needed), analysis, tutorial notebook
    python run_all.py --no-notebook
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cfscore import download, pipeline  # noqa: E402


def run_notebook():
    import os

    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    # make the kernel's "python" the interpreter running this script (same packages)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

    path = ROOT / "notebooks" / "tutorial.ipynb"
    nb = nbformat.read(path, as_version=4)
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(path.parent)}})
    nbformat.write(nb, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-notebook", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    print("== download / verify raw data")
    download.download()
    print("== analysis")
    pipeline.run()
    if not args.no_notebook:
        print("== executing notebooks/tutorial.ipynb")
        run_notebook()
    print(f"== all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
