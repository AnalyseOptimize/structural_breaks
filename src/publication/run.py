"""Execute clean publication notebooks without relying on interactive state.

Usage: python -m src.publication.run [01 02 03 04]
"""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from .data import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", choices=["01", "02", "03", "04"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/publication/executed")
    parser.add_argument("--kernel", default="python3", help="Jupyter kernel registered for the publication environment")
    args = parser.parse_args()
    prefixes = args.notebooks or ["01", "02", "03", "04"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for prefix in prefixes:
        path, = (ROOT / "notebooks/publication").glob(f"{prefix}_*.ipynb")
        notebook = nbformat.read(path, as_version=4)
        print(f"Running {path.name}", flush=True)
        client = NotebookClient(notebook, timeout=1800, kernel_name=args.kernel,
                                resources={"metadata": {"path": str(ROOT)}})
        try:
            client.execute()
        finally:
            # Keep failed cells inspectable, and propagate their exception.
            nbformat.write(notebook, args.output_dir / path.name)
        print(f"Saved {args.output_dir / path.name}", flush=True)


if __name__ == "__main__":
    main()
