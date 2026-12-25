"""Execute the notebooks in order, updating embedded outputs and results."""
import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="python3")
    args = parser.parse_args()
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        print(f"Executing {path.name}...", flush=True)
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        NotebookClient(
            notebook, timeout=300, kernel_name=args.kernel,
            resources={"metadata": {"path": str(ROOT / "notebooks")}},
        ).execute()
        nbformat.write(notebook, path)
        print(f"OK: {path.name}", flush=True)


if __name__ == "__main__":
    main()
