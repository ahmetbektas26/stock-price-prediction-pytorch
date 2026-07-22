"""Execute the project notebook from the repository root."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "stock_price_prediction.ipynb"
KERNEL_NAME = os.environ.get("JUPYTER_KERNEL", "python3")


def main() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=900,
        kernel_name=KERNEL_NAME,
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    client.execute()
    nbformat.write(notebook, NOTEBOOK)
    print(f"Executed and saved: {NOTEBOOK}")


if __name__ == "__main__":
    main()
