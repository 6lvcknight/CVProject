"""Execute every notebook with this Python interpreter's kernel; save outputs."""

from pathlib import Path
import argparse
import tempfile
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
from ipykernel.kernelspec import write_kernel_spec

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", help="Execute only this notebook filename")
    args = parser.parse_args()
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if args.notebook:
        paths = [path for path in paths if path.name == args.notebook]
        if not paths:
            parser.error("Notebook filename not found")
    # Ephemeral kernel spec uses the current interpreter without modifying
    # the user's globally registered Jupyter kernels.
    with tempfile.TemporaryDirectory(prefix="visiontrack-kernel-") as directory:
        kernel = Path(directory) / "visiontrack"
        write_kernel_spec(path=str(kernel))
        manager = KernelSpecManager(kernel_dirs=[directory])
        for path in paths:
            notebook = nbformat.read(path, as_version=4)
            client = NotebookClient(notebook, timeout=300, kernel_name="visiontrack",
                                    resources={"metadata": {"path": str(path.parent)}})
            from jupyter_client import KernelManager
            client.km = KernelManager(kernel_name="visiontrack", kernel_spec_manager=manager)
            client.execute()
            nbformat.write(notebook, path)
            print(f"Executed {path.name}: {sum(c.cell_type == 'code' for c in notebook.cells)} code cells", flush=True)


if __name__ == "__main__":
    main()
