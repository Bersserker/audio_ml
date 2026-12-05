"""Execute notebook, saving outputs after every cell, including on failure."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.setdefault('MPLCONFIGDIR', str(root / 'artifacts/cache/matplotlib'))
os.environ.setdefault('IPYTHONDIR', str(root / 'artifacts/cache/ipython'))
os.environ.setdefault('JUPYTER_RUNTIME_DIR', str(root / 'artifacts/cache/jupyter'))
path = root / 'bird_audio.ipynb'
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': str(root)}})
# Explicit interpreter: no global kernel installation required.
from jupyter_client import KernelManager
client.km = KernelManager(kernel_name='python3')
client.km.kernel_spec.argv = [str(root / '.venv/bin/python'), '-m', 'ipykernel_launcher', '-f', '{connection_file}']
try:
    with client.setup_kernel():
        for index, cell in enumerate(nb.cells):
            if cell.cell_type == 'code':
                print(f'Executing cell {index + 1}/{len(nb.cells)}: {cell.source.splitlines()[0][:100]}', flush=True)
                client.execute_cell(cell, index)
                nbformat.write(nb, path)
                print(f'Saved outputs for cell {index + 1}', flush=True)
finally:
    nbformat.write(nb, path)
    if client.km is not None and client.km.has_kernel:
        client.km.shutdown_kernel(now=True)
