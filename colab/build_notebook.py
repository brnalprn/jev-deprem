"""Turn jev_colab.py (cells marked with '# %%') into jev_colab.ipynb for Colab."""
import re
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
src = (HERE / "jev_colab.py").read_text(encoding="utf-8")
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = block.partition("\n")
    if header.strip() == "[markdown]":
        lines = [line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.strip().splitlines()]
        cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
    else:
        title = header.strip()
        cells.append(nbformat.v4.new_code_cell((f"# {title}\n" if title else "") + body.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
})
nbformat.write(nb, HERE / "jev_colab.ipynb")
print(f"{len(cells)} cells -> jev_colab.ipynb")
