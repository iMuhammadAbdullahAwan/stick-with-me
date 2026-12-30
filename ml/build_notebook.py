"""Make the Kaggle notebook from notebook.py. Code files are placed inside, so the notebook stands alone."""
import re, sys, pathlib, nbformat as nbf
H = pathlib.Path(__file__).parent; PIN = {"@PETS@": "ebb5f9e482d0597e7eb4a92f24c7275e83b96140", "@THINGS@": "bf2b52fe389d65b193ee3197e9d161a1e02106c6", "@WEIGHTS@": "1733532bd43743442077326e1efc556d7cfd025d"}
def main(out):
    t = (H/"notebook.py").read_text(); [t := t.replace(k, v) for k, v in PIN.items()]; cells = []; photos = H.parent/"docs/vote-photos.json"
    if photos.exists(): t = t.replace('VOTE_PHOTOS = ""', f"VOTE_PHOTOS = {photos.read_text().strip()!r}", 1)
    for part in re.split(r"(?m)^# %%", t)[1:]:
        head, _, body = part.partition("\n"); head = head.strip(); body = body.strip("\n")
        if head.startswith("embed"): f = head.split()[1]; cells.append(nbf.v4.new_code_cell("%%writefile {CODE}/"+f+"\n"+(H/f).read_text().rstrip()))
        elif "[markdown]" in head: cells.append(nbf.v4.new_markdown_cell("\n".join(re.sub(r"^# ?", "", l) for l in body.split("\n"))))
        elif body: cells.append(nbf.v4.new_code_cell(body))
    for i, c in enumerate(cells): c["id"] = f"c{i:02d}"
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "isGpuEnabled": True, "language": "python", "sourceType": "notebook"}}); nbf.validate(nb); nbf.write(nb, out); print(out, len(cells), "cells")
if __name__ == "__main__": main(sys.argv[1])
