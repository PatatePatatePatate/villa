"""Download a public PHerc0139 stack into the directory specified by Q."""
import json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

url = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
       "PHerc0139/segments/20250108000002-w027_2025010845/surface-volumes/"
       "9.362um-1.2m-113keV-volume-20250728140407-t2.zarr/0/")
root = Path(os.environ["Q"]) / "combo"
root.mkdir(exist_ok=True, parents=True)

def get(key):
    path = root/key.replace("/","_")
    if not path.exists():
        temp = path.with_suffix(".partial")
        subprocess.run(["curl","-fsSL","--retry","3","--max-time","75","--retry-all-errors",
                        url+key,"-o",str(temp)],check=True)
        temp.replace(path)
    return path

m = json.loads(get(".zarray").read_text())
assert m['dtype']=="|u1" and m["compressor"] is None and m["order"]=="C"
assert m['chunks']==[28,128,128] and m["dimension_separator"]=="/"
keys = [f"0/{y}/{x}" for y in range(26,30) for x in range(24,32)]
with ThreadPoolExecutor(2) as pool:
    chunks = [np.fromfile(p,dtype="u1").reshape(m["chunks"]) for p in pool.map(get,keys)]
image = np.stack(chunks).reshape(4,8,28,128,128).transpose(2,0,3,1,4).reshape(28,512,1024)
image.tofile(root/"stack.u8")
print(image.shape, image.min(),image.max(),image.mean())
