"""Rebuild statistics, tables and all six research figures under build/."""
from pathlib import Path
import subprocess,sys,csv,math
root=Path(__file__).resolve().parents[1]
for n in ("verify_results","analyze","figures","a2"):
    subprocess.run([sys.executable,str(root/"scripts"/(n+".py"))],check=True)
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
names = ("a2_cells", "calibration", "conditions", "correlation", "cross_dataset",
         "events", "family", "order_effects", "sensitivity")
for name in names:
    f = root / "build/analysis" / (name + ".csv")
    r=read(f)
    expected=read(root/"results"/("cross_dataset" if f.stem in ["a2_cells","cross_dataset"] else "primary")/f.name)
    if len(r)!=len(expected) or not r or r[0].keys()!=expected[0].keys(): raise ValueError(f.name)
    for x,y in zip(r,expected):
        for k,v in x.items():
            if v!=y[k] and not math.isclose(float(v),float(y[k]),abs_tol=1e-8):raise ValueError((f.name,k,v,y[k]))
    print("Matched",f.name,len(r))
