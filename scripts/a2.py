"""Rebuild matched summaries from the two sets of condition counts."""
from pathlib import Path
from statistics import mean, stdev
import csv, json, hashlib, os, sys
from fractions import Fraction as F
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]
work = root / "build"
work.mkdir(exist_ok=True)
os.chdir(work)
if not __debug__: raise RuntimeError("Checks require assertions")
main = root/"results/inputs"
sup = root/"results/cross_dataset"
hashes = {}
def read(p):
    p = Path(p)
    b = p.read_bytes()
    hashes[os.path.relpath(p,root)] = hashlib.sha256(b).hexdigest()
    return b.decode("utf-8-sig")
def rows(p):
    return list(csv.DictReader(read(p).splitlines()))
def write(p, data):
    with open(p, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
models = ["S0","S_A","S_AR"]
metrics = models + ["AR_minus_A","A_minus_CE","AR_minus_CE"]
seeds = ["42","2026","4220"]
primary = json.loads(read(main/"primary_input_manifest.json"))
weights = {str(r["seed"]):r["selected_checkpoint_sha256"] for r in primary["runs"]}
runs = {(r["seed"],r["group"]):r for r in rows(root/"results/training/runs.csv")}
inputs = rows(sup/"inputs.csv")
assert len(inputs)==len(runs)==9 and {(r["seed"],r["model"]) for r in inputs}==set(runs)
for r in inputs:
    s,m = r["seed"],r["model"]
    run = runs[s,m]
    assert int(run["epochs_completed"])==200 and int(run["total_updates"])==70400
    assert r["selected_epoch"]==run["best_epoch"]
    assert r["actual_sha256"]==r["primary_sha256"]==weights[s][m]==run["selected_checkpoint_sha256"]
    
ref = rows(main/"primary-results/per_seed_accuracy.csv")
conditions = sorted({r["condition"] for r in ref})
assert len(ref)==75 and len(conditions)==25
def family(c):
    return "clean" if c=="clean" else "chain" if "_then_" in c else "single"
def measures(v):
    ce,a,ar = v
    return v+[ar-a,a-ce,ar-ce]
archive = rows("analysis/family.csv")
summary, cells, lines = [],[],[]
for dataset,n in [("CIFAR-10.1",2000),("CIFAR-10 test",10000)]:
    for s in seeds:
        if n==10000:
            folder=sup/("seed"+s)
            meta=json.loads(read(folder/"manifest.json"))
            assert sorted(meta["conditions"])==conditions and meta["view_seed"]==42
            raw=[r for r in rows(folder/"accuracy.csv") if r["model"] in models]
            counts={(r["condition"],r["model"]):int(r["correct"]) for r in raw}
            assert len(counts)==len(raw)==75
        else:
            counts={(r["condition"],m):round(float(r[m])*20) for r in ref if r["seed"]==s for m in models}
        for c in conditions:
            vals=[counts[c,m] for m in models]
            cells.append(dict(dataset=dataset,seed=s,condition=c,n=n,
                              **{m+"_correct":x for m,x in zip(models,vals)},
                              **dict(zip(metrics,measures([100*x/n for x in vals])))))
    for f,k in [("clean",1),("single",12),("chain",12)]:
        block=[]
        for s in seeds:
            subset=[r for r in cells if r["dataset"]==dataset and r["seed"]==s and family(r["condition"])==f]
            assert len(subset)==k
            v=measures([F(100*sum(r[m+"_correct"] for r in subset),n*k) for m in models])
            for j,key in enumerate(metrics):
                assert abs(mean(r[key] for r in subset)-float(v[j]))<1e-8
            block.append(v)
        avg=list(map(mean,zip(*block)))
        sd=list(map(stdev,zip(*block)))
        if n==2000:
            for i,key in enumerate(["delta_s","g_a","g_ar"],3):
                a,=[r for r in archive if r["variant"]=="primary" and r["family"]==f and r["metric"]==key]
                for field,x in zip(["mean_pp"]+["seed_"+s+"_pp" for s in seeds],[avg[i]]+[b[i] for b in block]):
                    assert abs(float(a[field])-float(x))<1e-8
        for label,v in zip(seeds+["mean","sample_sd"],block+[avg,sd]):
            summary.append(dict(dataset=dataset,family=f,seed=label,conditions=k,images_per_condition=n,
                                **dict(zip(metrics,map(float,v)))))
        lines.append("| "+dataset+" | "+f+" | "+" | ".join(f"{float(x):.2f} ± {y:.2f}" for x,y in zip(avg,sd))+" |")
write("analysis/cross_dataset.csv",summary)
write("analysis/a2_cells.csv",cells)
Path("tables/a2.md").write_text("""# Matched student checkpoints across datasets

Mean ± sample SD across three runs. Accuracies use %, differences use pp. Each run weights the 12 conditions within each corruption family equally. The SD of a contrast uses within-run differences. Run variation includes device and software differences.

| Dataset | Family | CE | A | AR | AR − A | A − CE | AR − CE |
|---|---|---:|---:|---:|---:|---:|---:|
"""+"\n".join(lines)+"\n",encoding="utf8")
Path("figures/a2").mkdir(exist_ok=True)
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":8,"axes.spines.top":False,
    "axes.spines.right":False,"svg.hashsalt":"matched"})
fig, ax = plt.subplots(figsize=(3.54,3.6),layout="constrained")
ax.axvline(0,color="#758390",ls="--",lw=.7)
ys=[]; labels=[]
for i,(f,title) in enumerate([("clean","Clean"),("single","Single"),("chain","Chain")]):
    for j,(key,lab) in enumerate(zip(metrics[3:],["AR − A","A − CE","AR − CE"])):
        y=9-i*3.6-j
        ys.append(y)
        labels.append((title+"    " if j==0 else "")+lab)
        for d,(ds,col,m) in enumerate([("CIFAR-10.1","#166699","o"),("CIFAR-10 test","#B04913","s")]):
            vals={r["seed"]:r[key] for r in summary if r["dataset"]==ds and r["family"]==f}
            ax.errorbar(vals["mean"],y+.14-d*.28,xerr=vals["sample_sd"],fmt=m,color=col,
                        markersize=3.6,capsize=1.7,lw=.9,label=ds if i==j==0 else None)
for sep in [6.2,2.6]: ax.axhline(sep,color="#CBD4DA",lw=.55)
ax.set(yticks=ys,yticklabels=labels,xticks=[-6,-4,-2,0,2,4],xlabel="Accuracy difference (pp)",xlim=(-7.2,4.6))
ax.legend(loc="lower center",bbox_to_anchor=(.43,1),ncol=2,frameon=False,fontsize=7.5,columnspacing=.9,handletextpad=.4)
fig.savefig("figures/a2/6_cross_dataset.pdf",metadata={"CreationDate":None})
fig.savefig("figures/a2/6_cross_dataset.svg",metadata={"Date":None})
fig.savefig("figures/a2/6_cross_dataset.png",dpi=600)
Path("a2_validation.json").write_text(json.dumps(dict(input_commit="9aec1e96731e95b102323018ff29be588feedf35",
    python=sys.version,matplotlib=mpl.__version__,input_sha256=hashes,matched_weights=len(inputs),test_cells=225,
    summary_rows=len(summary),aggregate_checks="PASS",evidence="Archived hashes, not a fresh model hash",
    primary_reference_checks=36),indent=2)+"\n",encoding="utf8")
