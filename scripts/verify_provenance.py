"""Check the public collaboration inventory without private repository access."""
import csv
import hashlib
import re
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/collaboration"
PEOPLE = {
    "Yunfan Cui": "fan-1-cui",
    "Shangwen Pei": "Scottt-booot",
    "Hengyi Xiang": "hengyixiang1506-star",
    "Hengrui Zhang": "Hengrui-bot",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    commits = rows(DOC / "development_records.csv")
    require(len(commits) == len({r["source_commit_sha"] for r in commits}) == 32, "history")
    require({r["author"] for r in commits} == set(PEOPLE), "authors")
    for r in commits:
        require(PEOPLE[r["author"]] == r["github_username"], "account mapping")
        require(re.fullmatch("[0-9a-f]{40}", r["source_commit_sha"]), "revision")
        require(date(2026, 10, 13) <= date.fromisoformat(r["date"]) <= date(2026, 12, 15), "date")
        require(r["integration_status"] in {"main", "branch"}, "source reachability")
        p = (ROOT / r["related_public_path"]).resolve()
        require(p.is_relative_to(ROOT) and p.exists(), str(p))
    manifest = rows(DOC / "artifact_provenance.csv")
    expected = {p.relative_to(ROOT).as_posix() for folder in ("results", "checkpoints", "supplementary")
                for p in (ROOT / folder).rglob("*.csv")}
    require(len(manifest) == len(expected) == 38 and
            {r["released_path"] for r in manifest} == expected, "CSV coverage")
    counts = Counter(r["transformation"] for r in manifest)
    require(counts == dict(identical=35, redacted=1, projection=1, recomputed=1), "categories")
    runs = ROOT / "results/training/runs.csv"
    for r in manifest:
        name = r["released_path"]
        p = ROOT / name
        kind = r["transformation"]
        require(r["verification_status"] == "matched" and digest(p) == r["released_sha256"], name)
        require(re.fullmatch("[0-9a-f]{64}", r["source_sha256"]), "source digest")
        if kind in ("identical", "redacted"):
            require(r["source_scope"] == "private" and r["source_revision"] in
                    {"e50d6adc7c6fa33a04a7a7ababb0a6d140cf1404",
                     "cc71e2e678f28d73047c6b2cd6ec086a8e028946"}, "private snapshot")
            if kind == "identical":
                require(digest(p) == r["source_sha256"], name)
            else:
                require(p == runs and len(rows(p)) == 9 and
                        not {"host", "run_id", "metrics_source"}.intersection(rows(p)[0]), name)
        elif kind == "projection":
            require(r["source_scope"] == "public" and r["source_revision"] == "ca68e2a"
                    and name == "checkpoints/checkpoint_manifest.csv"
                    and digest(runs) == r["source_sha256"], name)
            fields = ("seed", "group", "best_epoch", "selected_checkpoint_sha256")
            require(rows(p) == [{k: row[k] for k in fields} for row in rows(runs)], name)
        else:
            require(r["source_scope"] == "public" and r["source_revision"] == "e636cb0"
                    and name == "supplementary/estimates.csv"
                    and digest(ROOT / "results/decisions.npz") == r["source_sha256"], name)
    subprocess.run([sys.executable, str(ROOT / "scripts/supplement.py"), "--check"], check=True)
    print("PASS: 32 record references, four account mappings, 38 research CSVs.")
    print("Private revisions and original authorship are documented by the maintainers.")


if __name__ == "__main__":
    check()
