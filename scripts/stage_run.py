"""Build the focused staging folder that is pushed to Colab (standard library only).

Only the files the run needs are copied, as the colab-mcp guide recommends:
    <stage>/scripts/run_on_colab.sh
    <stage>/src/icd11_pipeline.py, <stage>/src/cascade.py
    <stage>/config/pipeline_config.json
    <stage>/data/fine_tuning_data.jsonl, <stage>/data/diseases.txt, <stage>/data/<input csv>

Usage:
    python scripts/stage_run.py --input data/input_data.csv
Prints a JSON summary with the run_id, local stage folder and remote paths for the skill.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REMOTE_BASE = "/content/workspaces/icd11"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_input(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = [r for r in reader]
    if "Input_Name" not in fields:
        sys.exit(f"ERROR: {path} must have an Input_Name column (found {fields})")
    if "ICD11" not in fields:
        print(f"WARNING: {path} has no ICD11 column, so accuracy cannot be computed", file=sys.stderr)
    empty = sum(1 for r in rows if not r["Input_Name"].strip())
    return {"rows": len(rows), "empty_names": empty, "columns": fields}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/input_data.csv", help="input CSV, relative to the project root")
    p.add_argument("--stage", default=".colab_stage/icd11", help="local staging folder (recreated)")
    p.add_argument("--run-id", default=None)
    args = p.parse_args()

    input_path = (ROOT / args.input).resolve()
    if not input_path.exists():
        sys.exit(f"ERROR: input file not found: {input_path}")
    check = validate_input(input_path)
    run_id = args.run_id or time.strftime("run_%Y%m%d_%H%M%S")

    stage = (ROOT / args.stage).resolve()
    if stage.exists():
        shutil.rmtree(stage)
    for sub in ("scripts", "src", "config", "data"):
        (stage / sub).mkdir(parents=True)

    copies = {
        ROOT / "src" / "icd11_pipeline.py": stage / "src" / "icd11_pipeline.py",
        ROOT / "src" / "cascade.py": stage / "src" / "cascade.py",
        ROOT / "config" / "pipeline_config.json": stage / "config" / "pipeline_config.json",
        ROOT / "data" / "fine_tuning_data.jsonl": stage / "data" / "fine_tuning_data.jsonl",
        ROOT / "data" / "diseases.txt": stage / "data" / "diseases.txt",
        input_path: stage / "data" / input_path.name,
    }
    for src, dst in copies.items():
        if not src.exists():
            sys.exit(f"ERROR: required file missing: {src}")
        shutil.copyfile(src, dst)

    # The shell script must have LF line endings, or bash on Colab fails with "$'\r': command not found"
    sh = (ROOT / "scripts" / "run_on_colab.sh").read_text(encoding="utf-8").replace("\r\n", "\n")
    (stage / "scripts" / "run_on_colab.sh").write_bytes(sh.encode("utf-8"))

    remote_source = f"{REMOTE_BASE}/source"
    remote_artifacts = f"{REMOTE_BASE}/artifacts/{run_id}"
    manifest = {
        "run_id": run_id,
        "input_csv": f"data/{input_path.name}",
        "input_check": check,
        "local_stage": str(stage),
        "remote_source": remote_source,
        "remote_artifacts": remote_artifacts,
        "local_results": str((ROOT / "results" / run_id).resolve()),
        "process_argv": ["bash", "scripts/run_on_colab.sh", f"data/{input_path.name}", run_id, remote_artifacts],
        "process_cwd": remote_source,
        "files": {str(p.relative_to(stage)).replace("\\", "/"): sha256(p)
                  for p in sorted(stage.rglob("*")) if p.is_file()},
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
