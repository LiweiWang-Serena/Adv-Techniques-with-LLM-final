"""Compare pipeline predictions with the real ICD-11 codes and report accuracy.

Standard library only (runs on the local machine with plain Python).

Usage:
    python3 src/evaluate.py --truth data/input_data.csv --run results/<run_id>
    python3 src/evaluate.py --run results/<new_run> --baseline results/<old_run>

Writes into the run folder:
    metrics.json   all numbers
    summary.md     tables for the report (also copied to reports/latest_summary.md)
    errors.csv     wrong predictions with every step's candidate answer

Because every step runs on every input (analysis mode), the cascade can be re-applied
offline. That gives the ablation of each refinement and a dev/test split: thresholds are
chosen on the first half of the inputs and reported on the second half.
"""
import argparse
import csv
import json
import shutil
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade import decide, is_abbreviation, parse_kb  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STEP_ORDER = ["SC", "RAG", "RAG-2", "Agent", "Fallback-RAG", "Fallback-RAG-2", "Fallback-SC", "None"]


def read_truth(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "ICD11" not in rows[0]:
        sys.exit(f"{path} needs the columns Input_Name and ICD11")
    name_col = "Input_Name" if "Input_Name" in rows[0] else list(rows[0])[0]
    return [(r[name_col].strip(), r["ICD11"].strip().upper()) for r in rows if r[name_col].strip()]


def pct(a, b):
    return round(100.0 * a / b, 1) if b else 0.0


def load_run(run, truth):
    details = [json.loads(line) for line in open(run / "details.jsonl", encoding="utf-8") if line.strip()]
    info = json.load(open(run / "run_info.json", encoding="utf-8"))
    missing = [d["input_name"] for d in details if d["input_name"] not in truth]
    if missing:
        sys.exit(f"{len(missing)} predicted names in {run} are not in the truth file, e.g. {missing[:3]}")
    for d in details:
        d["truth"] = truth[d["input_name"]]
        d["correct"] = d["final_code"] == d["truth"]
    return details, info


def accuracy(details, kb_codes, setting):
    hits = sum(decide(d, kb_codes, **setting)[0] == d["truth"] for d in details)
    return pct(hits, len(details))


def main():
    p = argparse.ArgumentParser(description="Evaluate an ICD-11 pipeline run")
    p.add_argument("--truth", default=str(ROOT / "data" / "input_data.csv"))
    p.add_argument("--run", required=True, help="run folder containing details.jsonl and run_info.json")
    p.add_argument("--baseline", default=None, help="optional earlier run folder to compare with")
    p.add_argument("--kb", default=str(ROOT / "data" / "diseases.txt"))
    p.add_argument("--report-copy", default=str(ROOT / "reports" / "latest_summary.md"))
    args = p.parse_args()

    truth = dict(read_truth(args.truth))
    kb_codes = {c for _, c in parse_kb(Path(args.kb).read_text(encoding="utf-8-sig"))}
    run = Path(args.run)
    details, info = load_run(run, truth)
    cfg = info["config"]
    n = len(details)
    half = n // 2
    dev, test = details[:half], details[half:]
    use_agent = bool(info.get("agent_enabled"))
    casc = cfg.get("cascade", {})
    configured = {"min_agreement": cfg["self_consistency"]["min_agreement"],
                  "require_kb_code": cfg["self_consistency"]["require_kb_code"],
                  "rag_min_similarity": cfg["rag"]["min_similarity"],
                  "fallback": casc.get("fallback", "best_effort"), "use_agent": use_agent,
                  "use_rag2": casc.get("use_rag2", False), "use_kb_map": casc.get("use_kb_map", False)}

    # ---------- overall and per final step ----------
    correct = sum(d["correct"] for d in details)
    by_step = {}
    for d in details:
        s = by_step.setdefault(d["final_step"], {"n": 0, "correct": 0})
        s["n"] += 1
        s["correct"] += d["correct"]
    for s in by_step.values():
        s["accuracy_pct"] = pct(s["correct"], s["n"])

    # ---------- each method on its own ----------
    sc_n, req_kb = configured["min_agreement"], configured["require_kb_code"]
    confirmed = [d for d in details if d.get("sc_majority") and d.get("sc_count", 0) >= sc_n
                 and (not req_kb or d["sc_majority"] in kb_codes)]
    agent_ran = [d for d in details if "agent_grounded" in d]
    rag2_ran = [d for d in details if "rag2_code" in d]
    standalone = {
        "A5 fine-tuned model (majority of 5 answers)": pct(sum(d.get("sc_majority") == d["truth"] for d in details), n),
        f"A6 SC-confirmed answers: coverage (N={sc_n})": pct(len(confirmed), n),
        f"A6 SC-confirmed answers: accuracy (N={sc_n})": pct(sum(d["sc_majority"] == d["truth"] for d in confirmed), len(confirmed)),
        "A7 RAG alone": pct(sum(d.get("rag_code") == d["truth"] for d in details), n),
        "A7 RAG with the agent's expanded name (inputs where it ran)":
            pct(sum(d.get("rag2_code") == d["truth"] for d in rag2_ran), len(rag2_ran)) if rag2_ran else None,
        "A8 agent alone": pct(sum(d.get("agent_code") == d["truth"] for d in agent_ran), len(agent_ran)) if agent_ran else None,
        "A8 agent with knowledge-base family mapping":
            pct(sum((d.get("agent_code_kb") or d.get("agent_code")) == d["truth"] for d in agent_ran), len(agent_ran)) if agent_ran else None,
    }
    candidates = lambda d: {d.get("sc_majority"), d.get("sc_majority_kb"), d.get("rag_code"),  # noqa: E731
                            d.get("rag2_code"), d.get("agent_code"), d.get("agent_code_kb")}
    standalone["Upper bound (any step correct)"] = pct(sum(d["truth"] in candidates(d) for d in details), n)

    # ---------- input types ----------
    groups = {}
    for d in details:
        g = groups.setdefault("abbreviation" if is_abbreviation(d["input_name"]) else "other approximate name",
                              {"n": 0, "correct": 0})
        g["n"] += 1
        g["correct"] += d["correct"]
    for g in groups.values():
        g["accuracy_pct"] = pct(g["correct"], g["n"])

    # ---------- ablation of the refinements (configured thresholds) ----------
    ablation = []
    for rag2, kbmap in ((False, False), (True, False), (False, True), (True, True)):
        setting = dict(configured, use_rag2=rag2, use_kb_map=kbmap)
        ablation.append({"use_rag2": rag2, "use_kb_map": kbmap, "accuracy_pct": accuracy(details, kb_codes, setting),
                         "dev_pct": accuracy(dev, kb_codes, setting), "test_pct": accuracy(test, kb_codes, setting)})

    # ---------- threshold sweep: choose on dev, report on test ----------
    sweep = []
    for n_agree, require_kb, sim, rag2, kbmap in product((3, 4, 5), (True, False),
                                                         (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01),
                                                         (False, True), (False, True)):
        setting = dict(configured, min_agreement=n_agree, require_kb_code=require_kb,
                       rag_min_similarity=sim, use_rag2=rag2, use_kb_map=kbmap)
        sweep.append({"min_agreement": n_agree, "require_kb_code": require_kb, "rag_min_similarity": sim,
                      "use_rag2": rag2, "use_kb_map": kbmap,
                      "dev_pct": accuracy(dev, kb_codes, setting), "test_pct": accuracy(test, kb_codes, setting),
                      "all_pct": accuracy(details, kb_codes, setting)})
    best_dev = max(sweep, key=lambda r: (r["dev_pct"], -abs(r["rag_min_similarity"] - 0.5)))
    configured_row = {"dev_pct": accuracy(dev, kb_codes, configured), "test_pct": accuracy(test, kb_codes, configured),
                      "all_pct": pct(correct, n)}

    # ---------- baseline comparison ----------
    baseline = None
    if args.baseline:
        b_details, b_info = load_run(Path(args.baseline), truth)
        b_half = len(b_details) // 2
        baseline = {"run": Path(args.baseline).name,
                    "all_pct": pct(sum(d["correct"] for d in b_details), len(b_details)),
                    "dev_pct": pct(sum(d["correct"] for d in b_details[:b_half]), b_half),
                    "test_pct": pct(sum(d["correct"] for d in b_details[b_half:]), len(b_details) - b_half)}

    metrics = {"run": run.name, "inputs": n, "correct": correct, "accuracy_pct": pct(correct, n),
               "by_final_step": by_step, "standalone_pct": standalone, "by_input_type": groups,
               "ablation": ablation, "configured_split": configured_row, "best_on_dev": best_dev,
               "baseline": baseline, "threshold_sweep": sweep,
               "settings": {"self_consistency": cfg["self_consistency"], "rag": cfg["rag"],
                            "agent": cfg["agent"], "fine_tuning": cfg["fine_tuning"],
                            "cascade": casc, "agent_enabled": use_agent},
               "final_training_loss": info.get("final_training_loss"), "timings": info.get("timings"),
               "gpu": info.get("gpu")}
    json.dump(metrics, open(run / "metrics.json", "w", encoding="utf-8"), indent=2)

    with open(run / "errors.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Input_Name", "Real_ICD11", "Predicted", "Step", "SC_majority", "SC_count", "RAG_code",
                    "RAG_matched_name", "RAG_similarity", "RAG2_query", "RAG2_code", "RAG2_similarity",
                    "Agent_code", "Agent_code_KB"])
        for d in details:
            if not d["correct"]:
                w.writerow([d["input_name"], d["truth"], d["final_code"], d["final_step"], d.get("sc_majority"),
                            d.get("sc_count"), d.get("rag_code"), d.get("rag_matched_name"), d.get("rag_similarity"),
                            d.get("rag2_query"), d.get("rag2_code"), d.get("rag2_similarity"),
                            d.get("agent_code"), d.get("agent_code_kb")])

    # ---------- summary.md ----------
    L = [f"# ICD-11 pipeline evaluation ({run.name})", "", f"**Accuracy: {correct}/{n} = {pct(correct, n)}%**", ""]
    if baseline:
        L += ["## Compared with the baseline run", "", "| Run | All inputs | First half (dev) | Second half (test) |",
              "|---|---|---|---|",
              f"| Baseline {baseline['run']} | {baseline['all_pct']}% | {baseline['dev_pct']}% | {baseline['test_pct']}% |",
              f"| This run {run.name} | {configured_row['all_pct']}% | {configured_row['dev_pct']}% | {configured_row['test_pct']}% |", ""]
    L += ["## Settings", "",
          f"- Fine-tuning (A5): batch size {cfg['fine_tuning']['batch_size']}, learning rate {cfg['fine_tuning']['learning_rate']}, "
          f"steps {cfg['fine_tuning']['max_steps']}, LoRA rank {cfg['fine_tuning']['lora_rank']}; final training loss {info.get('final_training_loss')}",
          f"- Self-consistency (A6): {cfg['self_consistency']['n_samples']} samples, confirmed if at least {sc_n} agree "
          f"(temperature {cfg['self_consistency']['temperature']}); code must exist in the knowledge base: {req_kb}",
          f"- RAG (A7): {cfg['rag']['embedding_model']}, chunk size {cfg['rag']['chunk_size']}, overlap {cfg['rag']['chunk_overlap']}, "
          f"k = {cfg['rag']['k']}; accepted if grounded and name similarity >= {cfg['rag']['min_similarity']}",
          f"- Agent (A8): WHO ICD-API (release {cfg['agent']['icd_release']}), prompt {cfg['agent']['prompt']}, "
          f"max steps {cfg['agent']['max_steps']}, max results {cfg['agent']['max_results']}; enabled: {use_agent}",
          f"- Refinements: RAG with expanded names {configured['use_rag2']}, knowledge-base family mapping {configured['use_kb_map']}; "
          f"fallback {configured['fallback']}", ""]
    L += ["## Accuracy by final step", "", "| Step | Inputs | Correct | Accuracy |", "|---|---|---|---|"]
    for step in sorted(by_step, key=lambda s: STEP_ORDER.index(s) if s in STEP_ORDER else 99):
        s = by_step[step]
        L.append(f"| {step} | {s['n']} | {s['correct']} | {s['accuracy_pct']}% |")
    L += ["", "## Each method on its own", "", "| Method | Value |", "|---|---|"]
    for k, v in standalone.items():
        L.append(f"| {k} | {'n/a' if v is None else str(v) + '%'} |")
    L += ["", "## Effect of each refinement (configured thresholds)", "",
          "| RAG with expanded names | Knowledge-base mapping | All | First half | Second half |", "|---|---|---|---|---|"]
    for a in ablation:
        L.append(f"| {a['use_rag2']} | {a['use_kb_map']} | {a['accuracy_pct']}% | {a['dev_pct']}% | {a['test_pct']}% |")
    L += ["", "## Threshold tuning without peeking at the test half", "",
          "Thresholds are chosen on the first half of the inputs and reported on the second half.", "",
          "| Setting | min_agreement | require_kb | rag_min_similarity | RAG-2 | KB map | First half | Second half |",
          "|---|---|---|---|---|---|---|---|",
          f"| Configured | {configured['min_agreement']} | {configured['require_kb_code']} | {configured['rag_min_similarity']} | "
          f"{configured['use_rag2']} | {configured['use_kb_map']} | {configured_row['dev_pct']}% | {configured_row['test_pct']}% |",
          f"| Best on first half | {best_dev['min_agreement']} | {best_dev['require_kb_code']} | {best_dev['rag_min_similarity']} | "
          f"{best_dev['use_rag2']} | {best_dev['use_kb_map']} | {best_dev['dev_pct']}% | {best_dev['test_pct']}% |"]
    L += ["", "## By input type", "", "| Input type | Inputs | Accuracy |", "|---|---|---|"]
    for k, g in groups.items():
        L.append(f"| {k} | {g['n']} | {g['accuracy_pct']}% |")
    if info.get("timings"):
        L += ["", "## Run time (seconds)", "", "| Stage | Seconds |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in info["timings"].items()]
    L += ["", f"Wrong predictions: {n - correct} (see errors.csv)"]
    summary = "\n".join(L) + "\n"
    (run / "summary.md").write_text(summary, encoding="utf-8")
    if args.report_copy:
        Path(args.report_copy).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / "summary.md", args.report_copy)
    print(summary)


if __name__ == "__main__":
    main()
