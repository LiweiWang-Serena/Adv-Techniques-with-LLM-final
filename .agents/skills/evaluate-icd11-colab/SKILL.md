---
name: evaluate-icd11-colab
description: Run the combined ICD-11 program (LoRA fine-tuning, self-consistency, RAG and a ReAct agent with the WHO ICD-API) on a Google Colab GPU through the Colab MCP server, for an input CSV with the columns Input_Name and ICD11, then compare the predictions with the real ICD-11 codes and report accuracy. Use when asked to evaluate, test or measure the accuracy of the ICD11 program on a CSV file. Do not use for editing the pipeline code.
---

# Evaluate the ICD-11 program on Colab

The program (`src/icd11_pipeline.py`) only predicts codes. Accuracy is computed locally by
`src/evaluate.py`, which compares the predictions with the `ICD11` column of the input CSV.

## Inputs

- Input CSV, default `data/input_data.csv`: columns `Input_Name` (approximate disease name)
  and `ICD11` (real code).
- Required project files: `data/fine_tuning_data.jsonl`, `data/diseases.txt`,
  `src/icd11_pipeline.py`, `src/cascade.py`, `config/pipeline_config.json`,
  `scripts/run_on_colab.sh`, `scripts/stage_run.py`.
- Optional: local environment variables `ICD_CLIENT_ID` and `ICD_CLIENT_SECRET` (WHO ICD-API)
  for step 4. Without them the agent step is skipped and the run still completes.

## Workflow

1. **Local preflight.**
   - Run `python3 src/icd11_pipeline.py --input <csv> --dry-run --out results/dry_run`
     (use `python` if `python3` is not available, for example on Windows).
     It uses stub models and only checks files and plumbing. It must finish without errors.
     Never report dry-run numbers as results.
   - Check whether the ICD-API variables are set without printing their values:
     macOS/Linux `[ -n "$ICD_CLIENT_ID" ] && [ -n "$ICD_CLIENT_SECRET" ] && echo set || echo missing`,
     Windows PowerShell `[bool]$env:ICD_CLIENT_ID -and [bool]$env:ICD_CLIENT_SECRET`.
     If they are missing, tell the user that step 4 will be skipped and ask whether to continue.

2. **Stage.** Run `python3 scripts/stage_run.py --input <csv>` (or `python`). It prints a JSON manifest with
   `run_id`, `local_stage`, `remote_source`, `remote_artifacts`, `local_results`,
   `process_argv` and `process_cwd`. Use these values exactly in the next steps.

3. **Start Colab.**
   - Call `colab_health`. If authentication is not ready, stop and tell the user to run
     `uv run colab-mcp auth` in the `colab-mcp` folder.
   - Call `colab_start` with session `icd11-eval` and GPU `T4`.
   - Call `colab_inspect` for the session and confirm a GPU is listed. If not, call
     `colab_stop` and report the problem.

4. **Push.** Call `colab_workspace_sync` with direction `push`, local root = `local_stage`,
   remote root = `remote_source`. Sync only the staging folder, never the project root.

5. **Run.** Call `colab_process_start` with:
   - `argv` = `process_argv`, `cwd` = `process_cwd`, session `icd11-eval`;
   - `environment` = `ICD_CLIENT_ID` and `ICD_CLIENT_SECRET` copied from the local environment,
     only if both are set. Never show these values in messages, files or logs.
   - For a quick smoke test (only when the user asks for one), also set `LIMIT=5`.

6. **Monitor.** About every 60 seconds call `colab_process_status`, and read new output with
   `colab_process_output` (keep `next_offset`). Report the progress lines (setup, step 3 RAG,
   step 4 agent, fine-tuning, steps 1+2 SC). A full run on a T4 takes roughly 30 to 45 minutes.
   During long waits call `colab_keepalive` with `refresh=true`.

7. **Pull.** When the process exits, call `colab_workspace_sync` with direction `pull`,
   remote root = `remote_artifacts`, local root = `local_results`. Pull even if the exit code
   is not 0, so `pipeline.log` is available; in that case show the last 50 lines of output and
   skip to step 9.

8. **Evaluate locally.** Run
   `python3 src/evaluate.py --truth <csv> --run <local_results>` (or `python`).
   It writes `metrics.json`, `summary.md` and `errors.csv` into the run folder and copies the
   summary to `reports/latest_summary.md`.

9. **Clean up.** Always call `colab_stop` for session `icd11-eval` after pulling, including
   after any error. If a call fails with `runtime_replaced`, stop the stale session, start a
   new one and continue from step 4.

10. **Report** to the user:
    - accuracy as correct/total and percent;
    - the table of accuracy by final step (SC, RAG, Agent, fallback);
    - the accuracy of each assignment on its own and the threshold sweep from `summary.md`;
    - the main error patterns from `errors.csv`;
    - the settings from `config/pipeline_config.json`, the run time and the output paths.

## Rules

- Do not modify data files, the config or the pipeline during an evaluation run.
- Do not write credentials into files, prompts, commits or outputs.
- Keep results under `results/<run_id>/` only.
- Follow each Colab tool's schema from `tools/list` for exact parameter names instead of guessing.

## Outputs

- `results/<run_id>/predictions.csv`: Input_Name, Predicted_ICD11, Step
- `results/<run_id>/details.jsonl`: every step's answer for every input
- `results/<run_id>/run_info.json`, `pipeline.log`
- `results/<run_id>/metrics.json`, `summary.md`, `errors.csv`
- `reports/latest_summary.md`
