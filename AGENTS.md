# ICD11 Codes

Goal: test the accuracy of a program that identifies ICD-11 codes of diseases from approximate
names. The program combines course Assignments 5 to 8 into one cascade and runs on a Google
Colab GPU through the Colab MCP server.

## How the program works

| Step | Assignment | Method | Accepted when |
|---|---|---|---|
| 1 | A5 | Qwen2.5-7B-Instruct (4-bit) fine-tuned with LoRA on `data/fine_tuning_data.jsonl` | (feeds step 2) |
| 2 | A6 | Self-consistency: 5 sampled answers | at least 4 agree and the code exists in `data/diseases.txt` |
| 3 | A7 | RAG over `data/diseases.txt` (MiniLM embeddings, chunk 200, k = 3) | code is in the retrieved text and the matched name is similar to the input |
| 3b | A7 | RAG again with the name the agent expanded (LTBI -> latent tuberculosis) | same rule as step 3 |
| 4 | A8 | ReAct agent with the WHO ICD-API search tool | code appears in a tool result; mapped to the knowledge-base code of the same family (3A00.0Z -> 3A00) |

If no step is confident, the best remaining candidate is used and labeled as a fallback.
In analysis mode every step runs on every input, so `src/evaluate.py` can score each step.

## Layout

- `data/`: `input_data.csv` (Input_Name, ICD11, Real_Name), `fine_tuning_data.jsonl`, `diseases.txt`
- `src/icd11_pipeline.py`: the program (GPU); prints each input with its predicted code
- `src/cascade.py`: shared step logic (standard library)
- `src/evaluate.py`: local accuracy evaluation (standard library)
- `config/pipeline_config.json`: all settings
- `scripts/stage_run.py`: builds the minimal folder pushed to Colab
- `scripts/run_on_colab.sh`: installs packages and runs the program on Colab
- `.agents/skills/evaluate-icd11-colab/`: the evaluation skill
- `notebooks/ICD11_pipeline_manual_colab.ipynb`: manual fallback without MCP
- `docs/codex_prompts.md`: the prompts used to create and run the project
- `results/<run_id>/`: outputs of each run; `reports/`: summaries for the presentation

## Commands

- Local plumbing check (no GPU): `python src/icd11_pipeline.py --input data/input_data.csv --dry-run --out results/dry_run`
- Stage a run: `python scripts/stage_run.py --input data/input_data.csv`
- Evaluate a pulled run: `python src/evaluate.py --truth data/input_data.csv --run results/<run_id>`
- Full evaluation on Colab: use the `$evaluate-icd11-colab` skill.

## Rules

- Local scripts use only the Python standard library; GPU packages are installed on Colab only.
- Never sync the whole project to Colab; push only the staging folder from `scripts/stage_run.py`.
- Always release the Colab runtime with `colab_stop` when a run ends or fails.
- WHO ICD-API credentials come from the environment variables `ICD_CLIENT_ID` and
  `ICD_CLIENT_SECRET`. Never print them or write them to any file.
- Do not edit files in `data/`. Change settings only in `config/pipeline_config.json`.
- Thresholds tuned on `data/input_data.csv` are optimistic; say so when reporting them.
