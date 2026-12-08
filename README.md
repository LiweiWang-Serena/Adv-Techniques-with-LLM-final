# ICD11 Codes

A Codex project that measures the accuracy of a program identifying ICD-11 codes from
approximate disease names. The program combines Assignments 5 to 8 and runs on Google Colab
through the Colab MCP server. See `AGENTS.md` for how the four steps work.

## 1. Environment (one time)

### macOS (Terminal)

```bash
# Codex desktop app: https://chatgpt.com/codex/  (drag it into Applications, then eject the installer)
git --version || xcode-select --install          # Git (and python3) come with the command line tools
python3 --version                                # any Python 3.9+ works for the local scripts
curl -LsSf https://astral.sh/uv/install.sh | sh  # uv; open a new Terminal window afterwards

git clone https://github.com/anluin/colab-mcp.git
cd colab-mcp
sh scripts/install.sh                            # one-time Google sign-in, then registers the server for Codex
```

### Windows (PowerShell)

```powershell
# Codex desktop app: https://chatgpt.com/codex/
winget install Python.Python.3.14
winget install --id astral-sh.uv -e      # type a normal hyphen in "-e", not an en dash

git clone https://github.com/anluin/colab-mcp.git
cd colab-mcp
.\scripts\install.ps1                    # one-time Google sign-in, then registers the server for Codex
uv run colab-mcp setup codex             # skip if install.ps1 already reported success
```

Restart Codex, open `/mcp` and check that `colab_health` reports that authentication is ready.
If the installer reports that the `codex` command is missing, install the Codex CLI
(`npm install -g @openai/codex`) and run `uv run colab-mcp setup codex` again.

## 2. WHO ICD-API credentials for step 4 (optional but recommended)

Register at https://icd.who.int/icdapi, sign in, and open "View API access key". Then store the
two values as environment variables (not in any project file).

macOS: apps opened from the Dock do not read `~/.zshrc`, so set the variables for apps with
`launchctl`, then quit and reopen Codex. Repeat after a restart of the Mac.

```bash
launchctl setenv ICD_CLIENT_ID "<your client id>"
launchctl setenv ICD_CLIENT_SECRET "<your client secret>"
```

Windows:

```powershell
[Environment]::SetEnvironmentVariable("ICD_CLIENT_ID", "<your client id>", "User")
[Environment]::SetEnvironmentVariable("ICD_CLIENT_SECRET", "<your client secret>", "User")
```

Restart Codex afterwards so it sees them. Without these variables the run still completes,
but step 4 (the agent) is skipped.

## 3. Open the project in Codex

Unzip this folder to `~/Documents/Codex/ICD11_Codes` (macOS) or
`C:\Users\<you>\Documents\Codex\ICD11_Codes` (Windows) and open that folder as a project in
Codex. Codex finds the skill in `.agents/skills/evaluate-icd11-colab`.

Optional local check (no GPU, about one second):

```bash
python3 src/icd11_pipeline.py --input data/input_data.csv --dry-run --out results/dry_run   # Windows: python
```

## 4. Run the evaluation

In Codex:

```
Use $evaluate-icd11-colab skill to evaluate data/input_data.csv and calculate the accuracy.
```

The skill stages the needed files, starts a T4 runtime, pushes the files, runs the program,
pulls the results, computes accuracy locally and releases the runtime. A full run takes about
30 to 45 minutes. For a quick test first, ask Codex to run the skill with `LIMIT=5`.

## 5. Outputs (Step 4 of the project)

- `results/<run_id>/predictions.csv`: each input name with its predicted code and the step that produced it
- `results/<run_id>/summary.md`: accuracy, accuracy by step, each assignment on its own, threshold sweep, run time
- `results/<run_id>/metrics.json`, `errors.csv`, `details.jsonl`, `pipeline.log`
- `reports/latest_summary.md`: copy of the latest summary

## Settings (`config/pipeline_config.json`)

| Step | Setting | Value | Source |
|---|---|---|---|
| A5 fine-tuning | batch size, learning rate, steps, LoRA rank | 4, 4e-4, 100, 32 | Assignment 5 baseline; replace with your best Section 5 values if they differ |
| A6 self-consistency | samples, agreement N, temperature | 5, 4, 0.7 | Assignment 6 |
| A6 extra check | confirmed code must exist in `diseases.txt` | true | added for the combined program |
| A7 RAG | embedding, chunk size, overlap, k | all-MiniLM-L6-v2, 200, 0, 3 | Assignment 7 (k raised from 1 to 3 in version 2) |
| A7 extra check | similarity of matched name to input | >= 0.5 | added for approximate names |
| A8 agent | prompt, max steps, max results | P1_rules, 4, 3 | Assignment 8 (P1 because inputs include abbreviations) |
| Version 2 | RAG again with the agent's expanded name; map codes to the knowledge-base family | on, on | refinements after the first full run (69%) |

## Comparing with an earlier run

```bash
python3 src/evaluate.py --run results/<new_run> --baseline results/<old_run>
```

The summary then shows both runs on all inputs, the first half and the second half, the effect
of each refinement, and thresholds chosen on the first half and reported on the second half.

## Manual fallback

If the MCP connection does not work, upload this folder as a zip to Colab and follow
`notebooks/ICD11_pipeline_manual_colab.ipynb`.

## Troubleshooting

- `colab_health` not ready: run `uv run colab-mcp auth` in the `colab-mcp` folder, then restart Codex.
- `$'\r': command not found` on Colab: the shell script has Windows line endings; always stage
  with `scripts/stage_run.py`, which fixes them.
- No GPU listed: Colab may have no free T4 at the moment; try again later.
- Agent skipped: the ICD-API variables are not visible to Codex; set them and restart Codex.
