# Prompts used in Codex

## Create the project (Step 3 of the assignment)

I want to set up a new Codex project with title: "ICD11 Codes".
the project goal is to test accuracy of a program to identify ICD11 codes of diseases.
For this purpose, a code is developed to receive an input file and print their ICD11 codes besides their name.
The code can be run on my Google Colab account to use GPUs.
The colab is already configured as an MCP server in Codex, therefore, you can run code in Colab.
The code need fine tuning JSONL, diseases.txt , and an input file to be executed.
design the new project with a file structure, required files and tools for this Codex project.
define a skill (evaluate-icd11-colab) to run the code on Colab for an input csv file containing name and real ICD11 codes and calculate accuracy of program.
finally give me a zip file containing all files and folder and a path to copy it.
All required files exists in "...\Documents\Codex\Input\steps" folder

## Run the evaluation

Use $evaluate-icd11-colab skill to evaluate data/input_data.csv and calculate the accuracy.

## Quick smoke test (optional, about 10 minutes)

Use $evaluate-icd11-colab skill to evaluate data/input_data.csv with LIMIT=5 as a smoke test.
