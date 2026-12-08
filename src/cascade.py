"""Shared logic for the ICD-11 cascade.

Used on Colab by icd11_pipeline.py and locally by evaluate.py.
Standard library only, so it runs on the local machine without extra packages.

Cascade (one input name):
  Step 1 + 2  Fine-tuned model answers 5 times (Assignment 5); self-consistency
              confirms the answer if at least N answers agree (Assignment 6).
  Step 3      RAG over diseases.txt (Assignment 7) for inputs SC could not confirm.
  Step 3b     RAG again with the name the agent expanded (e.g. LTBI -> latent tuberculosis).
  Step 4      ReAct agent with the WHO ICD-API search tool (Assignment 8)
              when RAG is not confident; its code is mapped to the knowledge-base code of
              the same family when they differ only in granularity (3A00 vs 3A00.0Z).
"""
import re
from collections import Counter

# ICD-11 MMS stem code, e.g. 1D22, DB10.0, 9C61.01 (same pattern as Assignments 5, 7 and 8)
CODE_PATTERN = r"[0-9A-Z][A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,2})?"
CODE_RE = re.compile(r"\b" + CODE_PATTERN + r"\b")
KB_LINE_RE = re.compile(r"The ICD11 code of (.+?) is (" + CODE_PATTERN + r")")


def extract_code(text):
    """Return the first ICD-11 code in a model reply such as 'ICD11:CA23.0', or None."""
    if not text:
        return None
    match = CODE_RE.search(text.upper())
    return match.group(0) if match else None


def contains_code(text, code):
    """Exact code match: DD91.0Z does not count as DD91.0, and 8A40.0 does not count as 8A40."""
    if not text or not code:
        return False
    pattern = re.compile(r"(?<![0-9A-Z])" + re.escape(code) + r"(?![0-9A-Za-z])(?!\.[0-9A-Za-z])")
    return bool(pattern.search(text))


def parse_kb(text):
    """Parse diseases.txt lines 'The ICD11 code of X is Y' into [(name, code), ...]."""
    entries = []
    for line in text.splitlines():
        match = KB_LINE_RE.search(line.strip())
        if match:
            entries.append((match.group(1).strip(), match.group(2)))
    return entries


def kb_name_for_code(chunk_text, code):
    """Find the disease name paired with `code` inside a retrieved chunk (None if absent)."""
    for line in chunk_text.splitlines():
        match = KB_LINE_RE.search(line.strip())
        if match and match.group(2) == code:
            return match.group(1).strip()
    return None


def code_stem(code):
    """Category stem of a code: 3A00.0Z -> 3A00, DD91.0 -> DD91."""
    return code.split(".")[0] if code else None


def kb_family_code(code, kb_codes_by_stem, kb_codes, tie_break=None):
    """Map a code to the knowledge-base code of the same family (same stem).

    Returns the code itself if it is already in the knowledge base, the only family member
    if there is one, the member chosen by `tie_break(candidates)` if there are several,
    and None if the family is not in the knowledge base.
    """
    if not code:
        return None
    if code in kb_codes:
        return code
    family = kb_codes_by_stem.get(code_stem(code), [])
    if not family:
        return None
    if len(family) == 1:
        return family[0]
    # prefer a direct parent or child, e.g. DD91.00 -> DD91.0 rather than DD91.1
    related = [c for c in family if code.startswith(c) or c.startswith(code)]
    if len(related) == 1:
        return related[0]
    pool = related or family
    return tie_break(pool) if tie_break else sorted(pool)[0]


def sc_vote(codes):
    """Majority vote over sampled codes. None (no code) counts as its own answer, as in Assignment 6."""
    if not codes:
        return None, 0
    top, count = Counter(codes).most_common(1)[0]
    return top, count


def is_abbreviation(name):
    """True for inputs such as IBS, LTBI or GERD."""
    return bool(re.fullmatch(r"[A-Z]{2,6}", name.strip()))


def decide(rec, kb_codes, min_agreement=4, require_kb_code=True,
           rag_min_similarity=0.5, fallback="best_effort", use_agent=True,
           use_rag2=True, use_kb_map=True):
    """Apply steps 1-4 to the recorded outputs of one input. Returns (final_code, step).

    use_rag2=False and use_kb_map=False reproduce the first version of the cascade.
    """
    # Steps 1 + 2: fine-tuned model with self-consistency
    majority, count = rec.get("sc_majority"), rec.get("sc_count", 0)
    if majority and count >= min_agreement and (not require_kb_code or majority in kb_codes):
        return majority, "SC"

    # Step 3: RAG, accepted only if the code is in the retrieved text and the
    # matched knowledge-base name is close enough to the input name
    if rec.get("rag_grounded") and rec.get("rag_similarity", 0.0) >= rag_min_similarity:
        return rec["rag_code"], "RAG"

    # Step 3b: RAG with the name the agent expanded, same acceptance rule
    if use_rag2 and rec.get("rag2_grounded") and rec.get("rag2_similarity", 0.0) >= rag_min_similarity:
        return rec["rag2_code"], "RAG-2"

    # Step 4: ReAct agent, accepted only if its code appears in a WHO ICD-API result;
    # optionally mapped to the knowledge-base code of the same family
    if use_agent and rec.get("agent_grounded"):
        code = (rec.get("agent_code_kb") if use_kb_map else None) or rec["agent_code"]
        return code, "Agent"

    # No step was confident
    if fallback == "best_effort":
        if rec.get("rag_grounded"):
            return rec["rag_code"], "Fallback-RAG"
        if use_rag2 and rec.get("rag2_grounded"):
            return rec["rag2_code"], "Fallback-RAG-2"
        if majority:
            code = (rec.get("sc_majority_kb") if use_kb_map else None) or majority
            return code, "Fallback-SC"
    return "unknown", "None"
