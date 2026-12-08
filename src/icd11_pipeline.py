"""ICD-11 code identification: Assignments 5-8 combined into one cascade.

  Step 1 (Assignment 5)  LoRA fine-tuned Qwen2.5-7B answers "What is the ICD11 code of X?"
  Step 2 (Assignment 6)  Self-consistency: 5 sampled answers, confirmed if at least N agree
                         and the code exists in the knowledge base.
  Step 3 (Assignment 7)  RAG over diseases.txt (chunk 200, overlap 0, k = 1) for inputs that
                         SC could not confirm.
  Step 4 (Assignment 8)  ReAct agent with the WHO ICD-API as its search tool when RAG is
                         not confident.

Refinements (version 2, switchable in config "cascade"):
  - use_rag2:   RAG is run a second time with the disease name the agent expanded
                (e.g. LTBI -> latent tuberculosis) and accepted before the agent's own answer.
  - use_kb_map: an agent (or fallback SC) code that differs from a knowledge-base code only in
                granularity, e.g. 3A00 vs 3A00.0Z, is mapped to the knowledge-base code.

The program prints each input name with its predicted code. It never reads the real codes;
accuracy is computed separately by evaluate.py.

Analysis mode: every step runs on every input, then the cascade picks the final answer.
This costs extra GPU time but lets evaluate.py report each step on its own and re-tune the
thresholds offline. The base-model steps (RAG, agent) run first; the model is then reloaded
and fine-tuned for SC, exactly as Assignment 5 reloads a fresh model before each fine-tuning.

Usage (GPU runtime, e.g. Colab T4):
    python src/icd11_pipeline.py --input data/input_data.csv --config config/pipeline_config.json \
        --data-dir data --out ../artifacts/run_001

Local smoke test without a GPU or any packages (stub models, checks files and plumbing only):
    python src/icd11_pipeline.py --input data/input_data.csv --dry-run --out results/dry_run

WHO ICD-API credentials for step 4 are read from the environment variables
ICD_CLIENT_ID and ICD_CLIENT_SECRET. Without them the agent step is skipped.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade import (code_stem, contains_code, decide, extract_code,  # noqa: E402
                     kb_family_code, kb_name_for_code, parse_kb, sc_vote)

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------------------
# Input / output
# ----------------------------------------------------------------------------------------
def read_input_names(path, limit=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        name_col = "Input_Name" if "Input_Name" in fields else fields[0]
        names = [row[name_col].strip() for row in reader if row.get(name_col, "").strip()]
    return names[:limit] if limit else names


def split_into_chunks(text, chunk_size, chunk_overlap):
    """Same behaviour as LangChain CharacterTextSplitter(separator="\\n") used in Assignment 7."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    chunks, current, length = [], [], 0
    for line in lines:
        extra = len(line) + (1 if current else 0)
        if current and length + extra > chunk_size:
            chunks.append("\n".join(current))
            keep = []
            if chunk_overlap > 0:
                for prev in reversed(current):
                    if sum(len(x) for x in keep) + len(keep) + len(prev) > chunk_overlap:
                        break
                    keep.insert(0, prev)
            current = keep
            length = sum(len(x) for x in current) + max(0, len(current) - 1)
            extra = len(line) + (1 if current else 0)
        current.append(line)
        length += extra
    if current:
        chunks.append("\n".join(current))
    return chunks


# ----------------------------------------------------------------------------------------
# Model helpers (GPU)
# ----------------------------------------------------------------------------------------
class Generator:
    """Thin wrapper around an Unsloth model for chat-style generation."""

    def __init__(self, model, tokenizer, max_ctx):
        self.model, self.tok, self.max_ctx = model, tokenizer, max_ctx

    def _encode(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt").to("cuda")

    def greedy(self, messages, max_new_tokens, stop_strings=None):
        msgs = list(messages)
        while True:   # trim the oldest middle messages if the context would overflow (Assignment 8)
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if len(self.tok(text)["input_ids"]) + max_new_tokens <= self.max_ctx or len(msgs) <= 3:
                break
            del msgs[2]
        inputs = self.tok(text, return_tensors="pt").to("cuda")
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False,
                      pad_token_id=self.tok.eos_token_id)
        if stop_strings:
            kwargs.update(stop_strings=stop_strings, tokenizer=self.tok)
        out = self.model.generate(**inputs, **kwargs)
        reply = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for s in stop_strings or []:
            reply = reply.split(s)[0]
        return reply.strip()

    def sample(self, messages, n, max_new_tokens, temperature, top_p):
        inputs = self._encode(messages)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                  temperature=temperature, top_p=top_p,
                                  num_return_sequences=n, pad_token_id=self.tok.eos_token_id)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.tok.batch_decode(new_tokens, skip_special_tokens=True)


def load_base_model(cfg):
    from unsloth import FastLanguageModel
    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg["model_name"], max_seq_length=cfg["max_seq_length"], load_in_4bit=True)
    return FastLanguageModel, model, tok


def fine_tune(FastLanguageModel, model, tok, ft_cfg, jsonl_path, seed):
    """Assignment 5: LoRA fine-tuning on fine_tuning_data.jsonl (same function as the notebook)."""
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer

    model = FastLanguageModel.get_peft_model(
        model, r=ft_cfg["lora_rank"], random_state=seed,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    dataset = load_dataset("json", data_files=str(jsonl_path), split="train")
    dataset = dataset.map(lambda x: {"text": tok.apply_chat_template(x["messages"], tokenize=False)})

    common = dict(per_device_train_batch_size=ft_cfg["batch_size"], max_steps=ft_cfg["max_steps"],
                  learning_rate=ft_cfg["learning_rate"], logging_steps=10, output_dir="outputs",
                  report_to="none", seed=seed)
    try:   # API used in the Assignment 5 notebook
        trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=dataset,
                             dataset_text_field="text", max_seq_length=ft_cfg["train_max_seq_length"],
                             args=TrainingArguments(**common))
    except TypeError:   # newer TRL versions moved these arguments into SFTConfig
        from trl import SFTConfig
        try:
            sft_args = SFTConfig(dataset_text_field="text", max_length=ft_cfg["train_max_seq_length"], **common)
        except TypeError:
            sft_args = SFTConfig(dataset_text_field="text", max_seq_length=ft_cfg["train_max_seq_length"], **common)
        trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=dataset, args=sft_args)
    trainer.train()
    losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]
    FastLanguageModel.for_inference(model)
    return model, (losses[-1] if losses else None)


# ----------------------------------------------------------------------------------------
# Step 3: RAG (Assignment 7)
# ----------------------------------------------------------------------------------------
RAG_PROMPT = ("Using only the information below, answer the question with the ICD-11 code only. "
              "If the information does not contain the answer, reply: unknown.\n\n"
              "Information:\n{info}\n\nQuestion: What is the ICD11 code of {disease}?")


class Retriever:
    def __init__(self, chunks, model_name, dry_run=False):
        self.chunks, self.dry_run = chunks, dry_run
        if dry_run:
            return
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")
        self.chunk_emb = self.model.encode(chunks, normalize_embeddings=True)

    @staticmethod
    def _tokens(text):
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def search(self, query, k):
        if self.dry_run:   # word overlap instead of embeddings
            q = self._tokens(query)
            scores = [len(q & self._tokens(c)) for c in self.chunks]
        else:
            q = self.model.encode([query], normalize_embeddings=True)[0]
            scores = (self.chunk_emb @ q).tolist()
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i] for i in order]

    def similarity(self, a, b):
        if not a or not b:
            return 0.0
        if self.dry_run:
            ta, tb = self._tokens(a), self._tokens(b)
            return len(ta & tb) / max(1, len(ta | tb))
        ea, eb = self.model.encode([a, b], normalize_embeddings=True)
        return float(ea @ eb)


def run_rag(name, retriever, gen, rag_cfg):
    info = "\n".join(retriever.search(name, rag_cfg["k"]))
    if gen is None:   # dry run: pick the code of the most similar line
        best = max(parse_kb(info), key=lambda e: retriever.similarity(name, e[0]), default=None)
        raw = best[1] if best else "unknown"
    else:
        raw = gen.greedy([{"role": "user", "content": RAG_PROMPT.format(info=info, disease=name)}],
                         max_new_tokens=rag_cfg["max_new_tokens"])
    code = extract_code(raw)
    grounded = bool(code) and contains_code(info, code)
    matched = kb_name_for_code(info, code) if grounded else None
    return {"rag_raw": raw, "rag_retrieved": info, "rag_code": code, "rag_grounded": grounded,
            "rag_matched_name": matched,
            "rag_similarity": round(retriever.similarity(name, matched), 4) if matched else 0.0}


# ----------------------------------------------------------------------------------------
# Step 4: ReAct agent with the WHO ICD-API (Assignment 8)
# ----------------------------------------------------------------------------------------
FORMAT = """Use this format and nothing else:
Thought: what you need to do next
Action: search[query]
(The system then replies with "Tool result: ...". Never write a tool result yourself.)
... repeat Thought and Action if needed ...
Final Answer: <ICD-11 code only>"""

RULES = """Rules:
- Expand abbreviations to the full disease name before searching (IBS -> irritable bowel syndrome).
- Search with disease names only. Never search with a code.
- Search with the full disease name followed by "ICD-11".
- Search at least once before giving a Final Answer.
- If several codes appear, choose the one whose title matches the disease name. Prefer the general category over subtypes (codes ending in Z mean "unspecified").
- Give a Final Answer only with a code that appears in a tool result.
- If no code appears after searching, write: Final Answer: unknown"""

EXAMPLE = """Example (format only; the tool result is illustrative):
Thought: The input is 'appendicitis'. The full name is acute appendicitis.
Action: search[acute appendicitis ICD-11]
Tool result: [ICD-11 MMS] DB10.0 Acute appendicitis
Thought: The tool result gives the code for acute appendicitis.
Final Answer: DB10.0"""

AGENT_PROMPTS = {
    "P0_basic": "You are an ICD-11 coding assistant.\n" + FORMAT,
    "P1_rules": "You are an ICD-11 coding assistant.\n" + FORMAT + "\n\n" + RULES,
    "P2_example": "You are an ICD-11 coding assistant.\n" + FORMAT + "\n\n" + RULES + "\n\n" + EXAMPLE,
}
STOPS = ["Observation:", "Tool result:"]


class ICDSearch:
    """WHO ICD-API search tool: ranks results by title match and adds each hit's parent category."""
    TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"

    def __init__(self, client_id, client_secret, release, max_results, parent_hits):
        import requests
        self.requests, self.session = requests, requests.Session()
        self.client_id, self.client_secret = client_id, client_secret
        self.release, self.max_results, self.parent_hits = release, max_results, parent_hits
        self.search_url = f"https://id.who.int/icd/release/11/{release}/mms/search"
        self.token, self.cache, self.parent_cache = None, {}, {}

    def _token(self, refresh=False):
        if refresh or self.token is None:
            r = self.session.post(self.TOKEN_URL, timeout=30, data={
                "client_id": self.client_id, "client_secret": self.client_secret,
                "scope": "icdapi_access", "grant_type": "client_credentials"})
            r.raise_for_status()
            self.token = r.json()["access_token"]
        return self.token

    def _get(self, url, params=None):
        for attempt in range(4):
            headers = {"Authorization": f"Bearer {self._token(refresh=attempt > 0)}",
                       "Accept": "application/json", "Accept-Language": "en", "API-Version": "v2"}
            r = self.session.get(url.replace("http://", "https://"), headers=headers,
                                 params=params, timeout=30)
            if r.status_code == 401:
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _title(x):
        t = x.get("title") or x.get("Title") or ""
        t = t.get("@value", "") if isinstance(t, dict) else t
        return re.sub(r"<[^>]+>", "", t).strip()

    @staticmethod
    def _norm(s):   # ignore case, hyphens and UK/US spelling
        return re.sub(r"[^a-z]", "", s.lower()).replace("oesophag", "esophag").replace("haem", "hem")

    def _rank(self, title, qn):
        t = self._norm(title)
        return 0 if t == qn else 1 if t.startswith(qn) else 2 if qn in t else 3

    def _flatten(self, entities):
        for e in entities:
            yield e
            yield from self._flatten(e.get("descendants") or e.get("Descendants") or [])

    def _parent(self, uri):
        if uri not in self.parent_cache:
            try:
                parents = self._get(uri).get("parent", [])
                p = self._get(parents[0]) if parents else {}
                self.parent_cache[uri] = (p["code"], self._title(p)) if p.get("code") else None
            except Exception:
                self.parent_cache[uri] = None
        return self.parent_cache[uri]

    def __call__(self, query):
        q = re.sub(r"\bICD[- ]?11\b|\bcodes?\b", " ", query, flags=re.I).strip()
        if q in self.cache:
            return self.cache[q]
        data = self._get(self.search_url, params={"q": q, "flatResults": "false"})
        qn = self._norm(q)
        hits = []
        for e in self._flatten(data.get("destinationEntities", [])):
            code = e.get("theCode") or e.get("TheCode") or ""
            if code:
                hits.append((code, self._title(e), e.get("id")))
        hits.sort(key=lambda h: self._rank(h[1], qn))          # best title match first
        items = []
        for code, title, uri in hits[:self.parent_hits]:
            items.append((code, title))
            parent = self._parent(uri) if uri else None
            if parent:
                items.append(parent)                           # general category of each hit
        items.sort(key=lambda it: self._rank(it[1], qn))
        seen, lines = set(), []
        for code, title in items:
            if code not in seen:
                seen.add(code)
                lines.append(f"[ICD-11 MMS {self.release}] {code} {title}")
            if len(lines) >= self.max_results:
                break
        self.cache[q] = "\n".join(lines) or "No results."
        return self.cache[q]


def clean_query(query):
    """Disease name from an agent search query, without 'ICD-11' or 'code'."""
    q = re.sub(r"\bICD[- ]?11\b|\bcodes?\b", " ", query, flags=re.I)
    return re.sub(r"\s+", " ", q).strip(" .,:;")


def run_agent(name, gen, search, agent_cfg):
    """Assignment 8 ReAct loop with grounding check and optional refinement rounds."""
    messages = [{"role": "system", "content": AGENT_PROMPTS[agent_cfg["prompt"]]},
                {"role": "user", "content": f"Disease: {name}"}]
    observations, queries, steps, code = [], [], 0, None
    for attempt in range(agent_cfg["refine_rounds"] + 1):
        answer = None
        for _ in range(agent_cfg["max_steps"]):
            steps += 1
            reply = gen.greedy(messages, max_new_tokens=agent_cfg["max_new_tokens"], stop_strings=STOPS)
            messages.append({"role": "assistant", "content": reply})
            if not reply:
                messages.append({"role": "user", "content": "Your reply was empty. Write a Thought, then an Action or a Final Answer."})
                continue
            fa = re.search(r"Final Answer:\s*(.+)", reply)
            if fa:
                answer = fa.group(1).strip()
                break
            act = re.search(r"Action:\s*search\[(.+?)\]", reply)
            if act:
                queries.append(clean_query(act.group(1)))
                obs = search(act.group(1))
                observations.append(obs)
                messages.append({"role": "user", "content": f"Tool result:\n{obs}\nContinue with Thought, then Action or Final Answer."})
            else:
                messages.append({"role": "user", "content": "Follow the format: give an Action or a Final Answer."})
        code = extract_code(answer) if answer else None
        if code and any(contains_code(o, code) for o in observations):
            return {"agent_code": code, "agent_grounded": True, "agent_steps": steps,
                    "agent_searches": len(observations), "agent_queries": queries,
                    "agent_trace": _short_trace(messages)}
        feedback = ("You ran out of steps. Search again with '<full disease name> ICD-11', then give the Final Answer."
                    if answer is None else
                    f"The code {code} does not appear in any tool result. Use only codes from tool results and search again."
                    if code else
                    "No code found yet. Search again with the full disease name followed by 'ICD-11'.")
        messages.append({"role": "user", "content": "Feedback: " + feedback})
    return {"agent_code": code, "agent_grounded": False, "agent_steps": steps,
            "agent_searches": len(observations), "agent_queries": queries,
            "agent_trace": _short_trace(messages)}


def _short_trace(messages, limit=400):
    return [f"{m['role']}: {m['content'][:limit]}" for m in messages[1:]][-12:]


# ----------------------------------------------------------------------------------------
# Steps 1 + 2: fine-tuned model with self-consistency (Assignments 5 and 6)
# ----------------------------------------------------------------------------------------
def run_sc(name, gen, sc_cfg, kb_by_name=None):
    query = [{"role": "user", "content": f"What is the ICD11 code of {name}?"}]
    if gen is None:   # dry run: exact knowledge-base names are answered, others are noisy
        exact = (kb_by_name or {}).get(name.lower())
        replies = [f"ICD11:{exact}"] * sc_cfg["n_samples"] if exact else \
                  [random.choice(["ICD11:1A00", "ICD11:XX", "ICD11:CA40"]) for _ in range(sc_cfg["n_samples"])]
    else:
        replies = gen.sample(query, n=sc_cfg["n_samples"], max_new_tokens=sc_cfg["max_new_tokens"],
                             temperature=sc_cfg["temperature"], top_p=sc_cfg["top_p"])
    codes = [extract_code(r) for r in replies]
    majority, count = sc_vote(codes)
    return {"sc_answers": codes, "sc_majority": majority, "sc_count": count}


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", required=True, help="CSV with an Input_Name column")
    p.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "config" / "pipeline_config.json"))
    p.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    p.add_argument("--out", required=True, help="output folder for predictions and details")
    p.add_argument("--limit", type=int, default=None, help="only the first N inputs (smoke test)")
    p.add_argument("--skip-agent", action="store_true", help="do not run step 4")
    p.add_argument("--dry-run", action="store_true", help="stub models; no GPU or packages needed")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    seed = cfg.get("seed", 3407)
    random.seed(seed)
    timings = {}

    names = read_input_names(args.input, args.limit)
    kb_text = (data_dir / "diseases.txt").read_text(encoding="utf-8-sig")
    kb = parse_kb(kb_text)
    kb_codes = {code for _, code in kb}
    kb_by_name = {n.lower(): c for n, c in kb}
    kb_name_by_code = {c: n for n, c in kb}
    kb_codes_by_stem = {}
    for code in kb_codes:
        kb_codes_by_stem.setdefault(code_stem(code), []).append(code)
    chunks = split_into_chunks(kb_text, cfg["rag"]["chunk_size"], cfg["rag"]["chunk_overlap"])
    log(f"inputs: {len(names)} | knowledge base: {len(kb)} entries in {len(chunks)} chunks "
        f"(chunk_size={cfg['rag']['chunk_size']}, overlap={cfg['rag']['chunk_overlap']}, k={cfg['rag']['k']})")

    client_id, client_secret = os.environ.get("ICD_CLIENT_ID"), os.environ.get("ICD_CLIENT_SECRET")
    agent_enabled = cfg["agent"]["enabled"] and not args.skip_agent and not args.dry_run \
        and bool(client_id and client_secret)
    if cfg["agent"]["enabled"] and not agent_enabled and not args.dry_run and not args.skip_agent:
        log("WARNING: ICD_CLIENT_ID / ICD_CLIENT_SECRET not set, step 4 (agent) is skipped")

    records = [{"input_name": n} for n in names]

    # ---------------- Base model: steps 3 and 4 ----------------
    if args.dry_run:
        FastLanguageModel = model = tok = None
        base_gen = None
    else:
        from unsloth import FastLanguageModel  # noqa: F401  (import before transformers)
        import torch
        torch.manual_seed(seed)
        t = time.time()
        FastLanguageModel, model, tok = load_base_model(cfg)
        FastLanguageModel.for_inference(model)
        base_gen = Generator(model, tok, cfg["max_seq_length"])
        timings["load_base_model_s"] = round(time.time() - t)
        log(f"base model loaded: {cfg['model_name']}")

    t = time.time()
    retriever = Retriever(chunks, cfg["rag"]["embedding_model"], dry_run=args.dry_run)
    for i, rec in enumerate(records, 1):
        rec.update(run_rag(rec["input_name"], retriever, base_gen, cfg["rag"]))
        if i % 10 == 0 or i == len(records):
            grounded = sum(1 for r in records[:i] if r.get("rag_grounded"))
            log(f"step 3 RAG: {i}/{len(records)} (grounded answers so far: {grounded})")
    timings["rag_s"] = round(time.time() - t)

    if agent_enabled:
        a = cfg["agent"]
        search = ICDSearch(client_id, client_secret, a["icd_release"], a["max_results"], a["parent_lookup_hits"])
        try:
            search._token()   # fail fast on wrong credentials instead of failing on every input
        except Exception as exc:
            log(f"WARNING: WHO ICD-API sign-in failed ({type(exc).__name__}), step 4 (agent) is skipped")
            agent_enabled = False
    if agent_enabled:
        t = time.time()
        for i, rec in enumerate(records, 1):
            try:
                rec.update(run_agent(rec["input_name"], base_gen, search, a))
            except Exception as exc:   # one failing lookup must not stop the run
                rec.update({"agent_code": None, "agent_grounded": False, "agent_error": repr(exc)[:300]})
            if i % 10 == 0 or i == len(records):
                grounded = sum(1 for r in records[:i] if r.get("agent_grounded"))
                log(f"step 4 agent: {i}/{len(records)} (grounded answers so far: {grounded})")
        timings["agent_s"] = round(time.time() - t)

        # Refinement: map agent codes to the knowledge-base code of the same family
        for rec in records:
            name = rec["input_name"]
            rec["agent_code_kb"] = kb_family_code(
                rec.get("agent_code"), kb_codes_by_stem, kb_codes,
                tie_break=lambda fam, n=name: max(fam, key=lambda c: retriever.similarity(n, kb_name_by_code[c])))

        # Refinement: RAG again with the disease name the agent expanded
        if cfg["cascade"].get("use_rag2", True):
            t = time.time()
            for i, rec in enumerate(records, 1):
                expanded = next((q for q in rec.get("agent_queries") or [] if q), None)
                if expanded and expanded.lower() != rec["input_name"].lower():
                    r2 = run_rag(expanded, retriever, base_gen, cfg["rag"])
                    rec.update({"rag2_" + k[len("rag_"):]: v for k, v in r2.items()})
                    rec["rag2_query"] = expanded
                if i % 10 == 0 or i == len(records):
                    log(f"step 3b RAG with expanded names: {i}/{len(records)}")
            timings["rag2_s"] = round(time.time() - t)

    # ---------------- Fine-tuned model: steps 1 and 2 ----------------
    final_loss = None
    if args.dry_run:
        sc_gen = None
    else:
        import gc
        import torch
        del base_gen, model
        gc.collect()
        torch.cuda.empty_cache()
        t = time.time()
        FastLanguageModel, model, tok = load_base_model(cfg)   # fresh model, as in Assignment 5
        model, final_loss = fine_tune(FastLanguageModel, model, tok, cfg["fine_tuning"],
                                      data_dir / "fine_tuning_data.jsonl", seed)
        sc_gen = Generator(model, tok, cfg["max_seq_length"])
        timings["fine_tuning_s"] = round(time.time() - t)
        log(f"fine-tuning done, final training loss = {final_loss}")

    t = time.time()
    for i, rec in enumerate(records, 1):
        rec.update(run_sc(rec["input_name"], sc_gen, cfg["self_consistency"], kb_by_name))
        if i % 10 == 0 or i == len(records):
            n_conf = sum(1 for r in records[:i] if r.get("sc_count", 0) >= cfg["self_consistency"]["min_agreement"])
            log(f"steps 1+2 fine-tuned model + SC: {i}/{len(records)} (>= N agreeing so far: {n_conf})")
    timings["sc_s"] = round(time.time() - t)
    for rec in records:
        name = rec["input_name"]
        rec["sc_majority_kb"] = kb_family_code(
            rec.get("sc_majority"), kb_codes_by_stem, kb_codes,
            tie_break=lambda fam, n=name: max(fam, key=lambda c: retriever.similarity(n, kb_name_by_code[c])))

    # ---------------- Cascade ----------------
    c, s = cfg["cascade"], cfg["self_consistency"]
    for rec in records:
        rec["final_code"], rec["final_step"] = decide(
            rec, kb_codes, min_agreement=s["min_agreement"], require_kb_code=s["require_kb_code"],
            rag_min_similarity=cfg["rag"]["min_similarity"], fallback=c["fallback"], use_agent=agent_enabled,
            use_rag2=c.get("use_rag2", True), use_kb_map=c.get("use_kb_map", True))

    with open(out / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Input_Name", "Predicted_ICD11", "Step"])
        for rec in records:
            w.writerow([rec["input_name"], rec["final_code"], rec["final_step"]])
    with open(out / "details.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    steps = {}
    for rec in records:
        steps[rec["final_step"]] = steps.get(rec["final_step"], 0) + 1
    timings["total_s"] = round(time.time() - T0)
    run_info = {"config": cfg, "analysis_mode": True, "dry_run": args.dry_run,
                "agent_enabled": agent_enabled, "inputs": len(records), "kb_entries": len(kb),
                "kb_chunks": len(chunks), "final_training_loss": final_loss,
                "final_step_counts": steps, "timings": timings,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not args.dry_run:
        import torch
        run_info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    json.dump(run_info, open(out / "run_info.json", "w", encoding="utf-8"), indent=2)

    print("\nInput_Name -> Predicted_ICD11 (step)")
    for rec in records:
        print(f"{rec['input_name']} -> {rec['final_code']} ({rec['final_step']})")
    log(f"done: {len(records)} inputs, final steps {steps}, outputs in {out}")


if __name__ == "__main__":
    main()
