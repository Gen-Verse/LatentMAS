"""Information-asymmetric KV-relay probe (observational, tiny n -- not a statistical study).

Settings (see KV_RELAY_PLAN_VI.md, section 2.2):
  A    Agent 2 sees Question + Database (text)                      -> oracle / upper bound
  C    Agent 2 sees Question only                                    -> lower bound
  D    Agent 1 reads Question+Database and writes TEXT notes; Agent 2 sees Question + notes (text relay)
  B<m> Agent 1 reads Question+Database and runs m latent steps; Agent 2 sees Question + the KV cache (B0: m=0)
  E<m> like B<m> but the KV comes from ANOTHER item (Question', Database'): negative control
  X<m> like B<m> but Agent 1 reads the RIGHT question with ANOTHER item's database: isolates the content of the database
  L<m>  latent-ONLY relay (repo's --latent_only semantics): Agent 1 runs m latent steps, then the prompt entries are masked out of the cache and only the
        m latent entries stay visible; Agent 2's text positions restart at m.  Lp<m>: same but Agent 2's positions continue after the original prompt (RoPE-consistent).
  LE<m>/LpE<m>  latent-only from ANOTHER item (negative control: is any gain item-specific?)
  T0   NO KV: the exact token sequence that B0 stores in the cache (Agent-1 turn + Agent-2 turn) is re-fed as text.
       B0 must equal T0 (prefix-caching identity, paper Thm 3.3); A differs from both only by prompt layout.
Uses the PATCHED LatentMAS ModelWrapper (left padding, mask-aware cache). Always batch size 1.
"""
import argparse, json, os, re, string, sys, time, collections, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE) if os.path.exists(os.path.join(os.path.dirname(HERE), "models.py")) else os.path.join(os.path.dirname(HERE), "LatentMAS")   # this folder lives inside the LatentMAS repo
sys.path.insert(0, REPO)
if os.path.isdir("D:/Projects/a2i2/.latentmas_test/hf"):
    os.environ.setdefault("HF_HOME", "D:/Projects/a2i2/.latentmas_test/hf")   # author's local cache; elsewhere set HF_HOME yourself
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import torch
from models import ModelWrapper, _past_length, set_relay_mask
from utils import _last_boxed_content

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
BOX_UNKNOWN = "Give only the final answer, inside \\boxed{}. If the information you need is not available to you, answer \\boxed{unknown}."
BOX_PLAIN = "Give only the final answer, inside \\boxed{}. Always give your best answer."
BOX_TERSE = "Reply with ONLY the final answer inside \\boxed{}: no explanation, no working. Always give your best answer."
BOX = BOX_UNKNOWN


# ---------------------------------------------------------------- prompts
def p_agent1_read(q, db):
    return (f"You are the Reader agent. Another agent will answer the question below, but it will NOT see the database. "
            f"Read the database carefully and keep all facts relevant to the question in your working memory.\n\n"
            f"Database:\n{db}\n\nQuestion: {q}")


def p_agent1_text(q, db):
    return (f"You are the Reader agent. Another agent will answer the question below, but it will NOT see the database. "
            f"Write short notes containing every fact from the database that is needed to answer the question. "
            f"Do not answer the question yourself.\n\nDatabase:\n{db}\n\nQuestion: {q}")


def p_answer(q, db=None, notes=None):
    s = ""
    if db is not None:
        s += f"Database:\n{db}\n\n"
    if notes is not None:
        s += f"Notes from the Reader agent:\n{notes}\n\n"
    return s + f"Question: {q}\n\n{BOX}"


# ---------------------------------------------------------------- scoring
def _norm(s):
    s = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", s)   # \text{Metallurgy} -> Metallurgy (was scored as a miss)
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(pred, gold):
    p, g = _norm(pred).split(), _norm(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def extract(text):
    b = _last_boxed_content(text)
    return (b if b is not None else text).strip()


def score(text, golds):
    pred = extract(text)
    em = float(any(_norm(pred) == _norm(g) for g in golds))
    f1 = max(_f1(pred, g) for g in golds)
    inc = float(any(_norm(g) and _norm(g) in _norm(text) for g in golds))   # gold appears anywhere in the output
    return pred, em, f1, inc


# ---------------------------------------------------------------- model helpers
def _install_quant_loader():
    """4 GB GPU: load Qwen3-4B as NF4 (bf16 compute) and build the realignment matrix on the CPU (fp32 copies of a 150k x 2560 table = 3 GB on the GPU).
    Done by patching the names the repo's ModelWrapper uses, so the repo itself stays untouched."""
    import models as _m
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    class _Shim:
        @staticmethod
        def from_pretrained(name, **kw):
            kw.pop("torch_dtype", None)
            model = AutoModelForCausalLM.from_pretrained(
                name, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
            model.to = lambda *a, **k: model          # already on the GPU; .to() is refused for bnb models
            return model

    _m.AutoModelForCausalLM = _Shim
    orig = _m.ModelWrapper._build_latent_realign_matrix

    def cpu_build(self, model, device, args):
        mat, tgt = orig(self, model, torch.device("cpu"), args)
        return mat.to(device), tgt.to(device)

    _m.ModelWrapper._build_latent_realign_matrix = cpu_build


class Runner:
    def __init__(self, model_name, thinking, temperature, max_new, device, quant="none"):
        if quant == "4bit":
            _install_quant_loader()
        ns = argparse.Namespace(latent_space_realign=True, use_vllm=False, args=None)
        self.mw = ModelWrapper(model_name, torch.device(device), use_vllm=False, args=ns)
        self.tok, self.model = self.mw.tokenizer, self.mw.model
        cfg = self.model.config
        self.kv_bytes_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads) * 2
        self.thinking, self.temperature, self.max_new, self.device = thinking, temperature, max_new, device

    def encode(self, user):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
        return text, enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    def sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    def latent(self, user, m, past=None):
        _, ids, mask = self.encode(user)
        t = time.time()
        past = self.mw.generate_latent_batch(ids, attention_mask=mask, latent_steps=m, past_key_values=past)
        self.sync()
        return past, ids.shape[1], time.time() - t

    def answer(self, user, past=None, ids_mask=None):
        _, ids, mask = self.encode(user) if ids_mask is None else (None,) + tuple(ids_mask)
        t = time.time()
        out, _ = self.mw.generate_text_batch(ids, mask, max_new_tokens=self.max_new, temperature=self.temperature,
                                             top_p=0.95, past_key_values=past)
        self.sync()
        n_out = len(self.tok(out[0], add_special_tokens=False)["input_ids"])
        return out[0], ids.shape[1], n_out, time.time() - t


@torch.no_grad()
def answer_pos(R, user, past, pos_offset):
    """greedy decode with EXPLICIT position ids (Agent-2 tokens get positions pos_offset, pos_offset+1, ...); respects the cache's relay mask."""
    _, ids, mask = R.encode(user)
    full = torch.cat([R.mw._past_attention_mask(past, mask), mask], dim=-1)
    pos = pos_offset + torch.arange(ids.shape[1], device=ids.device)[None]
    eos = {R.tok.eos_token_id}
    ge = getattr(R.model.generation_config, "eos_token_id", None)
    eos |= set(ge if isinstance(ge, (list, tuple)) else [ge]) if ge is not None else set()
    out, x, t = [], ids, time.time()
    for _ in range(R.max_new):
        o = R.model(input_ids=x, attention_mask=full, position_ids=pos, past_key_values=past, use_cache=True, return_dict=True, logits_to_keep=1)
        nxt = int(o.logits[0, -1].argmax())
        past = o.past_key_values
        if nxt in eos:
            break
        out.append(nxt)
        x = torch.tensor([[nxt]], device=ids.device)
        full = torch.cat([full, torch.ones((1, 1), dtype=full.dtype, device=full.device)], dim=-1)
        pos = pos[:, -1:] + 1
    R.sync()
    text = R.tok.decode(out, skip_special_tokens=True).strip()
    return text, ids.shape[1], len(out), time.time() - t


def run_item(R, item, other, settings, latent_ms):
    q, db, golds = item["question"], item["database"], item["gold"]
    recs = {}
    # (db is also used by the K* settings below)
    for st in settings:
        rec = dict(setting=st, a1_prefill=0, a1_latent=0, a1_gen=0, a2_prefill=0, a2_gen=0, kv_tokens=0, t1=0.0, t2=0.0, error=None)
        try:
            torch.cuda.reset_peak_memory_stats() if R.device.startswith("cuda") else None
            past = None
            if st == "A":
                text, n_in, n_out, t2 = R.answer(p_answer(q, db=db))
                rec.update(a2_prefill=n_in, a2_gen=n_out, t2=t2)
            elif st == "C":
                text, n_in, n_out, t2 = R.answer(p_answer(q))
                rec.update(a2_prefill=n_in, a2_gen=n_out, t2=t2)
            elif st == "T0":
                _, i1, _ = R.encode(p_agent1_read(q, db))
                _, i2, _ = R.encode(p_answer(q))
                ids = torch.cat([i1, i2], dim=1)
                text, n_in, n_out, t2 = R.answer(None, ids_mask=(ids, torch.ones_like(ids)))
                rec.update(a2_prefill=n_in, a2_gen=n_out, t2=t2)
            elif st == "D":
                notes, n1, g1, t1 = R.answer(p_agent1_text(q, db))
                text, n_in, n_out, t2 = R.answer(p_answer(q, notes=notes))
                rec.update(a1_prefill=n1, a1_gen=g1, t1=t1, a2_prefill=n_in, a2_gen=n_out, t2=t2, notes=notes)
            elif st[0] in "BEX" and st[1:].isdigit():
                m = int(st[1:])
                src_q = other["question"] if st[0] == "E" else item["question"]
                src_db = item["database"] if st[0] == "B" else other["database"]
                past, n1, t1 = R.latent(p_agent1_read(src_q, src_db), m)
                rec.update(a1_prefill=n1, a1_latent=m, t1=t1, kv_tokens=_past_length(past))
                text, n_in, n_out, t2 = R.answer(p_answer(q), past=past)
                rec.update(a2_prefill=n_in, a2_gen=n_out, t2=t2)
            elif re.fullmatch(r"K(db|qi)\d+", st):
                # Kdb<m>: the relayed KV keeps ONLY the database content tokens (+ the chat-template prefix as attention sink, + the m latents).
                # Kqi<m>: complement/control: keeps everything EXCEPT the database content tokens (instructions, question, template suffix).
                # Agent 2 gets explicit positions n1+m, i.e. exactly the positions it has in B<m>, so only the mask differs from B<m>.
                mm = re.fullmatch(r"K(db|qi)(\d+)", st)
                which, m = mm.group(1), int(mm.group(2))
                user = p_agent1_read(item["question"], db)
                past, n1, t1 = R.latent(user, m)
                txt, ids1, _ = R.encode(user)
                enc = R.tok(txt, add_special_tokens=False, return_offsets_mapping=True)
                assert len(enc["input_ids"]) == n1, "tokenisation mismatch"
                d0 = txt.index("Database:\n" + db) + len("Database:\n")
                d1 = d0 + len(db)
                p1 = txt.index("You are the Reader")
                keep = []
                for tid, (s0, e0) in zip(enc["input_ids"], enc["offset_mapping"]):
                    is_db = s0 < d1 and e0 > d0
                    is_prefix = e0 <= p1
                    keep.append(1 if is_prefix or (is_db if which == "db" else not is_db) else 0)
                full = torch.cat([torch.tensor([keep], dtype=torch.long, device=R.device), torch.ones((1, m), dtype=torch.long, device=R.device)], dim=-1)
                set_relay_mask(past, full)
                rec.update(a1_prefill=n1, a1_latent=m, t1=t1, kv_tokens=int(full.sum()), prefix_tokens=sum(1 for _, (s0, e0) in zip(enc["input_ids"], enc["offset_mapping"]) if e0 <= p1))
                text, n_in, n_out, t2 = answer_pos(R, p_answer(q), past, n1 + m)
                rec.update(a2_prefill=n_in, a2_gen=n_out, t2=t2)
            elif re.fullmatch(r"Lp?s?E?\d+", st):
                mm = re.fullmatch(r"(Lp?s?)(E?)(\d+)", st)
                keep_pos, keep_prefix, ctrl, m = mm.group(1) in ("Lp", "Lps"), mm.group(1) == "Lps", mm.group(2) == "E", int(mm.group(3))
                src_q, src_db = (other["question"], other["database"]) if ctrl else (item["question"], item["database"])
                past, n1, t1 = R.latent(p_agent1_read(src_q, src_db), m)
                full = torch.cat([torch.zeros((1, n1), dtype=torch.long, device=R.device), torch.ones((1, m), dtype=torch.long, device=R.device)], dim=-1)
                if keep_prefix:     # Lps: keep Agent 1's chat-template prefix (system prompt + first tokens = attention sink); hide only the content tokens
                    txt, ids1, _ = R.encode(p_agent1_read(src_q, src_db))
                    pre = R.tok(txt[: txt.index("You are the Reader")], add_special_tokens=False)["input_ids"]
                    assert ids1[0, : len(pre)].tolist() == pre, "prefix tokenisation mismatch"
                    full[:, : len(pre)] = 1
                    rec["prefix_tokens"] = len(pre)
                set_relay_mask(past, full)                       # prompt entries invisible; only the m latent entries are attended to
                rec.update(a1_prefill=n1, a1_latent=m, t1=t1, kv_tokens=m + rec.get("prefix_tokens", 0))
                if keep_pos:
                    text, n_in, n_out, t2 = answer_pos(R, p_answer(q), past, n1 + m)
                else:
                    text, n_in, n_out, t2 = R.answer(p_answer(q), past=past)
                rec.update(a2_prefill=n_in, a2_gen=n_out, t2=t2)
            else:
                raise ValueError(f"unknown setting {st}")
            pred, em, f1, inc = score(text, golds)
            rec.update(output=text, pred=pred, em=em, f1=f1, inc=inc)
            if R.device.startswith("cuda"):
                rec["peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
            del past
        except torch.cuda.OutOfMemoryError:
            rec.update(error="CUDA OOM", output="", pred="", em=0.0, f1=0.0, inc=0.0)
            torch.cuda.empty_cache()
        except Exception:
            rec.update(error=traceback.format_exc(limit=3), output="", pred="", em=0.0, f1=0.0, inc=0.0)
        if R.device.startswith("cuda"):
            torch.cuda.empty_cache()
        recs[st] = rec
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--datasets", default="reg_lookup,reg_2hop,squad,hotpot")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--offset", type=int, default=0, help="Start at this sample index, then process n samples")
    ap.add_argument("--settings", default="A,C,D,B0,B10,B40,E10,X10")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1e-3, help="1e-3 ~ greedy, so that settings are comparable")
    ap.add_argument("--thinking", type=int, default=0, help="1 = Qwen3 thinking mode (as in the LatentMAS repo defaults); 0 = non-thinking")
    ap.add_argument("--allow_unknown", type=int, default=1, help="1 = prompt allows \\boxed{unknown}; 0 = always guess")
    ap.add_argument("--terse", type=int, default=0, help="1 = ask Agent 2 for the boxed answer only (needed for the chatty 4B)")
    ap.add_argument("--quant", default="none", choices=["none", "4bit"], help="4bit = NF4 weights (needed for >=4B on a 4 GB GPU)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.offset < 0 or a.n < 1:
        ap.error("--offset must be nonnegative and --n must be positive")
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    settings = a.settings.split(",")
    global BOX
    BOX = BOX_TERSE if a.terse else (BOX_UNKNOWN if a.allow_unknown else BOX_PLAIN)
    torch.manual_seed(0)
    R = Runner(a.model, bool(a.thinking), a.temperature, a.max_new_tokens, a.device, a.quant)
    print(f"model={a.model} quant={a.quant} device={a.device} dtype={R.model.dtype} KV={R.kv_bytes_per_token/1024:.0f} KiB/token thinking={a.thinking} T={a.temperature}", flush=True)
    jl = open(os.path.join(a.out, "records.jsonl"), "w", encoding="utf-8")
    all_recs = []
    for ds in a.datasets.split(","):
        items = [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")][a.offset:a.offset + a.n]
        for local_index, item in enumerate(items):
            i = a.offset + local_index
            other = items[(local_index + 1) % len(items)]       # derangement partner for the mismatched-KV control
            t0 = time.time()
            recs = run_item(R, item, other, settings, None)
            db_tok = len(R.tok(item["database"], add_special_tokens=False)["input_ids"])
            print(f"\n=== {ds} #{i}  (database {db_tok} tokens)  [{time.time()-t0:.0f}s]\nQ   : {item['question']}\nGOLD: {item['gold']}", flush=True)
            for st in settings:
                r = recs[st]
                cost = (f"a1[prefill={r['a1_prefill']} latent={r['a1_latent']} gen={r['a1_gen']}] "
                        f"a2[prefill={r['a2_prefill']} gen={r['a2_gen']}] kv_tokens={r['kv_tokens']} "
                        f"({r['kv_tokens']*R.kv_bytes_per_token/2**20:.1f} MiB) t={r['t1']:.1f}+{r['t2']:.1f}s")
                print(f"  [{st:<3}] EM={int(r['em'])} F1={r['f1']:.2f} inc={int(r['inc'])} pred={r['pred'][:70]!r}\n        {cost}"
                      + (f"\n        ERROR {r['error']}" if r["error"] else "")
                      + f"\n        out: {' '.join(r['output'].split())[:230]!r}", flush=True)
                row = dict(dataset=ds, idx=i, id=item["id"], question=item["question"], gold=item["gold"], db_tokens=db_tok, **r)
                jl.write(json.dumps(row, ensure_ascii=False) + "\n"); jl.flush()
                all_recs.append(row)
    # summary table
    print("\n\n################ SUMMARY (n per cell is tiny: observation only, no statistics) ################")
    print(f"{'dataset':11} {'set':4} {'n':>2} {'EM':>5} {'F1':>5} {'inc':>5} | {'a2_prefill':>10} {'kv_tok':>7} {'kv_MiB':>7} {'a2_gen':>6} {'t1+t2 s':>8}")
    for ds in a.datasets.split(","):
        for st in settings:
            rs = [r for r in all_recs if r["dataset"] == ds and r["setting"] == st]
            if not rs:
                continue
            m = lambda k: sum(r[k] for r in rs) / len(rs)
            print(f"{ds:11} {st:4} {len(rs):2d} {m('em'):5.2f} {m('f1'):5.2f} {m('inc'):5.2f} | {m('a2_prefill'):10.0f} {m('kv_tokens'):7.0f} "
                  f"{m('kv_tokens')*R.kv_bytes_per_token/2**20:7.1f} {m('a2_gen'):6.1f} {m('t1')+m('t2'):8.1f}")
    if "B0" in settings and "T0" in settings:
        for ds in a.datasets.split(","):
            b = {r["idx"]: r["output"] for r in all_recs if r["dataset"] == ds and r["setting"] == "B0"}
            t = {r["idx"]: r["output"] for r in all_recs if r["dataset"] == ds and r["setting"] == "T0"}
            same = sum(b[i].strip() == t[i].strip() for i in b if i in t)
            print(f"identity check {ds}: B0 output == T0 output for {same}/{len(b)} items")
    json.dump(dict(args=vars(a), n=len(all_recs)), open(os.path.join(a.out, "meta.json"), "w"))


if __name__ == "__main__":
    main()
