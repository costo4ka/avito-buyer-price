"""Causal LLM + LoRA, the answer is a price string of the dialogue or NONE.

in:  data/{train,val,test,folds}.csv
out: preds/<name>/<protocol>_fold<k>.pkl.gz, log P(answer | prompt) of every candidate (llm_features.pack_predictions)
protocols: trainonly, trainval, full, see train_span_model.py
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates import gen_candidates  # noqa: E402
from common import NONE, PREDS, load, load_folds, macro_f1, write_preds  # noqa: E402
from llm_features import pack_predictions  # noqa: E402
from prep import VERT_RU, norm_message  # noqa: E402

SYSTEM = (
    "Найди в переписке на Авито максимальную цену, которую покупатель сам предложил или назвал для себя приемлемой. "
    "Ответь ровно тем фрагментом сообщения покупателя, которым она записана, или NONE, если такой цены нет."
)


def get_cache(out):
    c = getattr(out, "cache", None)
    return c if c is not None else getattr(out, "past_key_values", None)


def render_dialog(msgs, vertical: str, max_chars: int) -> str:
    lines = []
    for m in msgs:
        t = norm_message(m["text"])[0]
        t = " ".join(t.split("\n")).replace("\r", " ").strip()
        lines.append(("Продавец: " if m["side"] else "Покупатель: ") + t)
    total = sum(len(x) + 1 for x in lines)
    if total > max_chars:
        head, tail = [], []
        hb, tb = max_chars * 0.5, max_chars * 0.5
        i, j = 0, len(lines) - 1
        while i <= j:
            if hb >= len(lines[i]) + 1:
                head.append(lines[i])
                hb -= len(lines[i]) + 1
                i += 1
            else:
                break
        while j >= i:
            if tb >= len(lines[j]) + 1:
                tail.append(lines[j])
                tb -= len(lines[j]) + 1
                j -= 1
            else:
                break
        if i <= j:
            rest = int(hb + tb)
            if rest > 200 and i == j:
                x = lines[i]
                head.append(x[: rest // 2] + " <...> " + x[-rest // 2:])
            else:
                head.append("<... пропущено ...>")
        lines = head + tail[::-1]
    return f"Категория: {VERT_RU.get(vertical, vertical)}\n\n" + "\n".join(lines)


def build_prompt_ids(tok, msgs, vertical, max_chars):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": render_dialog(msgs, vertical, max_chars)}]
    try:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def answer_ids(tok, text: str, eos_id: int):
    return tok(text, add_special_tokens=False)["input_ids"] + [eos_id]


def cand_texts(msgs, limit: int = 20) -> list[str]:
    seen, out = set(), []
    pri = {"max": 0, "max_dot": 1, "prefix": 2, "suffix": 3}
    allc = []
    for i, m in enumerate(msgs):
        if not m["side"]:
            allc += gen_candidates(m["text"], i)
    for c in sorted(allc, key=lambda c: (pri[c.variant], c.mi, c.s)):
        t = c.text
        if t and t not in seen and t != NONE:
            seen.add(t)
            out.append(t)
        if len(out) >= limit:
            break
    return out


def make_batches(lens, token_budget, max_bs, shuffle, rng):
    order = sorted(range(len(lens)), key=lambda i: lens[i])
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = lens[i]
        if cur and (max(cur_max, L) * (len(cur) + 1) > token_budget or len(cur) >= max_bs):
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    kw = dict(dtype=torch.bfloat16)
    if args.quant == 4:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = {"": 0}
    elif args.quant == -1:
        kw["device_map"] = {"": 0}  # pre-quantized repo
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, **kw)
    if args.quant == 0:
        model = model.to("cuda")
    return tok, model


@torch.no_grad()
def infer(model, tok, prompts, cand_lists, eos_id, pad_id, token_budget, max_new=16):
    """Returns per prompt ({text: log P} with NONE and the greedy answer, greedy text, greedy log P)."""
    res = [None] * len(prompts)
    dev = next(model.parameters()).device
    lens = [len(p) for p in prompts]
    weight = [lens[i] * (len(cand_lists[i]) + 2) for i in range(len(prompts))]
    order = sorted(range(len(prompts)), key=lambda i: lens[i])
    batches, cur, cur_w, cur_max = [], [], 0, 0
    for i in order:
        if cur and (cur_w + weight[i] > token_budget * 2.5 or max(cur_max, lens[i]) * (len(cur) + 1) > token_budget or len(cur) >= 48):
            batches.append(cur)
            cur, cur_w, cur_max = [], 0, 0
        cur.append(i)
        cur_w += weight[i]
        cur_max = max(cur_max, lens[i])
    if cur:
        batches.append(cur)
    def run_batch(b, split):
        B = len(b)
        L = max(lens[i] for i in b)
        ids = torch.full((B, L), pad_id, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.long)
        for j, i in enumerate(b):
            ids[j, L - lens[i]:] = torch.tensor(prompts[i])
            att[j, L - lens[i]:] = 1
        ids, att = ids.to(dev), att.to(dev)
        if split and B == 1 and L >= 64:
            # prompt in two halves through the KV cache
            h = L // 2
            o1 = model(input_ids=ids[:, :h], attention_mask=att[:, :h], use_cache=True, logits_to_keep=1)
            past = get_cache(o1)
            del o1
            out = model(input_ids=ids[:, h:], attention_mask=att, cache=past, use_cache=True, logits_to_keep=1)
        else:
            out = model(input_ids=ids, attention_mask=att, use_cache=True, logits_to_keep=1)
        past = get_cache(out)
        lp0 = torch.log_softmax(out.logits[:, -1].float(), dim=-1)
        # greedy decoding
        seqs = [[] for _ in range(B)]
        glp = torch.zeros(B, device=ids.device)
        alive = torch.ones(B, dtype=torch.bool, device=ids.device)
        lp = lp0
        att_g = att
        n_app = 0
        for step in range(max_new):
            nxt = lp.argmax(-1)
            glp += torch.where(alive, lp.gather(1, nxt[:, None]).squeeze(1), torch.zeros_like(glp))
            nl = nxt.tolist()
            al = alive.tolist()
            for j in range(B):
                if al[j] and nl[j] != eos_id:
                    seqs[j].append(nl[j])
            alive = alive & (nxt != eos_id)
            if not bool(alive.any()) or step == max_new - 1:
                break
            att_g = torch.cat([att_g, torch.ones((B, 1), dtype=torch.long, device=att.device)], dim=1)
            o = model(input_ids=nxt[:, None], attention_mask=att_g, cache=past, use_cache=True)
            past = get_cache(o)
            n_app += 1
            lp = torch.log_softmax(o.logits[:, -1].float(), dim=-1)
        if n_app:
            past.crop(-n_app)
        assert past.get_seq_length() == L, (past.get_seq_length(), L)
        gen = [tok.decode(sq, skip_special_tokens=True).strip() for sq in seqs]
        glp = glp.tolist()
        # candidates: NONE + given + greedy answer
        rows, flat, texts = [], [], []
        for j, i in enumerate(b):
            cs = [NONE] + [c for c in cand_lists[i] if c != NONE]
            if gen[j] and gen[j] not in cs:
                cs.append(gen[j])
            texts.append(cs)
            for c in cs:
                rows.append(j)
                flat.append(answer_ids(tok, c, eos_id))
        N = len(flat)
        idx = torch.tensor(rows, device=ids.device)
        first = torch.tensor([c[0] for c in flat], device=ids.device)
        scores = lp0[idx, first].clone()
        order_n = sorted(range(N), key=lambda n: len(flat[n]))
        max_rows = max(1, int(token_budget * 1.5) // max(1, L))
        pos = 0
        while pos < N:
            chunk = order_n[pos:pos + max_rows]
            M = max(len(flat[n]) for n in chunk) - 1
            if M > 0:
                try:
                    cidx = idx[torch.tensor(chunk, device=ids.device)]
                    pc = DynamicCache(ddp_cache_data=[(lay.keys[cidx], lay.values[cidx]) for lay in past.layers])
                    inp = torch.full((len(chunk), M), pad_id, dtype=torch.long)
                    tgt = torch.full((len(chunk), M), -1, dtype=torch.long)
                    for q, n in enumerate(chunk):
                        c = flat[n]
                        k = len(c) - 1
                        if k > 0:
                            inp[q, :k] = torch.tensor(c[:-1])
                            tgt[q, :k] = torch.tensor(c[1:])
                    inp, tgt = inp.to(dev), tgt.to(dev)
                    full_att = torch.cat([att[cidx], torch.ones((len(chunk), M), dtype=torch.long, device=att.device)], dim=1)
                    o2 = model(input_ids=inp, attention_mask=full_att, cache=pc, use_cache=False)
                    lp2 = torch.log_softmax(o2.logits.float(), dim=-1)
                    tok_lp = lp2.gather(2, tgt.clamp(min=0)[..., None]).squeeze(-1)
                    scores[torch.tensor(chunk, device=ids.device)] += (tok_lp * (tgt >= 0)).sum(1)
                    del o2, lp2, pc
                except torch.OutOfMemoryError:
                    pc = o2 = lp2 = None
                    torch.cuda.empty_cache()
                    if max_rows == 1:
                        raise
                    max_rows = max(1, max_rows // 2)
                    continue
            pos += len(chunk)
        scores = scores.tolist()
        k = 0
        got = []
        for j, i in enumerate(b):
            cs = texts[j]
            got.append((dict(zip(cs, scores[k:k + len(cs)])), gen[j], glp[j]))
            k += len(cs)
        del past, out
        return got

    # out of memory: a batch is halved, a single prompt goes in two halves
    import gc
    split_len = int(os.environ.get("LLM_SPLIT_LEN", "1400"))
    for b in batches:
        todo = [b]
        while todo:
            cur = todo.pop()
            got = None
            try:
                got = run_batch(cur, len(cur) == 1 and lens[cur[0]] >= split_len)
            except torch.OutOfMemoryError:
                pass
            tries = 0
            while got is None:
                gc.collect()
                torch.cuda.empty_cache()
                if len(cur) > 1:
                    h = len(cur) // 2
                    todo += [cur[h:], cur[:h]]
                    print(f"out of memory on a batch of {len(cur)} prompts (up to {max(lens[i] for i in cur)} tokens): halved", flush=True)
                    break
                tries += 1
                if tries > 6:
                    raise RuntimeError(f"out of memory on a single prompt of {lens[cur[0]]} tokens, {tries - 1} attempts")
                print(f"out of memory on a prompt of {lens[cur[0]]} tokens: attempt {tries} with the prompt pass in two halves", flush=True)
                if tries > 1:
                    time.sleep(10)
                try:
                    got = run_batch(cur, True)
                except torch.OutOfMemoryError:
                    pass
            if got is not None:
                for i, r in zip(cur, got):
                    res[i] = r
    return res


def predict_set(model, tok, df, args, eos_id, pad_id):
    """Returns {chat_id: {cands: {text: log P}, gen: text, gen_lp: float}}."""
    out, rows, prompts, cl = {}, [], [], []
    for r in df.itertuples():
        cs = cand_texts(r.msgs)
        if not cs:
            out[r.chat_id] = dict(cands={NONE: 0.0}, gen=NONE, gen_lp=0.0, skipped=True)
            continue
        rows.append(r)
        prompts.append(build_prompt_ids(tok, r.msgs, r.vertical, args.max_chars))
        cl.append(cs)
    res = infer(model, tok, prompts, cl, eos_id, pad_id, args.infer_budget)
    for r, (sc, g, glp) in zip(rows, res):
        out[r.chat_id] = dict(cands=sc, gen=g, gen_lp=glp)
    return out


def decode_from_scores(pr, msgs):
    """Returns (best non-NONE candidate found in buyer messages, its probability, probability of NONE)."""
    best, bl = NONE, -1e9
    buyer = [m["text"] for m in msgs if not m["side"]]
    for c, lp in pr["cands"].items():
        if c == NONE:
            continue
        if lp > bl and any(c in t for t in buyer):
            best, bl = c, lp
    return best, math.exp(bl) if best != NONE else 0.0, math.exp(pr["cands"][NONE])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None, help="commit of the weights on Hugging Face")
    ap.add_argument("--name", required=True)
    ap.add_argument("--protocol", default="trainonly", choices=["trainonly", "trainval", "full"])
    ap.add_argument("--fold", default="0", help="held-out common fold, or several joined by commas (e.g. 1,2)")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--quant", type=int, default=0, help="0: bf16, 4: bnb nf4, -1: pre-quantized repo")
    ap.add_argument("--max_chars", type=int, default=6000)
    ap.add_argument("--token_budget", type=int, default=3000)
    ap.add_argument("--infer_budget", type=int, default=5000)
    ap.add_argument("--max_bs", type=int, default=16)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_adapter", type=int, default=0)
    ap.add_argument("--eval_every", type=float, default=1.0, help="monitor every N epochs")
    ap.add_argument("--mon_n", type=int, default=800)
    ap.add_argument("--predict_only", type=int, default=0)
    ap.add_argument("--train_only", type=int, default=0, help="save the adapter and stop; the sets are predicted by a separate --predict_only run")
    ap.add_argument("--fit_rows", type=int, default=0, help="train on a random sample of this many rows of the training part (0: all of it)")
    ap.add_argument("--sets", default="", help="predict only these sets, in this order (comma separated: oof,val,test); default all of the protocol")
    ap.add_argument("--stress", type=int, default=0)
    args = ap.parse_args()
    hold = [int(x) for x in str(args.fold).split(",")]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    import pandas as pd
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    t0 = time.time()
    tok, model = load_model(args)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id == tok.unk_token_id:
        eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    if args.quant != 0:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(args.grad_ckpt))
    elif args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False
    out_dir = os.path.join(PREDS, args.name)
    os.makedirs(out_dir, exist_ok=True)
    tag = "fold" + "".join(str(x) for x in hold) if args.protocol != "full" else "full"
    adapter_dir = os.path.join(out_dir, f"adapter_{args.protocol}_{tag}")
    if args.predict_only:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
    else:
        cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"loaded {args.model} in {time.time() - t0:.0f}s trainable={n_tr / 1e6:.1f}M mem={torch.cuda.memory_allocated() / 2**30:.1f}G eos={eos_id} pad={pad_id}", flush=True)

    tr, va, te = load("train"), load("val"), load("test")
    folds = load_folds()
    tr["fold"] = tr.chat_id.map(folds)
    va["fold"] = va.chat_id.map(folds)
    if args.protocol == "trainonly":
        fit = tr[~tr.fold.isin(hold)]
        sets = {"oof": tr[tr.fold.isin(hold)], "val": va, "test": te}
    elif args.protocol == "trainval":
        al = pd.concat([tr, va], ignore_index=True)
        fit = al[~al.fold.isin(hold)]
        sets = {"oof": al[al.fold.isin(hold)], "test": te}
    else:
        fit = tr
        sets = {"val": va, "test": te}
    if args.fit_rows and len(fit) > args.fit_rows:
        fit = fit.sample(n=args.fit_rows, random_state=args.seed).sort_index()
        print(f"training part cut to a random sample of {len(fit)} rows", flush=True)
    if args.limit:
        fit = fit.head(args.limit)
        sets = {k: v.head(max(50, args.limit // 8)) for k, v in sets.items()}
    if args.sets:
        sets = {k: sets[k] for k in args.sets.split(",") if k in sets}
        assert sets, "no set left to predict"

    if args.stress:
        import pandas as pd
        al = pd.concat([tr, va, te], ignore_index=True)
        al["w"] = [sum(len(m["text"]) for m in ms) * (len(cand_texts(ms)) + 2) for ms in al.msgs]
        worst = al.sort_values("w", ascending=False).head(args.stress)
        model.eval()
        t1 = time.time()
        pr = predict_set(model, tok, worst, args, eos_id, pad_id)
        print(f"stress ok n={len(worst)} in {time.time() - t1:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.2f}G", flush=True)
        rnd = al.sample(600, random_state=1)
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        pr = predict_set(model, tok, rnd, args, eos_id, pad_id)
        print(f"random 600 in {time.time() - t1:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.2f}G", flush=True)
        return
    P, A = [], []
    n_skip = 0
    if args.predict_only:
        fit = fit.head(0)
    for r in fit.itertuples():
        if not cand_texts(r.msgs, limit=1):
            n_skip += 1
            continue
        P.append(build_prompt_ids(tok, r.msgs, r.vertical, args.max_chars))
        A.append(answer_ids(tok, r.target, eos_id))
    lens = [len(p) + len(a) for p, a in zip(P, A)]
    print(f"fit skipped (no buyer number) {n_skip}", flush=True)
    if lens:
        print(f"fit n={len(P)} tokens mean={np.mean(lens):.0f} p95={np.percentile(lens, 95):.0f} max={max(lens)} total={sum(lens) / 1e6:.2f}M", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999)) if params else None
    rng = random.Random(args.seed)
    spe = len(make_batches(lens, args.token_budget, args.max_bs, False, rng)) if lens else 1
    total = int(spe * args.epochs) if lens else 0
    warm = max(1, int(total * args.warmup))
    sched = None
    if opt is not None:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    print(f"steps/epoch={spe} total={total}", flush=True)

    def monitor(tag):
        mon = "oof" if "oof" in sets else "val"
        d = sets[mon]
        if len(d) > args.mon_n:
            d = d.sample(args.mon_n, random_state=0)
        model.eval()
        torch.cuda.empty_cache()
        try:
            pr = predict_set(model, tok, d, args, eos_id, pad_id)
        except Exception as e:
            print(f"{tag} | monitor failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()
            model.train()
            return
        dec = [decode_from_scores(pr[r.chat_id], r.msgs) for r in d.itertuples()]
        gen = [pr[r.chat_id]["gen"] or NONE for r in d.itertuples()]
        mg, rg = macro_f1(d, gen)
        best = (0, 0)
        for thr in np.arange(0.2, 0.71, 0.05):
            m, _ = macro_f1(d, [t if p > thr else NONE for t, p, _ in dec])
            if m > best[0]:
                best = (m, thr)
        print(f"{tag} | {mon}[{len(d)}]: greedy macro={mg:.4f} {({k: round(v, 3) for k, v in rg.items()})} scored best={best[0]:.4f}@{best[1]:.2f} "
              f"t={time.time() - t0:.0f}s", flush=True)
        model.train()

    step, ep = 0, 0
    next_eval = args.eval_every
    model.train()
    while step < total:
        batches = make_batches(lens, args.token_budget, args.max_bs, True, rng)
        tl, tn, te0 = 0.0, 0, time.time()
        for b in batches:
            if step >= total:
                break
            L = max(lens[i] for i in b)
            K = max(len(A[i]) for i in b) + 1
            ids = torch.full((len(b), L), pad_id, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            lab = torch.full((len(b), L), -100, dtype=torch.long)
            for j, i in enumerate(b):
                seq = P[i] + A[i]
                ids[j, L - len(seq):] = torch.tensor(seq)
                att[j, L - len(seq):] = 1
                lab[j, L - len(A[i]):] = torch.tensor(A[i])
            ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=att, logits_to_keep=K)
            logits = out.logits[:, :-1].float()
            tgt = lab[:, L - K + 1:]
            mask = tgt != -100
            loss_tok = torch.nn.functional.cross_entropy(logits[mask], tgt[mask], reduction="sum")
            loss = loss_tok / len(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            tl += loss.item()
            tn += 1
            if step % 100 == 0:
                print(f"  step {step}/{total} loss={tl / tn:.4f} {time.time() - te0:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
            if step / spe >= next_eval and step < total:
                opt.zero_grad(set_to_none=True)
                del out, logits, loss, loss_tok
                monitor(f"epoch {step / spe:.2f}")
                next_eval += args.eval_every
        ep += 1
        print(f"epoch {ep} loss={tl / max(1, tn):.4f} time={time.time() - te0:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
    if not args.limit and not args.predict_only:
        model.save_pretrained(adapter_dir)
    if args.train_only:
        print(f"done {args.name} {args.protocol} {tag}: adapter saved, sets not predicted (train_only), total {time.time() - t0:.0f}s", flush=True)
        return
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    del opt
    torch.cuda.empty_cache()
    if not args.predict_only:
        monitor("final")

    model.eval()
    result = {}
    part_path = os.path.join(out_dir, ("sample_" if args.limit else "") + f"{args.protocol}_{tag}.pkl.part")
    if args.predict_only and os.path.exists(part_path):
        with open(part_path, "rb") as f:
            result = pickle.load(f)
        print(f"resumed from the partial file: {[(k, len(v)) for k, v in result.items()]}", flush=True)
    for k, d in sets.items():
        if k in result and len(result[k]) == d.chat_id.nunique():
            continue
        t1 = time.time()
        result[k] = predict_set(model, tok, d, args, eos_id, pad_id)
        print(f"predicted {k} n={len(d)} in {time.time() - t1:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        with open(part_path, "wb") as f:
            pickle.dump(result, f, protocol=4)
        torch.cuda.empty_cache()
    fname = f"{args.protocol}_{tag}.pkl.gz" if not args.limit else f"sample_{args.protocol}_{tag}.pkl.gz"
    write_preds(os.path.join(out_dir, fname), {k: pack_predictions(result[k], sets[k]) for k in sets})
    if os.path.exists(part_path):
        os.remove(part_path)
    print(f"done {args.name} {args.protocol} {tag} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
