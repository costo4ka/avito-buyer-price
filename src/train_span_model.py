"""Encoder with start, end and has-price heads.

protocols:
  trainonly: fit on train rows with fold != k, predict train rows of fold k (oof), val, test
  trainval:  fit on train+val rows with fold != k, predict rows of fold k (oof), test
  full:      fit on all train rows, predict val, test
out: preds/<name>/<protocol>_fold<k>.pkl.gz, log-probs of start and end per token, null and has-price scores
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NONE, PREDS, load, load_folds, macro_f1, write_preds  # noqa: E402
from prep import Dialog, gold_spans  # noqa: E402

NEG = -1e4


def build_items(df, tok, max_len: int, overlap: int, with_gold: bool):
    """Returns (records per dialogue, window items, number of misaligned targets)."""
    recs, items = [], []
    W = max_len - 2
    n_mis = 0
    for r in df.itertuples():
        d = Dialog(r.msgs, r.vertical)
        enc = tok(d.text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)
        ids = enc["input_ids"]
        off = []
        for a, b in enc["offset_mapping"]:
            while a < b and d.text[a].isspace():
                a += 1
            off.append((a, b))
        n = len(ids)
        tok_msg = [d.c_msg[a] if a < b and a < len(d.c_msg) else -1 for a, b in off]
        allowed = np.array([m >= 0 and d.buyer[m] for m in tok_msg], dtype=bool)
        gold = []
        if with_gold and r.target != NONE:
            c2t = np.full(len(d.text) + 1, -1, dtype=np.int32)
            for k, (a, b) in enumerate(off):
                c2t[a:b] = k
            for mi, s, e in gold_spans(r.msgs, r.target):
                f = d.orig_to_full(mi, s, e)
                if f is None:
                    continue
                ts, te = c2t[f[0]], c2t[f[1] - 1]
                if ts < 0 or te < 0:
                    continue
                if off[ts][0] != f[0] or off[te][1] != f[1]:
                    n_mis += 1
                gold.append((int(ts), int(te)))
        rec = dict(chat_id=r.chat_id, n=n, off=np.array(off, dtype=np.int32).reshape(-1, 2), allowed=allowed,
                   gold=gold, pos=bool(with_gold and r.target != NONE), vertical=r.vertical,
                   target=getattr(r, "target", None), tok_msg=np.array(tok_msg, dtype=np.int32))
        ri = len(recs)
        recs.append(rec)
        if n <= W:
            wins = [(0, n)]
        else:
            step = W - overlap
            wins = []
            a = 0
            while True:
                b = min(a + W, n)
                wins.append((a, b))
                if b == n:
                    break
                a += step
        for a, b in wins:
            g = [(s - a, e - a) for s, e in gold if s >= a and e < b]
            items.append(dict(ri=ri, a=a, b=b, ids=ids[a:b], allowed=allowed[a:b], gold=g))
    return recs, items, n_mis


def make_batches(items, token_budget: int, max_bs: int, shuffle: bool, rng: random.Random):
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = len(items[i]["ids"]) + 2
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


def collate(items, idxs, cls_id, sep_id, pad_id, device):
    B = len(idxs)
    L = max(len(items[i]["ids"]) for i in idxs) + 2
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    allowed = torch.zeros((B, L), dtype=torch.bool)
    gs = torch.zeros((B, L), dtype=torch.bool)
    ge = torch.zeros((B, L), dtype=torch.bool)
    has = torch.zeros(B)
    for j, i in enumerate(idxs):
        it = items[i]
        n = len(it["ids"])
        ids[j, 0] = cls_id
        ids[j, 1:n + 1] = torch.tensor(it["ids"], dtype=torch.long)
        ids[j, n + 1] = sep_id
        att[j, :n + 2] = 1
        allowed[j, 0] = True
        allowed[j, 1:n + 1] = torch.from_numpy(it["allowed"])
        if it["gold"]:
            has[j] = 1
            for s, e in it["gold"]:
                gs[j, s + 1] = True
                ge[j, e + 1] = True
        else:
            gs[j, 0] = True
            ge[j, 0] = True
    return ids.to(device), att.to(device), allowed.to(device), gs.to(device), ge.to(device), has.to(device)


class QAModel(nn.Module):
    def __init__(self, name: str, dropout: float = 0.1, revision: str | None = None):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(name, revision=revision)
        h = self.enc.config.hidden_size
        self.qa = nn.Linear(h, 2)
        self.cls = nn.Linear(h, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids, att):
        out = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        out = out.float()
        lg = self.qa(self.drop(out))
        return lg[..., 0], lg[..., 1], self.cls(self.drop(out[:, 0])).squeeze(-1)


def span_loss(logits, allowed, gold):
    logits = logits.masked_fill(~allowed, NEG)
    ls = torch.log_softmax(logits, dim=-1)
    return -torch.logsumexp(ls.masked_fill(~gold, NEG * 10), dim=-1)


@torch.no_grad()
def predict(model, recs, items, tok, args, device):
    model.eval()
    rng = random.Random(0)
    batches = make_batches(items, args.token_budget * 2, args.max_bs * 2, False, rng)
    win_out = {}
    for b in batches:
        ids, att, allowed, _, _, _ = collate(items, b, tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, device)
        with torch.autocast("cuda", dtype=args.amp_dtype, enabled=args.amp):
            sl, el, cl = model(ids, att)
        ls = torch.log_softmax(sl.float().masked_fill(~allowed, NEG), dim=-1).cpu().numpy()
        le = torch.log_softmax(el.float().masked_fill(~allowed, NEG), dim=-1).cpu().numpy()
        cl = cl.float().cpu().numpy()
        for j, i in enumerate(b):
            n = len(items[i]["ids"])
            win_out[i] = (ls[j, :n + 1].copy(), le[j, :n + 1].copy(), float(cl[j]))
    out = {}
    by_rec: dict[int, list[int]] = {}
    for i, it in enumerate(items):
        by_rec.setdefault(it["ri"], []).append(i)
    for ri, wins in by_rec.items():
        rec = recs[ri]
        n = rec["n"]
        LS = np.full(n, NEG, dtype=np.float32)
        LE = np.full(n, NEG, dtype=np.float32)
        best_ctx = np.full(n, -1, dtype=np.int32)
        null, cls = [], []
        for i in wins:
            it = items[i]
            ls, le, cl = win_out[i]
            a, b = it["a"], it["b"]
            pos = np.arange(a, b)
            ctx = np.minimum(pos - a, b - 1 - pos)
            if len(wins) == 1:
                ctx[:] = 0
            upd = ctx > best_ctx[a:b]
            LS[a:b][upd] = ls[1:][upd]
            LE[a:b][upd] = le[1:][upd]
            best_ctx[a:b][upd] = ctx[upd]
            null.append(float(ls[0] + le[0]))
            cls.append(cl)
        out[rec["chat_id"]] = dict(ls=LS.astype(np.float16), le=LE.astype(np.float16), null=min(null), cls=max(cls),
                                   nwin=len(wins))
    return out


def decode_best(rec, pr, text_of, max_span: int = 24):
    """Best span by log p_start + log p_end within one message, returns (text, score - null)."""
    ls, le = pr["ls"].astype(np.float32), pr["le"].astype(np.float32)
    n = rec["n"]
    if n == 0:
        return NONE, -99.0
    top_s = np.argsort(-ls)[:10]
    best, bt = -1e9, None
    for s in top_s:
        if ls[s] <= NEG / 2:
            continue
        e_hi = min(n, s + max_span)
        seg = le[s:e_hi].copy()
        same = rec["tok_msg"][s:e_hi] == rec["tok_msg"][s]
        seg[~same] = NEG
        e = int(np.argmax(seg)) + s
        sc = ls[s] + le[e]
        if sc > best:
            best, bt = sc, (int(s), e)
    if bt is None:
        return NONE, -99.0
    return text_of(rec, bt[0], bt[1]), float(best - pr["null"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None, help="commit of the weights on Hugging Face")
    ap.add_argument("--name", required=True)
    ap.add_argument("--protocol", default="trainonly", choices=["trainonly", "trainval", "full"])
    ap.add_argument("--fold", default="0", help="held-out common fold, or several joined by commas (e.g. 1,2)")
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--llrd", type=float, default=1.0)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=192)
    ap.add_argument("--token_budget", type=int, default=6000)
    ap.add_argument("--max_bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--amp_dtype", default="bf16")
    ap.add_argument("--cls_w", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_model", type=int, default=0)
    ap.add_argument("--freeze_emb", type=int, default=1)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "adamw8bit"])
    args = ap.parse_args()
    hold = [int(x) for x in str(args.fold).split(",")]
    args.amp = bool(args.amp)
    args.amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tok.model_max_length = 10 ** 9
    if tok.cls_token_id is None:
        tok.cls_token = tok.bos_token
    if tok.sep_token_id is None:
        tok.sep_token = tok.eos_token

    tr, va, te = load("train"), load("val"), load("test")
    folds = load_folds()
    tr["fold"] = tr.chat_id.map(folds)
    va["fold"] = va.chat_id.map(folds)
    import pandas as pd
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
    if args.limit:
        fit = fit.head(args.limit)
        sets = {k: v.head(args.limit // 4) for k, v in sets.items()}

    t0 = time.time()
    recs, items, n_mis = build_items(fit, tok, args.max_len, args.overlap, True)
    drop = {i for i, r in enumerate(recs) if r["pos"] and not r["gold"]}
    items = [it for it in items if it["ri"] not in drop]
    lens = np.array([len(it["ids"]) for it in items])
    print(f"fit dialogs={len(recs)} windows={len(items)} dropped_unaligned={len(drop)} boundary_misaligned={n_mis} "
          f"tok mean={lens.mean():.0f} p95={np.percentile(lens, 95):.0f} max={lens.max()} prep {time.time() - t0:.0f}s", flush=True)
    pred_sets = {}
    for k, d in sets.items():
        pred_sets[k] = build_items(d, tok, args.max_len, args.overlap, False)[:2]

    def text_of(rec_df_map, rec, s, e):
        d, row = rec_df_map[rec["chat_id"]]
        a, b = int(rec["off"][s][0]), int(rec["off"][e][1])
        o = d.full_to_orig(a, b)
        if o is None:
            return NONE
        return row.msgs[o[0]]["text"][o[1]:o[2]]

    model = QAModel(args.model, revision=args.revision).to(device)
    if args.freeze_emb:
        for n, p in model.enc.named_parameters():
            if "word_embeddings" in n or n.endswith("tok_embeddings.weight"):
                p.requires_grad_(False)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params total={sum(p.numel() for p in model.parameters()) / 1e6:.0f}M trainable={n_train / 1e6:.0f}M", flush=True)
    # layer-wise lr decay
    no_decay = ("bias", "LayerNorm.weight", "layer_norm", "norm.weight")
    groups = []
    enc_params = list(model.enc.named_parameters())
    layers = getattr(getattr(model.enc, "encoder", None), "layer", None) or getattr(model.enc, "layers", None)
    n_layers = len(layers) if layers is not None else 0

    def layer_id(n: str) -> int:
        for key in ("encoder.layer.", "layers."):
            if key in n:
                try:
                    return int(n.split(key)[1].split(".")[0]) + 1
                except ValueError:
                    pass
        return 0 if "embed" in n else n_layers + 1

    for n, p in enc_params:
        if not p.requires_grad:
            continue
        lid = layer_id(n)
        lr = args.lr * (args.llrd ** (n_layers + 1 - lid)) if args.llrd < 1 else args.lr
        wd = 0.0 if any(nd in n for nd in no_decay) else args.wd
        groups.append({"params": [p], "lr": lr, "weight_decay": wd})
    groups.append({"params": list(model.qa.parameters()) + list(model.cls.parameters()), "lr": args.head_lr, "weight_decay": 0.0})
    if args.opt == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, betas=(0.9, 0.98), eps=1e-6)
    else:
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    rng = random.Random(args.seed)
    steps_per_epoch = len(make_batches(items, args.token_budget, args.max_bs, False, rng))
    total = int(steps_per_epoch * args.epochs)
    warm = int(total * args.warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.amp_dtype == torch.float16)
    print(f"steps/epoch={steps_per_epoch} total={total}", flush=True)

    step = 0
    ep = 0
    while step < total:
        model.train()
        batches = make_batches(items, args.token_budget, args.max_bs, True, rng)
        tl, tn = 0.0, 0
        te0 = time.time()
        for b in batches:
            if step >= total:
                break
            ids, att, allowed, gs, ge, has = collate(items, b, tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=args.amp_dtype, enabled=args.amp):
                sl, el, cl = model(ids, att)
            loss_span = (span_loss(sl.float(), allowed, gs) + span_loss(el.float(), allowed, ge)).mean() / 2
            loss_cls = nn.functional.binary_cross_entropy_with_logits(cl.float(), has)
            loss = loss_span + args.cls_w * loss_cls
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            step += 1
            tl += loss.item()
            tn += 1
            if not math.isfinite(tl):
                print("non-finite loss, abort", flush=True)
                sys.exit(3)
        ep += 1
        msg = f"epoch {ep} loss={tl / max(1, tn):.4f} time={time.time() - te0:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G"
        mon = "oof" if "oof" in sets else "val"
        d_mon = sets[mon]
        recs_m, items_m = pred_sets[mon]
        pr = predict(model, recs_m, items_m, tok, args, device)
        dmap = {r.chat_id: (Dialog(r.msgs, r.vertical), r) for r in d_mon.itertuples()}
        dec = [decode_best(rec, pr[rec["chat_id"]], lambda rec, s, e: text_of(dmap, rec, s, e)) for rec in recs_m]
        best = (0, 0)
        for thr in np.arange(-6, 6.01, 0.5):
            m, _ = macro_f1(d_mon, [t if sc > thr else NONE for t, sc in dec])
            if m > best[0]:
                best = (m, thr)
        m0, res0 = macro_f1(d_mon, [t if sc > 0 else NONE for t, sc in dec])
        print(msg + f" | {mon}: macro@0={m0:.4f} {({k: round(v, 3) for k, v in res0.items()})} best={best[0]:.4f}@{best[1]:.1f}", flush=True)

    out_dir = os.path.join(PREDS, args.name)
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for k in sets:
        recs_k, items_k = pred_sets[k]
        result[k] = predict(model, recs_k, items_k, tok, args, device)
    tag = "fold" + "".join(str(x) for x in hold) if args.protocol != "full" else "full"
    fname = f"{args.protocol}_{tag}.pkl.gz" if not args.limit else f"sample_{args.protocol}_{tag}.pkl.gz"
    write_preds(os.path.join(out_dir, fname), result)
    # offsets.pkl.gz: token offsets
    off_path = os.path.join(out_dir, "offsets.pkl.gz")
    if not os.path.exists(off_path) and not args.limit:
        offs = {}
        for d in (tr, va, te):
            recs_d, _, _ = build_items(d, tok, 10 ** 9, 0, False)
            for rec in recs_d:
                offs[rec["chat_id"]] = rec["off"]
        write_preds(off_path, {"offsets": offs})
    if args.save_model:
        torch.save(model.state_dict(), os.path.join(out_dir, f"{args.protocol}_{tag}.pt"))
    print(f"done {args.name} {args.protocol} {tag} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
