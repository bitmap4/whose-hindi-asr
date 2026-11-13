"""Sarvam-1 log-probability of every O5 hypothesis (docs/tta_o5.md), for n-best reranking.

Sarvam-1 (`sarvamai/sarvam-1`, 2B, public) is a decoder LM trained on English and ten Indic languages.
Score = sum of the token log-probabilities of the text after the BOS token. No parameter is changed.
Run in the sal env (transformers 4.46) on one GPU; the model is downloaded into node-local scratch.

  python -m salproj.tta.llm --tag o5v1 --dataset lahaja --shard 0
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from salproj import data

MODEL = "sarvamai/sarvam-1"


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset", default="lahaja")
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--batch", type=int, default=48)
    a = ap.parse_args()
    t0 = time.time()
    d = Path("outputs/tta/o5") / a.tag / a.dataset
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    rev = getattr(model.config, "_commit_hash", None)
    bos = tok.bos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    p = d / f"llm-{a.shard}.jsonl.gz"
    n_utts = 0
    with gzip.open(d / f"nbest-{a.shard}.jsonl.gz", "rt", encoding="utf-8") as fi, \
            gzip.open(p, "wt", encoding="utf-8") as fo:
        for line in fi:
            r = json.loads(line)
            texts = [h["text"] for h in r["hyps"]]
            ids = [[bos] + tok(t, add_special_tokens=False).input_ids for t in texts]
            scores = [0.0] * len(texts)
            order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
            for i in range(0, len(order), a.batch):
                idx = order[i:i + a.batch]
                L = max(len(ids[j]) for j in idx)
                x = torch.full((len(idx), L), pad, dtype=torch.long)
                m = torch.zeros((len(idx), L), dtype=torch.long)
                for k, j in enumerate(idx):
                    x[k, : len(ids[j])] = torch.tensor(ids[j])
                    m[k, : len(ids[j])] = 1
                x, m = x.cuda(), m.cuda()
                with torch.inference_mode():
                    logits = model(input_ids=x, attention_mask=m).logits.float()
                lp = logits[:, :-1].log_softmax(-1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
                lp = (lp * m[:, 1:]).sum(1)
                for k, j in enumerate(idx):
                    scores[j] = round(float(lp[k]), 4)
            fo.write(json.dumps({"utt_id": r["utt_id"], "llm": scores,
                                 "llm_ntok": [len(x) - 1 for x in ids]}) + "\n")
            n_utts += 1
    data.write_meta(p, step="o5_llm", model=MODEL, revision=rev, dtype="float16", dataset=a.dataset,
                    shard=a.shard, n_utts=n_utts, gpu=torch.cuda.get_device_name(0),
                    seconds=round(time.time() - t0, 1))
    print(f"llm {a.dataset} shard {a.shard}: {n_utts} utts in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
