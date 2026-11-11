"""Train upper Conformer layers (7..17) with Phonological Feature Dropout (PFD) on pure native Hindi.

Modes (all trained on identical native Hindi speech, zero accented data, zero LAHAJA data):
  native_clean   Control A: clean native distillation + CTC (no feature dropout)
  rand_subspace  Control B: matched-gate random rank-1 subspace dropout at layer 6
  specaug        Control C: SpecAugment time/frequency masking on mel features
  pfd            Ours: utterance-level posterior-gated 10-axis LEACE Phonological Feature Dropout
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from salproj import data
from salproj.decode import MODELS, load_nemo
from salproj.pfd.dataset import Utterance, load_native_train, read_audio_16k
from salproj.pfd.features import FEATURE_AXES, feature_token_mask, make_random_projectors


def _freeze_bn(module: nn.Module, freeze_dropout: bool = False) -> None:
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        elif freeze_dropout and isinstance(m, nn.Dropout):
            m.eval()


def _greedy_ids(logp: torch.Tensor, elen: torch.Tensor, blank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Collapse frame-level argmax logp (B, T, V+1) into CTC greedy pseudo-label sequences."""
    preds = logp.argmax(dim=-1).cpu().tolist()
    lens = elen.cpu().tolist()
    seqs: list[int] = []
    seq_lens: list[int] = []
    for row, L in zip(preds, lens):
        prev = -1
        out_u: list[int] = []
        for tok in row[: int(L)]:
            if tok != blank and tok != prev:
                out_u.append(int(tok))
            prev = tok
        seqs.extend(out_u)
        seq_lens.append(len(out_u))
    return (torch.tensor(seqs, dtype=torch.long, device=logp.device),
            torch.tensor(seq_lens, dtype=torch.long, device=logp.device))


def _weighted_kl(prob_t: torch.Tensor, logp_t: torch.Tensor, logp_s: torch.Tensor,
                 valid: torch.Tensor, blank: int, nb_weight: float) -> torch.Tensor:
    """Frame-level KL(teacher || student) upweighting non-blank phoneme spike frames."""
    kl = (prob_t * (logp_t - logp_s)).sum(-1)  # (B, T)
    if nb_weight > 0.0:
        w = (1.0 + nb_weight * (1.0 - prob_t[..., blank])) * valid.float()
        return (kl * w).sum() / w.sum().clamp_min(1.0)
    return kl[valid].mean()


def _specaug_feats(feats: torch.Tensor, flen: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Standard SpecAugment (2 freq masks up to 15%, 2 time masks up to 10%) on (B, F, T)."""
    out = feats.clone()
    B, nF, _ = out.shape
    for b in range(B):
        T = int(flen[b].item())
        for _ in range(2):
            fw = int(rng.integers(1, max(2, int(0.15 * nF))))
            f0 = int(rng.integers(0, max(1, nF - fw)))
            out[b, f0 : f0 + fw, :T] = 0.0
        for _ in range(2):
            tw = int(rng.integers(1, max(2, int(0.10 * T))))
            t0 = int(rng.integers(0, max(1, T - tw)))
            out[b, :, t0 : t0 + tw] = 0.0
    return out


def _collate(batch: list[tuple[np.ndarray, list[int]]], device: str):
    lens = torch.tensor([len(w) for w, _ in batch], dtype=torch.long)
    sig = np.zeros((len(batch), int(lens.max())), dtype=np.float32)
    for i, (w, _) in enumerate(batch):
        sig[i, : len(w)] = w
    targets = torch.tensor([t for _, y in batch for t in y], dtype=torch.long)
    tgt_lens = torch.tensor([len(y) for _, y in batch], dtype=torch.long)
    return (torch.from_numpy(sig).to(device), lens.to(device),
            targets.to(device), tgt_lens.to(device))


def train(args) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    bank_obj = torch.load(args.bank, map_location="cpu", weights_only=False)
    layer = int(bank_obj["layer"])
    raw_bank: dict[str, dict[str, np.ndarray]] = bank_obj["bank"]
    axes = sorted(raw_bank.keys())
    if args.mode == "rand_subspace":
        use_bank = make_random_projectors(raw_bank, seed=args.seed + 99)
    else:
        use_bank = raw_bank

    teacher = load_nemo(MODELS["lahaja-m3"], "cuda")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = load_nemo(MODELS["lahaja-m3"], "cuda")
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)

    # Unfreeze upper Conformer layers (layer..16, 0-based) and optionally ctc_decoder; keep BatchNorm fixed
    trainable: list[nn.Parameter] = []
    for lay in student.encoder.layers[layer:]:
        lay.train()
        for p in lay.parameters():
            p.requires_grad_(True)
        _freeze_bn(lay, freeze_dropout=args.no_dropout)
        trainable.extend(p for p in lay.parameters() if p.requires_grad)
    if args.train_ctc_head:
        student.ctc_decoder.train()
        for p in student.ctc_decoder.parameters():
            p.requires_grad_(True)
        trainable.extend(p for p in student.ctc_decoder.parameters() if p.requires_grad)

    n_train_params = sum(p.numel() for p in trainable)
    print(f"mode={args.mode} layer={layer} trainable_params={n_train_params:,} axes={axes}", flush=True)

    sp = teacher.tokenizer
    vocab = [sp.ids_to_tokens([i])[0] for i in range(sp.vocab_size)]
    blank = len(vocab)

    tproj = {
        ax: {k: torch.tensor(v, dtype=torch.float32, device="cuda") for k, v in pr.items() if k in ("mu", "delta", "w")}
        for ax, pr in use_bank.items()
    }
    tmask = {
        ax: torch.tensor(feature_token_mask(vocab, ax), device="cuda")
        for ax in axes
    }

    # Load and filter native Hindi training utterances
    utts: list[Utterance] = load_native_train(args.cv_dir, args.fleurs_dir)
    if args.max_utts and len(utts) > args.max_utts:
        idx_sub = rng.choice(len(utts), size=args.max_utts, replace=False)
        utts = [utts[i] for i in sorted(idx_sub)]
    print(f"Total candidate native Hindi utterances: {len(utts)}", flush=True)

    # Hook on student.encoder.layers[layer - 1] (frozen layer 6 output, shape (B, T, D))
    hook_state: dict = {"active": False, "specs": [], "gates": {}}

    def pfd_hook(mod, inp, out):
        if not hook_state["active"]:
            return out
        h = out.float().clone()
        B, T, _ = h.shape
        for b in range(B):
            for ax, alpha, use_gate in hook_state["specs"][b]:
                pr = tproj[ax]
                hb = h[b]  # (T, D)
                coeff = (hb - pr["mu"]) @ pr["w"]  # (T,)
                upd = coeff.unsqueeze(-1) * pr["delta"]  # (T, D)
                if use_gate:
                    g = hook_state["gates"][ax][b, :T].unsqueeze(-1)
                    hb = hb - alpha * g * upd
                else:
                    hb = hb - alpha * upd
                h[b] = hb
        return h.to(out.dtype)

    h_handle = student.encoder.layers[layer - 1].register_forward_hook(pfd_hook)

    ctc_fn = nn.CTCLoss(blank=blank, zero_infinity=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    est_steps = max(1, (len(utts) * args.epochs) // (args.batch_size * args.grad_accum))
    warmup = min(100, max(10, est_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, est_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.time()
    opt_step = 0
    micro = 0
    log_hist = []
    opt.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        order = rng.permutation(len(utts))
        buf: list[tuple[np.ndarray, list[int]]] = []
        ep_loss, ep_ctc, ep_klp, ep_klc, ep_msep, ep_batches = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        for i_ord in order:
            u = utts[i_ord]
            y = sp.text_to_ids(u.text)
            if not y:
                continue
            try:
                w = read_audio_16k(u.audio_path)
            except Exception:
                continue
            dur = len(w) / data.SAMPLE_RATE
            if dur < 0.5 or dur > 16.0:
                continue
            buf.append((w, y))
            if len(buf) < args.batch_size:
                continue

            sig, slen, targets, tgt_lens = _collate(buf, "cuda")
            buf.clear()

            # 1. Frozen teacher forward pass (clean native reference; no_grad so feats works with autograd)
            with torch.no_grad():
                feats, flen = teacher.preprocessor(input_signal=sig, length=slen)
                enc_t, elen = teacher.encoder(audio_signal=feats, length=flen)
                lp_t = teacher.ctc_decoder(encoder_output=enc_t).float()
                logp_t = F.log_softmax(lp_t, dim=-1)
                prob_t = logp_t.exp()

            B, T, _ = logp_t.shape
            # Skip pathological batch if any target exceeds encoded length
            if (tgt_lens > elen).any():
                continue
            valid = torch.arange(T, device="cuda")[None, :] < elen[:, None]  # (B, T)
            if args.w_pseudo_ctc > 0:
                p_tgts, p_lens = _greedy_ids(logp_t, elen, blank)
                if (p_lens == 0).any() or (p_lens > elen).any():
                    continue
            else:
                p_tgts, p_lens = targets, tgt_lens

            # 2. Student clean pass (anchoring so native & spontaneous Hindi never drift)
            hook_state["active"] = False
            enc_c, _ = student.encoder(audio_signal=feats, length=flen)
            lp_c = student.ctc_decoder(encoder_output=enc_c).float()
            logp_c = F.log_softmax(lp_c, dim=-1)
            kl_clean = _weighted_kl(prob_t, logp_t, logp_c, valid, blank, args.nb_weight)
            mse_clean = ((enc_c.float() - enc_t.float()) ** 2).mean(dim=1)[valid].mean()

            # 3. Student perturbed pass
            if args.mode == "native_clean":
                loss_ctc = ctc_fn(logp_c.transpose(0, 1), targets, elen, tgt_lens) if args.w_ctc > 0 else torch.zeros_like(kl_clean)
                loss_pctc = ctc_fn(logp_c.transpose(0, 1), p_tgts, elen, p_lens) if args.w_pseudo_ctc > 0 else torch.zeros_like(kl_clean)
                kl_pert = torch.zeros_like(kl_clean)
                mse_pert = torch.zeros_like(mse_clean)
                loss = args.w_ctc * loss_ctc + args.w_pseudo_ctc * loss_pctc + args.w_clean * (kl_clean + mse_clean)
            elif args.mode == "specaug":
                feats_aug = _specaug_feats(feats, flen, rng)
                enc_p, _ = student.encoder(audio_signal=feats_aug, length=flen)
                lp_p = student.ctc_decoder(encoder_output=enc_p).float()
                logp_p = F.log_softmax(lp_p, dim=-1)
                loss_ctc = ctc_fn(logp_p.transpose(0, 1), targets, elen, tgt_lens) if args.w_ctc > 0 else torch.zeros_like(kl_clean)
                loss_pctc = ctc_fn(logp_p.transpose(0, 1), p_tgts, elen, p_lens) if args.w_pseudo_ctc > 0 else torch.zeros_like(kl_clean)
                kl_pert = _weighted_kl(prob_t, logp_t, logp_p, valid, blank, args.nb_weight)
                mse_pert = ((enc_p.float() - enc_t.float()) ** 2).mean(dim=1)[valid].mean()
                loss = (args.w_ctc * loss_ctc + args.w_pseudo_ctc * loss_pctc + args.w_kl * kl_pert
                        + args.w_mse * mse_pert + args.w_clean * (kl_clean + mse_clean))
            else:
                # pfd or rand_subspace: sample utterance-level phonological dropout profile
                specs_b = []
                used_axes: set[str] = set()
                for b in range(B):
                    if rng.random() < args.p_drop:
                        k = int(rng.integers(args.min_axes, args.max_axes + 1))
                        chosen = list(rng.choice(axes, size=k, replace=False))
                        sp_u = []
                        for ax in chosen:
                            alpha = float(rng.uniform(args.alpha_lo, args.alpha_hi))
                            use_gate = bool(rng.random() < args.p_gated)
                            sp_u.append((ax, alpha, use_gate))
                            used_axes.add(ax)
                        specs_b.append(sp_u)
                    else:
                        specs_b.append([])
                gates = {}
                with torch.no_grad():
                    for ax in used_axes:
                        mass = prob_t[:, :, tmask[ax]].sum(-1)  # (B, T)
                        gates[ax] = F.max_pool1d(mass.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1).clamp(0.0, 1.0)
                hook_state["active"] = True
                hook_state["specs"] = specs_b
                hook_state["gates"] = gates
                enc_p, _ = student.encoder(audio_signal=feats, length=flen)
                hook_state["active"] = False
                lp_p = student.ctc_decoder(encoder_output=enc_p).float()
                logp_p = F.log_softmax(lp_p, dim=-1)
                loss_ctc = ctc_fn(logp_p.transpose(0, 1), targets, elen, tgt_lens) if args.w_ctc > 0 else torch.zeros_like(kl_clean)
                loss_pctc = ctc_fn(logp_p.transpose(0, 1), p_tgts, elen, p_lens) if args.w_pseudo_ctc > 0 else torch.zeros_like(kl_clean)
                kl_pert = _weighted_kl(prob_t, logp_t, logp_p, valid, blank, args.nb_weight)
                mse_pert = ((enc_p.float() - enc_t.float()) ** 2).mean(dim=1)[valid].mean()
                loss = (args.w_ctc * loss_ctc + args.w_pseudo_ctc * loss_pctc + args.w_kl * kl_pert
                        + args.w_mse * mse_pert + args.w_clean * (kl_clean + mse_clean))

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            micro += 1
            ep_loss += float(loss.item())
            ep_ctc += float(loss_ctc.item())
            ep_klp += float(kl_pert.item())
            ep_klc += float(kl_clean.item())
            ep_msep += float(mse_pert.item())
            ep_batches += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 50 == 0:
                    print(f"  ep={epoch+1} step={opt_step} lr={sched.get_last_lr()[0]:.2e} "
                          f"loss={ep_loss/ep_batches:.4f} ctc={ep_ctc/ep_batches:.4f} "
                          f"kl_p={ep_klp/ep_batches:.4f} mse_p={ep_msep/ep_batches:.4f} "
                          f"kl_c={ep_klc/ep_batches:.4f} ({time.time()-t0:.0f}s)", flush=True)

        rec = {
            "epoch": epoch + 1, "steps": opt_step, "batches": ep_batches,
            "loss": round(ep_loss / max(ep_batches, 1), 4),
            "ctc": round(ep_ctc / max(ep_batches, 1), 4),
            "kl_pert": round(ep_klp / max(ep_batches, 1), 4),
            "mse_pert": round(ep_msep / max(ep_batches, 1), 4),
            "kl_clean": round(ep_klc / max(ep_batches, 1), 4),
            "secs": round(time.time() - t0, 1),
        }
        log_hist.append(rec)
        print(f"Epoch {epoch+1}/{args.epochs} done: {json.dumps(rec)}", flush=True)

    h_handle.remove()

    # Save compact fp16 delta checkpoint of trainable upper layers + ctc_decoder
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "upper_fp16.pt"
    upper_sd = {
        k: v.detach().half().cpu()
        for k, v in student.state_dict().items()
        if k.startswith("ctc_decoder.") or any(k.startswith(f"encoder.layers.{j}.") for j in range(layer, len(student.encoder.layers)))
    }
    torch.save({
        "mode": args.mode, "layer": layer, "tag": args.tag,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": log_hist, "state_dict": upper_sd,
    }, ckpt_path)
    (out_dir / "train_log.json").write_text(json.dumps(log_hist, indent=2) + "\n", encoding="utf-8")
    print(f"Saved checkpoint to {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return ckpt_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("native_clean", "rand_subspace", "specaug", "pfd"), required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--bank", type=Path, default=Path("outputs/pfd/leace_bank.pt"))
    ap.add_argument("--cv-dir", type=Path, default=Path("data/cv22_hi"))
    ap.add_argument("--fleurs-dir", type=Path, default=Path("data/fleurs_train"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/pfd"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--w-ctc", type=float, default=0.5)
    ap.add_argument("--w-pseudo-ctc", type=float, default=0.0,
                    help="sequence-level CTC loss against frozen teacher greedy pseudo-labels (prevents blank shift)")
    ap.add_argument("--nb-weight", type=float, default=0.0,
                    help="extra KL weight on non-blank teacher frames: w = 1 + nb_weight * (1 - P_blank)")
    ap.add_argument("--w-kl", type=float, default=1.0)
    ap.add_argument("--w-mse", type=float, default=0.5)
    ap.add_argument("--w-clean", type=float, default=0.5)
    ap.add_argument("--p-drop", type=float, default=0.85)
    ap.add_argument("--p-gated", type=float, default=0.80)
    ap.add_argument("--min-axes", type=int, default=1)
    ap.add_argument("--max-axes", type=int, default=3)
    ap.add_argument("--alpha-lo", type=float, default=0.7)
    ap.add_argument("--alpha-hi", type=float, default=1.5)
    ap.add_argument("--train-ctc-head", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--no-dropout", action="store_true", default=False)
    ap.add_argument("--max-utts", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    args.tag = args.tag or args.mode
    train(args)


if __name__ == "__main__":
    main()
