"""One alignment pass: utterance, token and phone tables (prereg §5.1, §9).

A *pass* is one (system, reference field, err_phone nukta mode, fuzzy-window
cost). Every model and robustness variant that only filters or relabels rows
reuses the tables of a pass; variants that change the alignment (R6, R7 nukta,
R8, R16) are separate passes.

Tables (written as Parquet under ``<run>/passes/<pass>/``):

``utts``    one row per utterance: speaker, scenario, duration, word counts,
            utterance exclusion (``empty_hyp``, ``long_hyp``), insertion records,
            speaking rate.
``tokens``  one row per reference token: op, ``err_phone``, ``err_string``,
            eligibility (``excl`` = first failed §9 rule, "" if eligible), nph,
            log f_w, eng, C_w per contrast, SCHWA_FINAL role and outcome per view.
``phones``  one row per surface phone of every eligible S token without
            ``hyp_malformed`` / ``hyp_latin`` (the P1 token conditions except
            ``err_phone``, so R7 ``err_string`` can reuse it): position, manner
            class, role per phone-level contrast, unit-cost co-optimal ``y`` per
            outcome view (None = ambiguous), the substituting phone ``hyp``
            (default view; D1) and ``y_pairs`` (feature-cost ``phone_pairs``; R12).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from salproj import hindi_phones as hp
from salproj import phonology as ph
from salproj.align import align
from salproj.analysis import PHONE_CONTRASTS, PLACEBO, PLACEBO_TARGETS, PRIMARY_SYSTEM, VIEWS
from salproj.analysis import meta as M
from salproj.g2p import NUKTA, G2PError, g2p_word, safe_g2p
from salproj.normalize import normalize_orthographic
from salproj.outcomes import p1_eligible, schwa_final_outcome, token_phone_status
from salproj.tagger import TaggerConfig, tag_alignment

UTT_EXCL_FACTOR = 3  # hypothesis longer than 3 x the reference word count (prereg §9)
CW_CONTRASTS = tuple(dict.fromkeys(("SCHWA_FINAL",) + PHONE_CONTRASTS))
ROLE_CONTRASTS = PHONE_CONTRASTS + (PLACEBO,)
# O3 (prereg §5.7, §12): prediction-free tagger is primary; default PREDICTED_PAIRS is the
# sensitivity run; the delta sweep (prediction-free) is descriptive
TAGGERS = {"free": TaggerConfig(predicted_pairs=frozenset()), "default": TaggerConfig(),
           **{f"free_d{d}": TaggerConfig(predicted_pairs=frozenset(), delta=d)
              for d in (0.25, 0.5, 1.0)}}


@dataclass(frozen=True)
class PassSpec:
    name: str
    system: str = PRIMARY_SYSTEM
    ref: str = "text"  # "text" (primary) | "verbatim" (R6, tags removed)
    nukta: str = "keep"  # nukta mode of err_phone (R7: strip_loan, strip_all)
    fuzzy_cost: str | None = None  # R16: "unit"
    tag: bool = False  # O3 tags (salproj.tagger), descriptive


PASSES: dict[str, PassSpec] = {p.name: p for p in (
    PassSpec("primary", tag=True),
    PassSpec("R6_verbatim", ref="verbatim"),
    PassSpec("R7_strip_loan", nukta="strip_loan"),
    PassSpec("R7_strip_all", nukta="strip_all"),
    PassSpec("R16_fuzzy_unit", fuzzy_cost="unit"),
    PassSpec("R8_mms", system="mms-1b-all"),
    PassSpec("R8_whisper", system="whisper-large-v3"),
    PassSpec("R8_rnnt", system="indicconformer-600m-rnnt"),
)}


def norm_words(s: str, nukta: str = "keep") -> list[str]:
    return normalize_orthographic(s, nukta=nukta, digits="words").text.split()


def placebo_roles(phones: list[str]) -> list[str | None]:
    """PLACEBO_KM: T = k or m, C = every other consonant (prereg §5.6)."""
    tg = {hp.canon(t) for t in PLACEBO_TARGETS}
    return [("T" if p in tg else "C") if p in hp.PHONES and hp.is_consonant(p) else None
            for p in (hp.canon(x) for x in phones)]


def roles_for(phones: list[str], contrast: str, word: str) -> list[str | None]:
    if contrast == PLACEBO:
        return placebo_roles(phones)
    return ph.phone_roles(phones, contrast, word)


def ref_eligibility(word: str) -> tuple[str, object]:
    """First failed reference-token rule of prereg §9 ("" if none) and the G2P result."""
    if not M.DEVANAGARI_WORD.fullmatch(word):
        return "non_devanagari", None
    try:
        g = g2p_word(word, strict=True)
    except G2PError:
        return "g2p_error", None
    if set(g.flags) & M.EXCL_FLAGS:
        return "g2p_flag", g
    if not g.phones:
        return "g2p_error", None
    return "", g


_STD = None


def _std_pairs():
    global _STD
    if _STD is None:
        _STD = M.std_pairs()
    return _STD


def std_excluded(text: str, verbatim: str) -> set[int]:
    """Indices of normalised `text` words excluded as standardisation pairs (prereg §9).

    Both sides ``normalize_orthographic(nukta="strip_all", digits="words")``, aligned with
    the ``align`` defaults; a text token is excluded if its S partner gives a listed pair.
    """
    t = norm_words(text, "strip_all")
    v = norm_words(M.strip_tags(verbatim), "strip_all")
    pairs = _std_pairs()
    al = align(t, v)
    out = set()
    for tok in al.tokens:
        if tok.op == "S" and len(tok.hyp_words) == 1 and \
                (M.nfc(tok.ref_word), M.nfc(tok.hyp_words[0])) in pairs:
            out.add(tok.ref_index)
    return out


def speaking_rate(words: list[str], duration: float) -> float:
    n = sum(hp.is_vowel(p) for w in words for p in safe_g2p(w).phones if p in hp.PHONES)
    return n / duration if duration > 0 else float("nan")


def process_utt(rec: dict, spec: PassSpec) -> tuple[dict, list[dict], list[dict]]:
    """Tables for one decode record (keys of the decode JSONL)."""
    uid = rec["utt_id"]
    if spec.ref == "text":
        ref_raw = rec["ref_text"]
    elif spec.ref == "verbatim":
        ref_raw = M.strip_tags(rec["ref_verbatim"])
    else:
        raise ValueError(spec.ref)
    R = norm_words(ref_raw)
    H = norm_words(rec["hyp"] or "")
    dur = float(rec["duration"])
    u = {"utt_id": uid, "speaker": str(rec["speaker_id"]), "scen": rec["scenario"],
         "duration": dur, "n_ref": len(R), "n_hyp": len(H), "excl": "", "n_ins": 0,
         "rate": speaking_rate(R, dur),
         "nukta_ref": sum(w.count(NUKTA) for w in R), "nukta_hyp": sum(w.count(NUKTA) for w in H)}
    if not H:
        u["excl"] = "empty_hyp"
    elif len(H) > UTT_EXCL_FACTOR * len(R):
        u["excl"] = "long_hyp"
    toks: list[dict] = []
    phones: list[dict] = []
    if u["excl"]:
        for i, w in enumerate(R):
            toks.append({"utt_id": uid, "i": i, "tok": f"{uid}:{i}", "word": w,
                         "excl": "utt_" + u["excl"]})
        return u, toks, phones

    al = align(R, H, max_span=4, cost="feature", nukta=spec.nukta, fuzzy_cost=spec.fuzzy_cost)
    u["n_ins"] = sum(t.err_phone for t in al.insertions)
    std = std_excluded(rec["ref_text"], rec["ref_verbatim"]) if spec.ref == "text" else set()
    if spec.ref == "text":
        eng = M.eng_for_text(rec["ref_text"], rec["ref_normalized"], len(R))
    else:
        eng = [0] * len(R)
    tags = {}
    if spec.tag:
        for name, cfg in TAGGERS.items():
            for tt in tag_alignment(al, cfg):
                if tt.ref_index is not None:
                    tags.setdefault(tt.ref_index, {})["tag_" + name] = tt.primary or ""
                elif name == "free":
                    u["n_ins_" + (tt.primary or "insertion")] = \
                        u.get("n_ins_" + (tt.primary or "insertion"), 0) + 1
    for tok in al.tokens:
        i, w = tok.ref_index, tok.ref_word
        reason, g = ref_eligibility(w)
        if not reason and i in std:
            reason = "std_pair"
        t = {"utt_id": uid, "i": i, "tok": f"{uid}:{i}", "word": w, "op": tok.op,
             "err_phone": tok.err_phone, "err_string": tok.err_string,
             "hyp": " ".join(tok.hyp_words), "hyp_malformed": tok.hyp_malformed,
             "hyp_latin": tok.hyp_latin, "fuzzy": tok.fuzzy[0] if tok.fuzzy else "",
             "excl": reason, "eng": eng[i], "logf": M.logf(w), "p1": False, "s_ok": False,
             **tags.get(i, {})}
        toks.append(t)
        if reason:
            continue
        surf = list(g.phones)
        t["nph"] = len(surf)
        for c in CW_CONTRASTS:
            t["cw_" + c] = ph.c_w(surf, g.flags, c, w)
        srole = ph.token_role(w, surf) or ""
        t["schwa_role"] = srole
        t["p1"] = p1_eligible(tok)
        t["s_ok"] = tok.op == "S" and not tok.hyp_malformed and not tok.hyp_latin
        if not t["s_ok"]:
            continue
        if srole:
            for v in VIEWS:
                t["schwa_y_" + v] = schwa_final_outcome(al, tok, view=v)
        st = {v: token_phone_status(al, tok, view=v) for v in VIEWS}
        pairs = [p for p in tok.phone_pairs if p.ref is not None]
        if len(pairs) != len(surf):
            raise RuntimeError(f"{uid}:{i} phone_pairs do not cover the reference phones")
        pos = ph.positions(len(surf))
        mcl = ph.manner_classes(surf)
        roles = {c: roles_for(surf, c, w) for c in ROLE_CONTRASTS}
        for j, p in enumerate(surf):
            r = {"tok": t["tok"], "j": j, "phone": hp.canon(p), "pos": pos[j],
                 "mclass": mcl[j] or "vowel", "is_vowel": hp.is_vowel(p),
                 "hyp": st["no_single_vowel"][j].hyp, "y_pairs": int(pairs[j].op != "C"),
                 "hyp_pairs": pairs[j].hyp or ""}
            for v in VIEWS:
                r["y_" + v] = st[v][j].y
            for c in ROLE_CONTRASTS:
                r["role_" + c] = roles[c][j] or ""
            phones.append(r)
    return u, toks, phones


def _work(args):
    recs, spec = args
    out = []
    for rec in recs:
        out.append(process_utt(rec, spec))
    return out


def read_decodes(path: Path) -> list[dict]:
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_pass(spec: PassSpec, decodes_dir: Path, out_dir: Path, n_jobs: int = 1,
             chunk: int = 25) -> dict[str, pd.DataFrame]:
    """Run one pass over every utterance and write the three tables."""
    recs = read_decodes(Path(decodes_dir) / f"{spec.system}.jsonl.gz")
    chunks = [(recs[k:k + chunk], spec) for k in range(0, len(recs), chunk)]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            results = [r for part in ex.map(_work, chunks) for r in part]
    else:
        results = [r for c in chunks for r in _work(c)]
    utts = pd.DataFrame([r[0] for r in results])
    toks = pd.DataFrame([t for r in results for t in r[1]])
    phones = pd.DataFrame([p for r in results for p in r[2]])
    tables = {"utts": utts, "tokens": toks, "phones": phones}
    out = Path(out_dir) / spec.name
    out.mkdir(parents=True, exist_ok=True)
    for k, df in tables.items():
        df.to_parquet(out / f"{k}.parquet", index=False)
    (out / "spec.json").write_text(json.dumps(asdict(spec)) + "\n")
    return tables


def load_pass(run_dir: Path, name: str) -> dict[str, pd.DataFrame]:
    d = Path(run_dir) / "passes" / name
    tables = {k: pd.read_parquet(d / f"{k}.parquet") for k in ("utts", "tokens", "phones")}
    for k in ("utts",):
        tables[k]["speaker"] = tables[k]["speaker"].astype(str)
    return tables
