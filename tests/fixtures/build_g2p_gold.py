"""Build the G2P gold set from English Wiktionary Hindi pronunciations.

Usage (from the repository root):

    uv run python tests/fixtures/build_g2p_gold.py --fetch   # refresh raw data (network)
    uv run python tests/fixtures/build_g2p_gold.py           # raw -> TSV only

Inputs
    g2p_gold_candidates.tsv  word list chosen by category, written by hand
                             from general knowledge (no LAHAJA data).
    g2p_gold_raw.jsonl       Wiktionary wikitext templates and their expansion
                             (fetched 2026-10-17; revision id per word).
Output
    g2p_gold.tsv             word, category, split, phones (variants joined by
                             " | "), Wiktionary phonemic IPA, source URL.

Only the phonemic /.../ transcriptions of the first pronunciation template in
the Hindi section are used (phonetic [...] forms and templates labelled
"nonstandard" are ignored). Wiktionary conventions are mapped to project
symbols by ``wiktionary_to_phones``; the mapping is listed in docs/pipeline.md.
Items whose IPA has a symbol outside the inventory are dropped and printed.
The dev/test split is fixed by the SHA-1 of the word (even last hex digit:
dev). Only dev items were inspected while developing salproj.g2p.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from salproj import hindi_phones as hp

API = "https://en.wiktionary.org/w/api.php"
UA = {"User-Agent": "salproj-research/0.1 (course project)"}


def _call(params: dict, post: bool = False) -> dict:
    delay = 10
    while True:
        try:
            data = urllib.parse.urlencode(params).encode()
            if post:
                req = urllib.request.Request(API, data=data, headers=UA)
            else:
                req = urllib.request.Request(API + "?" + data.decode(), headers=UA)
            return json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 600)


def read_candidates(path: Path) -> dict[str, str]:
    seen: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cat, words = line.split("\t")
        for w in words.split():
            seen.setdefault(unicodedata.normalize("NFC", w), cat)
    return seen


def fetch(cands: dict[str, str], out: Path) -> None:
    words = list(cands)
    recs: dict[str, dict] = {}
    for i in range(0, len(words), 50):
        batch = words[i : i + 50]
        d = _call(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content|ids",
                "rvslots": "main",
                "titles": "|".join(batch),
                "format": "json",
                "formatversion": "2",
            }
        )
        norm = {n["to"]: n["from"] for n in d["query"].get("normalized", [])}
        for p in d["query"]["pages"]:
            w = norm.get(p["title"], p["title"])
            rec = {"word": w, "category": cands.get(w, "?")}
            if p.get("missing"):
                rec["error"] = "missing"
                recs[w] = rec
                continue
            rev = p["revisions"][0]
            c = rev["slots"]["main"]["content"]
            rec["revid"] = rev["revid"]
            m = re.search(r"^==Hindi==\s*$", c, re.MULTILINE)
            if not m:
                rec["error"] = "no_hindi"
                recs[w] = rec
                continue
            sec = c[m.end() :]
            m2 = re.search(r"^==[^=].*==\s*$", sec, re.MULTILINE)
            sec = sec[: m2.start()] if m2 else sec
            tmpls = re.findall(r"\{\{(hi-IPA[^}]*|IPA\|hi\|[^}]*)\}\}", sec)
            rec["templates"] = tmpls
            if not tmpls:
                rec["error"] = "no_ipa"
            recs[w] = rec
        time.sleep(2)
    todo = [w for w, r in recs.items() if r.get("templates")]
    for i in range(0, len(todo), 20):
        batch = todo[i : i + 20]
        parts = []
        for w in batch:
            ts = ["{{" + (t + "|" + w if t == "hi-IPA" else t) + "}}" for t in recs[w]["templates"]]
            parts.append(f"@@{w}@@ " + " ".join(ts))
        d = _call(
            {
                "action": "expandtemplates",
                "text": "\n".join(parts),
                "prop": "wikitext",
                "format": "json",
                "formatversion": "2",
            },
            post=True,
        )
        segs = re.split(r"@@([^@]+)@@", d["expandtemplates"]["wikitext"])
        for j in range(1, len(segs), 2):
            txt = html.unescape(re.sub(r"<[^>]+>", "", segs[j + 1]))
            recs[segs[j]]["expanded"] = re.sub(r"\s+", " ", txt).strip()
        time.sleep(2)
    with out.open("w", encoding="utf-8") as f:
        for w in words:
            rec = recs.get(w, {"word": w, "error": "not_returned"})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def phonemic_forms(expanded: str) -> list[str]:
    """Phonemic /.../ forms of the first template output."""
    first = expanded.split("[[Category:")[0]
    if "nonstandard" in first.split("IPA")[0]:
        return []
    return re.findall(r"/([^/\s,]+)/", first)


_SORTED_SYMBOLS = sorted(hp.PHONES, key=len, reverse=True)


def tokenize(ipa: str) -> list[str]:
    out, i = [], 0
    while i < len(ipa):
        for s in _SORTED_SYMBOLS:
            if ipa.startswith(s, i):
                out.append(s)
                i += len(s)
                break
        else:
            raise ValueError(f"symbol outside inventory at {ipa[i:]!r} in {ipa!r}")
    return out


def wiktionary_to_phones(ipa: str) -> list[list[str]]:
    """Map one Wiktionary phonemic form to project phones (1 or 2 variants).

    Mapping: NFD; drop . ˈ ˌ and the tie bar (U+0361); ɑ -> a; ɾ -> r;
    g -> ɡ; æ (loan ै) -> ɛː; geminate affricates written t̪.t͡ʃ / d̪.d͡ʒ ->
    tʃ tʃ / dʒ dʒ; ʂ -> ʃ (ष, Wiktionary phonetic [ʃ]); ज्ञ written /d͡ʒɲ/ -> ɡ j (Wiktionary's own phonetic form
    is [ɡj]); optional material ᵊ or (x) -> variants with and without.
    """
    s = unicodedata.normalize("NFD", ipa)
    s = s.replace(chr(0x0361), "")  # tie bar
    s = re.sub(r"[.ˈˌ‿ ]", "", s)
    s = s.replace("ɑ", "a").replace("ɾ", "r").replace("g", "ɡ").replace("æ", "ɛː")
    s = s.replace("t̪tʃ", "tʃtʃ").replace("d̪dʒ", "dʒdʒ")
    s = s.replace("ʂ", "ʃ")  # ष: standard Hindi [ʃ]; Wiktionary's phonetic form is [ʃ]
    s = s.replace("dʒɲ", "ɡj")  # ज्ञ: Wiktionary phonetic form and Hindi usage are [ɡj]
    s = s.replace("ᵊ", "(ə)")
    forms = [""]
    for opt, plain in re.findall(r"\(([^)]*)\)|([^(]+)", s):
        if opt:
            forms = [f + opt for f in forms] + forms
        else:
            forms = [f + plain for f in forms]
    out: list[list[str]] = []
    for f in forms:
        t = tokenize(unicodedata.normalize("NFD", f))
        if t not in out:
            out.append(t)
    return out


def split_of(word: str) -> str:
    return "dev" if int(hashlib.sha1(word.encode()).hexdigest()[-1], 16) % 2 == 0 else "test"


def build(raw: Path, out: Path) -> None:
    rows, dropped = [], []
    for line in raw.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("error") or not r.get("expanded"):
            continue
        forms = phonemic_forms(r["expanded"])
        variants: list[list[str]] = []
        try:
            for f in forms:
                for v in wiktionary_to_phones(f):
                    if v not in variants:
                        variants.append(v)
        except ValueError as e:
            dropped.append((r["word"], str(e)))
            continue
        if not variants:
            dropped.append((r["word"], "no phonemic form"))
            continue
        url = "https://en.wiktionary.org/w/index.php?" + urllib.parse.urlencode(
            {"title": r["word"], "oldid": r["revid"]}
        )
        rows.append(
            [
                r["word"],
                r["category"],
                split_of(r["word"]),
                " | ".join(" ".join(v) for v in variants),
                " ".join("/" + f + "/" for f in forms),
                url,
            ]
        )
    with out.open("w", encoding="utf-8") as f:
        f.write("# G2P gold set. Source: English Wiktionary (Hindi section, phonemic IPA),\n")
        f.write("# fetched 2026-10-17; revision id in each URL. Built by build_g2p_gold.py.\n")
        f.write("word\tcategory\tsplit\tphones\twiktionary_ipa\tsource\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    print(f"wrote {len(rows)} items to {out}")
    for w, why in dropped:
        print("dropped", w, why)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    raw = HERE / "g2p_gold_raw.jsonl"
    if args.fetch:
        fetch(read_candidates(HERE / "g2p_gold_candidates.tsv"), raw)
    build(raw, HERE / "g2p_gold.tsv")


if __name__ == "__main__":
    main()
