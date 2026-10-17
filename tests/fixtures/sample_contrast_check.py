"""Draw the R1 hand-check sample and fetch a non-Wiktionary reference.

Sample: 6 gold words per confirmatory contrast (10 contrasts; F has only 5
headwords) with C_w = 1 under salproj.phonology.c_w, drawn in random order
(random.Random(20261018)) from tests/fixtures/g2p_gold.tsv. Words that are not
McGregor headwords (mostly inflected forms) are skipped and the next word is
drawn; a word is used once. Reference: McGregor, The Oxford Hindi-English
Dictionary (1993), DSAL web edition. McGregor's own romanisation of the
headword (it omits silent inherent vowels, e.g. samajhnā) is recorded
verbatim with the page in g2p_contrast_check_raw.tsv (not committed). The
committed g2p_contrast_check.tsv adds the hand-judged agree/note columns.

    uv run python tests/fixtures/sample_contrast_check.py   # network
"""

from __future__ import annotations

import html
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from salproj.g2p import g2p_word, load_gold
from salproj.phonology import c_w

CONTRASTS = ["DENT_RETRO", "BREATHY", "SIB", "AFFRIC", "Z", "F", "FLAP", "VLEN", "NASAL", "SCHWA"]
URL = "https://dsal.uchicago.edu/cgi-bin/app/mcgregor_query.py?"


_PRECOMPOSED = {
    "क\u093c": "\u0958", "ख\u093c": "\u0959", "ग\u093c": "\u095a", "ज\u093c": "\u095b",
    "ड\u093c": "\u095c", "ढ\u093c": "\u095d", "फ\u093c": "\u095e", "य\u093c": "\u095f",
}  # fmt: skip


def mcgregor(word: str) -> str | None:
    """McGregor's own romanisation of the headword (after the page number), or None."""
    qs = word
    for k, v in _PRECOMPOSED.items():
        qs = qs.replace(k, v)  # the DSAL index uses precomposed nukta letters
    q = urllib.parse.urlencode({"qs": qs, "searchhws": "yes", "matchtype": "exact"})
    req = urllib.request.Request(URL + q, headers={"User-Agent": "salproj-research/0.1"})
    t = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
    txt = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))
    m = re.search(r"1\)\s*\S+\s+\S+\s*\(\s*p\.\s*(\d+)\s*\)\s*(?:\d+\s+)?\S+\s+([^\s\[,]+)", txt)
    return f"{m.group(2)} (p. {m.group(1)})" if m else None


def main() -> None:
    rows = load_gold(str(HERE / "g2p_gold.tsv"))
    rng = random.Random(20261018)
    used: set[str] = set()
    skipped: list[tuple[str, str]] = []
    out = []
    for c in CONTRASTS:
        pool = []
        for r in rows:
            g = g2p_word(r["word"])
            if r["word"] not in used and c_w(g.phones, g.flags, c) == 1:
                pool.append(r)
        rng.shuffle(pool)
        n = 0
        for r in pool:  # draw in random order; skip words that are not McGregor headwords
            if n == 6:
                break
            ref = mcgregor(r["word"])
            time.sleep(1.0)
            if ref is None:
                skipped.append((c, r["word"]))
                continue
            used.add(r["word"])
            g = g2p_word(r["word"])
            out.append([c, r["word"], " ".join(g.phones), r["phones"], ref])
            n += 1
    print("not McGregor headwords (skipped):", skipped)
    with (HERE / "g2p_contrast_check_raw.tsv").open("w", encoding="utf-8") as f:
        f.write("contrast\tword\tg2p\twiktionary_gold\tmcgregor\n")
        for row in out:
            f.write("\t".join(row) + "\n")
    print(f"wrote {len(out)} rows")


if __name__ == "__main__":
    main()
