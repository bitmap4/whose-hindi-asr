"""Word frequencies for log f_w (prereg §5.1) from the Hindi Wikipedia dump hiwiki-20261001.

Extractor (fixed): stream `pages-articles.xml.bz2`; keep pages in namespace 0 that are not
redirects; in the wikitext remove <ref>…</ref>, HTML comments and tags, {{templates}} (innermost
first, repeated), tables ({| … |}), [[File:/Image:/चित्र:…]] links; [[a|b]] -> b, [[a]] -> a;
then take maximal runs of Devanagari letters and signs (U+0900–U+0963, U+0966–U+097F; the dandas
U+0964/U+0965 split runs). Each distinct raw token is normalised once with
`normalize_orthographic(nukta="keep", digits="words")` (the prereg normaliser) and its count is
added to every resulting word.

Output: prereg/word_freq.csv with one row per normalised LAHAJA `text` type (eligible or not):
word, count (0 if absent), logf = log(1 + count). Header records the dump, its sha1 and sha256.

Usage (Ada): python word_freq.py <dump.xml.bz2> <lahaja_refs.parquet> <out.csv>
"""

from __future__ import annotations

import bz2
import collections
import datetime as dt
import hashlib
import math
import os
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj.normalize import normalize_orthographic

DUMP_SHA1 = "eb8929c38f0791f87a93c6d65919226b3068a0da"
DEV = re.compile(r"[ऀ-ॣ०-ॿ]+")
REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL)
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
TAG = re.compile(r"<[^>]+>")
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
TABLE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
FILELINK = re.compile(r"\[\[(?:File|Image|चित्र|फ़ाइल|फाइल):[^\]]*\]\]", re.IGNORECASE)
LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")


def clean(text: str) -> str:
    text = COMMENT.sub(" ", text)
    text = REF.sub(" ", text)
    for _ in range(5):
        new = TEMPLATE.sub(" ", text)
        if new == text:
            break
        text = new
    text = TABLE.sub(" ", text)
    text = FILELINK.sub(" ", text)
    text = LINK.sub(r"\1", text)
    return TAG.sub(" ", text)


def file_hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    dump, refs_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    sha1 = file_hash(dump, "sha1")
    if sha1 != DUMP_SHA1:
        raise SystemExit(f"dump sha1 {sha1} != published {DUMP_SHA1}")
    sha256 = file_hash(dump, "sha256")
    raw: collections.Counter = collections.Counter()
    n_pages = 0
    with bz2.open(dump, "rb") as f:
        ns = page_text = redirect = None
        for _ev, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "ns":
                ns = el.text
            elif tag == "redirect":
                redirect = True
            elif tag == "text":
                page_text = el.text or ""
            elif tag == "page":
                if ns == "0" and not redirect:
                    n_pages += 1
                    raw.update(unicodedata.normalize("NFC", t)
                               for t in DEV.findall(clean(page_text or "")))
                ns = page_text = redirect = None
                el.clear()
    norm: collections.Counter = collections.Counter()
    for tok, c in raw.items():
        for w in normalize_orthographic(tok, nukta="keep", digits="words").text.split():
            norm[w] += c
    refs = pd.read_parquet(refs_path, columns=["text"])
    types = sorted({w for t in refs.text
                    for w in normalize_orthographic(t, nukta="keep", digits="words").text.split()})
    rows = [{"word": w, "count": norm.get(w, 0), "logf": round(math.log1p(norm.get(w, 0)), 6)}
            for w in types]
    sha = os.environ.get("W2_GIT_SHA") or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    with open(out, "w", newline="") as fh:
        fh.write(f"# generated_by=scripts/phonology/word_freq.py git_sha={sha} "
                 f"date={dt.date.today().isoformat()} seed=none\n")
        fh.write(f"# dump={dump.name} sha1={sha1} sha256={sha256} pages_ns0={n_pages} "
                 f"raw_tokens={sum(raw.values())} raw_types={len(raw)} "
                 f"normalised_types={len(norm)}\n")
        fh.write("# rows: every normalised LAHAJA `text` type; count = Wikipedia tokens equal to it "
                 "after the same normalisation; logf = log(1 + count)\n")
        pd.DataFrame(rows).to_csv(fh, index=False)
    print(f"wrote {out}: {len(rows)} types; pages {n_pages}; zero-count types "
          f"{sum(r['count'] == 0 for r in rows)}")


if __name__ == "__main__":
    main()
