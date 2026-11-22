"""Hindi Wikipedia sentences for the decoding language model.

Uses the dump and wikitext cleaner of scripts/phonology/word_freq.py. A sentence is a span between
dandas, full stops, question or exclamation marks, or line breaks; its words are the maximal
Devanagari runs, NFC, unnormalised (the form the ASR systems write). Sentences with fewer than three
words are dropped. No LAHAJA or IndicVoices text is used.

Output: <out_dir>/sentences.txt (one sentence per line) and <out_dir>/unigrams.tsv (word, count).
Usage (Ada): python wiki_sentences.py <dump.xml.bz2> <out_dir>
"""

from __future__ import annotations

import bz2
import collections
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phonology"))

from word_freq import DEV, DUMP_SHA1, clean, file_hash

SENT = re.compile(r"[।॥.?!\n]+")


def main() -> None:
    dump, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    if file_hash(dump, "sha1") != DUMP_SHA1:
        raise SystemExit("dump sha1 differs from the published value")
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: collections.Counter = collections.Counter()
    n_sent = 0
    with bz2.open(dump, "rb") as f, open(out_dir / "sentences.txt", "w", encoding="utf-8") as out:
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
                    for span in SENT.split(clean(page_text or "")):
                        words = [unicodedata.normalize("NFC", w) for w in DEV.findall(span)]
                        if len(words) >= 3:
                            out.write(" ".join(words) + "\n")
                            counts.update(words)
                            n_sent += 1
                ns = page_text = redirect = None
                el.clear()
    with open(out_dir / "unigrams.tsv", "w", encoding="utf-8") as fh:
        fh.writelines(f"{w}\t{c}\n" for w, c in counts.most_common())
    print(f"{n_sent} sentences, {sum(counts.values())} tokens, {len(counts)} types")


if __name__ == "__main__":
    main()
