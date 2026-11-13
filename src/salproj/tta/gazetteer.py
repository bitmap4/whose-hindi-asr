"""Entity gazetteer for entity biasing (proposal O5) and the entity error rate, from Wikidata Hindi labels.

Categories: Indian states and union territories, districts, tehsils, cities and towns, rivers, banks and
other financial institutions, political parties, government programmes, and people with Indian
citizenship in eight common occupations (their names give first names and surnames). Only items with a
Hindi (`hi`) label are kept. No LAHAJA text is used to build it.

Items come from the Wikidata action API (CirrusSearch `haswbstatement`, at most 10,000 items per query)
and labels from `wbgetentities`. The SPARQL service was rate-limited to one request per minute on
2026-12-03, so it is not used.

  python -m salproj.tta.gazetteer --out results/tta/gazetteer.tsv.gz      # needs internet
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.parse
import urllib.request

API = "https://www.wikidata.org/w/api.php"
AGENT = "salproj-research/0.1 (academic speech project; python urllib)"
IN = "haswbstatement:P17=Q668"
CIT = "haswbstatement:P27=Q668"
QUERIES: dict[str, list[str]] = {
    "state": ["haswbstatement:P31=Q131541", "haswbstatement:P31=Q467745"],
    "district": ["haswbstatement:P31=Q1149652"],
    "tehsil": ["haswbstatement:P31=Q817477"],
    "city": [f"haswbstatement:P31={c} {IN}" for c in ("Q515", "Q3957", "Q1549591", "Q200250")],
    "river": [f"haswbstatement:P31=Q4022 {IN}"],
    "bank": [f"haswbstatement:P31={c} {IN}" for c in ("Q22687", "Q837171", "Q848507")],
    "party": [f"haswbstatement:P31=Q7278 {IN}"],
    "programme": [f"haswbstatement:P31={c} {IN}" for c in ("Q22222786", "Q1125595")],
    # politician, actor, cricketer, singer, writer, journalist, film director, musician
    "person": [f"haswbstatement:P106={c} {CIT}" for c in ("Q82955", "Q33999", "Q12299841", "Q177220",
                                                          "Q36180", "Q1930187", "Q2526255", "Q639669")],
}


def get(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "maxlag": 5})
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.load(r)
            if "error" in d and d["error"].get("code") == "maxlag":
                raise RuntimeError("maxlag")
            return d
        except Exception as e:  # noqa: BLE001 (retry any network error, then fail)
            if attempt == 5:
                raise
            print(f"  retry after {e}", flush=True)
            time.sleep(15 * (attempt + 1))
    return {}


def search(q: str) -> list[str]:
    out, off = [], 0
    while off < 10000:
        d = get({"action": "query", "list": "search", "srsearch": q, "srnamespace": 0, "srlimit": 500,
                 "sroffset": off, "srinfo": "totalhits", "srprop": ""})
        hits = d.get("query", {}).get("search", [])
        out += [h["title"] for h in hits]
        if "continue" not in d or not hits:
            break
        off = d["continue"]["sroffset"]
        time.sleep(0.5)
    return out


def labels(qids: list[str]) -> dict[str, str]:
    out = {}
    for i in range(0, len(qids), 50):
        d = get({"action": "wbgetentities", "ids": "|".join(qids[i:i + 50]), "props": "labels",
                 "languages": "hi"})
        for q, e in d.get("entities", {}).items():
            lab = e.get("labels", {}).get("hi", {}).get("value")
            if lab:
                out[q] = lab
        time.sleep(0.3)
    return out


def main() -> None:
    from salproj import data

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tta/gazetteer.tsv.gz")
    a = ap.parse_args()
    rows, counts = set(), {}
    for cat, qs in QUERIES.items():
        qids = sorted({q for s in qs for q in search(s)})
        lab = labels(qids)
        rows |= {(cat, q, v.strip()) for q, v in lab.items()}
        counts[cat] = {"items": len(qids), "with_hi_label": len(lab)}
        print(f"{cat}: {len(qids)} items, {len(lab)} with a Hindi label", flush=True)
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        f.write("category\tqid\tlabel\n")
        for r in sorted(rows):
            f.write("\t".join(r) + "\n")
    data.write_meta(a.out, step="gazetteer", source="Wikidata action API, Hindi labels",
                    retrieved_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), counts=counts,
                    queries=QUERIES)


if __name__ == "__main__":
    main()
