"""Command line: ``python -m salproj.analysis <command>``.

Every command that reads decodes or tables derived from them first verifies the
decode lock (``verify_decode_lock``) and stops on any mismatch. With the
registered lock (``prereg/decode_lock.csv``) it also requires the git tag
``prereg-v1-decodes``. A run on simulated decodes passes ``--lock`` and
``--decodes-dir`` of the simulation and is marked ``simulated`` everywhere.

Commands
--------
verify       check the lock only
simulate     write simulated decodes and their lock (validation only)
extract      one alignment pass -> <run>/passes/<pass>/
build        row tables, jobs.jsonl, rows_summary.csv, exclusions.csv, H2 tables
collect      decisions and result tables -> --out (default results/analysis)
descriptives O3 shares, confusions, s -> x, nukta check
h3-export | h3-kappa | h3-resolve | h3-tables   (prereg §8, up to the annotation)
listen-sample | listen-clips | listen-kappa      (O4 listening study, docs/listening_protocol.md)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from salproj.analysis import SEED, SYSTEMS
from salproj.analysis import provenance as P


def _lock_args(ap):
    ap.add_argument("--decodes-dir", type=Path, default=P.DEFAULT_DECODES)
    ap.add_argument("--lock", type=Path, default=P.DEFAULT_LOCK)


def check(args) -> dict:
    """The first action of every entry point over decodes."""
    sums = P.verify_decode_lock(args.decodes_dir, args.lock)
    simulated = Path(args.lock).resolve() != P.DEFAULT_LOCK.resolve()
    if not simulated:
        tags = P.git_info().get("tags", {})
        if P.DECODE_TAG not in tags:
            raise P.LockError(f"git tag {P.DECODE_TAG} not found: the lead tags the lock commit "
                              "before any analysis reads decodes (prereg §1)")
    else:
        lock_text = Path(args.lock).read_text(encoding="utf-8")
        if "SIMULATED" not in lock_text:
            raise P.LockError(f"{args.lock} is not the registered lock and is not marked "
                              "SIMULATED; refusing to run")
    print(f"decode lock OK ({len(sums)} files){' [SIMULATED]' if simulated else ''}",
          file=sys.stderr)
    return {"decode_sha256": sums, "simulated": simulated, "lock": str(args.lock)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m salproj.analysis", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("verify")
    _lock_args(a)

    a = sub.add_parser("simulate")
    a.add_argument("--refs", type=Path, default=P.ROOT / "data/derived/lahaja_refs.parquet")
    a.add_argument("--scenario", choices=("null", "planted"), required=True)
    a.add_argument("--seed", type=int, default=SEED)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    a.add_argument("--limit", type=int, default=None)

    a = sub.add_parser("extract")
    _lock_args(a)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--pass", dest="pass_name", required=True)
    a.add_argument("--jobs", type=int, default=1)

    a = sub.add_parser("build")
    _lock_args(a)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--no-robustness", action="store_true")
    a.add_argument("--no-exploratory", action="store_true")
    a.add_argument("--minimal", action="store_true",
                   help="validation replicates: confirmatory P1 + permutation, H2")

    a = sub.add_parser("collect")
    _lock_args(a)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--out", type=Path, default=P.ROOT / "results" / "analysis")

    a = sub.add_parser("descriptives")
    _lock_args(a)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--out", type=Path, default=P.ROOT / "results" / "analysis")

    a = sub.add_parser("h3-export")
    a.add_argument("--items", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--annotators", nargs="+", default=["A", "B"])

    a = sub.add_parser("h3-kappa")
    a.add_argument("--items", type=Path, required=True)
    a.add_argument("--a", type=Path, required=True)
    a.add_argument("--b", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)

    a = sub.add_parser("h3-resolve")
    a.add_argument("--items", type=Path, required=True)
    a.add_argument("--a", type=Path, required=True)
    a.add_argument("--b", type=Path, required=True)
    a.add_argument("--resolved", type=Path, default=None)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--pilot", action="store_true", help="also write the form-drop list")

    a = sub.add_parser("h3-tables")
    _lock_args(a)
    a.add_argument("--labels", type=Path, required=True, help="final labels (h3-resolve)")
    a.add_argument("--key", type=Path, required=True)
    a.add_argument("--drop-forms", type=Path, default=None)
    a.add_argument("--refs", type=Path, default=P.ROOT / "data/derived/lahaja_refs.parquet")
    a.add_argument("--out", type=Path, required=True)

    a = sub.add_parser("listen-sample")
    _lock_args(a)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--n", type=int, default=300)
    a.add_argument("--n-fillers", type=int, default=30)
    a.add_argument("--listeners", nargs="+", default=["A", "B"])
    a.add_argument("--protocol-approved", action="store_true",
                   help="required with the registered decodes: the lead approved the protocol")

    a = sub.add_parser("listen-clips")
    a.add_argument("--key", type=Path, required=True)
    a.add_argument("--timings", type=Path, required=True)
    a.add_argument("--parquet-dir", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)

    a = sub.add_parser("listen-kappa")
    a.add_argument("--key", type=Path, required=True)
    a.add_argument("--items", type=Path, required=True)
    a.add_argument("--a", type=Path, required=True)
    a.add_argument("--b", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)

    args = ap.parse_args(argv)

    if args.cmd == "verify":
        print(json.dumps(check(args), indent=2))
    elif args.cmd == "simulate":
        from salproj.analysis.simulate import simulate

        lp = simulate(args.refs, args.out, args.scenario, args.seed, tuple(args.systems),
                      args.limit)
        print(f"wrote simulated decodes and {lp}")
    elif args.cmd == "extract":
        prov = check(args)
        from salproj.analysis.extract import PASSES, run_pass

        spec = PASSES[args.pass_name]
        t = run_pass(spec, args.decodes_dir, args.run_dir / "passes", n_jobs=args.jobs)
        P.write_json(args.run_dir / "passes" / spec.name / "provenance.json",
                     {"pass": spec.name, "n": {k: len(v) for k, v in t.items()}}, **prov)
        print(f"pass {spec.name}: " + ", ".join(f"{k} {len(v)}" for k, v in t.items()))
    elif args.cmd == "build":
        prov = check(args)
        from salproj.analysis.build import build_all

        n = build_all(args.run_dir, robustness=not args.no_robustness,
                      exploratory=not args.no_exploratory, minimal=args.minimal,
                      extra_meta=prov)
        print(f"{n} jobs in {args.run_dir / 'jobs.jsonl'}")
    elif args.cmd == "collect":
        prov = check(args)
        from salproj.analysis.collect import collect

        d = collect(args.run_dir, args.out, simulated=prov["simulated"], extra_prov=prov)
        print(json.dumps({"gate": d["gate"], "h1": d["h1_omnibus"]}, indent=2, default=str))
    elif args.cmd == "descriptives":
        prov = check(args)
        from salproj.analysis.descriptives import write_descriptives

        write_descriptives(args.run_dir, args.out, prov)
    elif args.cmd == "h3-export":
        from salproj.analysis.h3 import export

        for p in export(args.items, args.out, tuple(args.annotators)):
            print(p)
    elif args.cmd in ("h3-kappa", "h3-resolve"):
        from salproj.analysis import h3

        items = pd.read_csv(args.items, dtype=str).item
        la, lb = h3.read_labels(args.a, items), h3.read_labels(args.b, items)
        args.out.mkdir(parents=True, exist_ok=True)
        if args.cmd == "h3-kappa":
            rep = h3.kappa_report(la, lb)
            P.write_json(args.out / "kappa.json", rep)
            h3.disagreements(la, lb, args.items).to_csv(args.out / "disagreements.csv",
                                                       index=False)
            print(json.dumps({k: v for k, v in rep.items() if k != "confusion"}, indent=2))
        else:
            final = h3.resolve(la, lb, args.resolved)
            final.to_csv(args.out / "final_labels.csv", index_label="item")
            if args.pilot:
                h3.pilot_drop_forms(final, args.items).to_csv(args.out / "pilot_form_drop.csv",
                                                             index=False)
            print(final.value_counts().to_string())
    elif args.cmd == "h3-tables":
        prov = check(args)
        from salproj.analysis import h3

        final = pd.read_csv(args.labels, dtype=str).set_index("item").label
        drop = ()
        if args.drop_forms:
            d = pd.read_csv(args.drop_forms)
            drop = tuple(d.loc[d["drop"].astype(bool), "form"])
        a3 = h3.h3a_rows(final, args.key, drop)
        b3 = h3.h3b_rows(a3, pd.read_parquet(args.refs), args.decodes_dir)
        args.out.mkdir(parents=True, exist_ok=True)
        a3.to_parquet(args.out / "h3a_rows.parquet", index=False)
        b3.to_parquet(args.out / "h3b_rows.parquet", index=False)
        P.write_json(args.out / "h3_tables.json",
                     {"n_h3a": len(a3), "n_h3b": len(b3), "dropped_forms": list(drop)}, **prov)

    elif args.cmd == "listen-sample":
        prov = check(args)
        if not prov["simulated"] and not args.protocol_approved:
            raise SystemExit("listening sample on the registered decodes needs "
                             "--protocol-approved (lead approval of docs/listening_protocol.md)")
        from salproj.analysis import PRIMARY_SYSTEM
        from salproj.analysis import listening as Ls

        key = Ls.sample(args.run_dir, args.n, args.n_fillers)
        key = Ls.add_verbatim_index(key, args.decodes_dir, PRIMARY_SYSTEM)
        items = Ls.blind_items(key)
        args.out.mkdir(parents=True, exist_ok=True)
        P.write_csv(key, args.out / "listening_key.csv", **prov)
        items.to_csv(args.out / "listening_items.csv", index=False)
        key[["utt_id"]].drop_duplicates().to_csv(args.out / "listening_utts.csv", index=False)
        Ls.label_sheets(items, args.out / "sheets", tuple(args.listeners))
        summ = key.groupby(["stratum"]).agg(n=("item", "size"), quota=("quota", "first"),
                                            n_l1=("l1", "nunique")).reset_index()
        P.write_csv(summ, args.out / "listening_strata.csv", **prov)
        print(summ.to_string())
    elif args.cmd == "listen-clips":
        from salproj import data
        from salproj.analysis import listening as Ls

        key = pd.read_csv(args.key, dtype={"speaker": str})
        tim = pd.read_csv(args.timings)
        audio = {u: (w, data.SAMPLE_RATE) for u, w in
                 data.iter_audio(args.parquet_dir, set(key.utt_id))}
        log = Ls.export_clips(key, tim, audio, args.out)
        log.to_csv(Path(args.out) / "clips_log.csv", index=False)
        print(f"{len(log)} items, {int(log.context_clip.sum())} context clips")
    elif args.cmd == "listen-kappa":
        from salproj.analysis import listening as Ls

        key = pd.read_csv(args.key, dtype={"speaker": str})
        items = pd.read_csv(args.items, dtype=str, keep_default_na=False)
        ra, rb = Ls.read_answers(args.a, items), Ls.read_answers(args.b, items)
        rep = Ls.kappa_report(ra, rb, key)
        P.write_json(args.out, rep)
        print(json.dumps({k: v for k, v in rep.items() if not k.startswith("confusion")},
                         indent=2))


if __name__ == "__main__":
    main()
