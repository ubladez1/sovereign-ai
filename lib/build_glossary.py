#!/usr/bin/env python3
"""CLI for the local glossary engine: clean an existing glossary or build a new one."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Engine lives next to this script (and is also copied into Open WebUI's data dir).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import glossary_engine as ge
import sovereign_paths as sp

WORK = sp.SOVEREIGN_ROOT / "_work"
DEFAULT_OUT = sp.SOVEREIGN_ROOT / "Glossaries"


def cmd_clean(args: argparse.Namespace) -> int:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ge.set_logger(ge.Logger(work / "cleanup.log"))
    ge.STARTED = __import__("time").time()
    src_md = Path(args.input)
    src_txt = Path(args.txt) if getattr(args, "txt", None) else src_md.with_suffix(".txt")
    if not src_md.exists():
        raise SystemExit(f"Glossary not found: {src_md}")

    backup_dir = work / "backup_before_cleanup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    bak_md = backup_dir / src_md.name
    bak_txt = backup_dir / src_txt.name
    shutil.copy2(src_md, bak_md)
    if src_txt.exists():
        shutil.copy2(src_txt, bak_txt)
    # Also keep a .bak beside the original
    shutil.copy2(src_md, src_md.with_suffix(src_md.suffix + ".bak"))
    if src_txt.exists():
        shutil.copy2(src_txt, src_txt.with_suffix(src_txt.suffix + ".bak"))
    ge.log(f"Backed up original glossary to {bak_md} and {src_md}.bak")

    items = ge.parse_glossary_markdown(src_md.read_text(encoding="utf-8"))
    ge.log(f"Loaded {len(items)} terms from {src_md}")

    chunks = []
    chunks_path = work / "chunks.json"
    if chunks_path.exists():
        chunks = ge.read_json(chunks_path)
        ge.log(f"Loaded {len(chunks)} saved chunks for enrichment")
    summary = ""
    summary_path = work / "pass1" / "global_summary.txt"
    if summary_path.exists():
        summary = summary_path.read_text(encoding="utf-8")

    ge.check_ollama([ge.MODEL_MAIN])
    clean_work = work / "cleanup"
    if clean_work.exists():
        # Keep resume for enrich files if this is a rerun; start fresh if asked
        if getattr(args, "fresh", False):
            shutil.rmtree(clean_work)
    clean_work.mkdir(parents=True, exist_ok=True)

    final, report = ge.clean_glossary(
        items,
        chunks=chunks,
        summary=summary,
        work=clean_work,
        parallel=args.parallel,
        enrich=not args.no_enrich,
    )
    meta = {}
    meta_path = work / "extract_meta.json"
    if meta_path.exists():
        meta = ge.read_json(meta_path)
    title = args.title or f"Glossary of {src_md.stem}"
    source_name = args.source_name or src_md.name
    ge.write_glossary_files(final, meta, src_md, src_txt if src_txt else src_md.with_suffix(".txt"), title, source_name)
    ge.write_json(clean_work / "cleanup_report.json", report)
    ge.log(
        f"CLEANUP DONE. {report['before']} -> {report['after']} terms. "
        f"Removed: {', '.join(report['removed']) or '(none)'}. "
        f"Variant groups: {len(report['merges'])}."
    )
    for m in report["merges"]:
        ge.log(f"  merge: {m}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ge.set_logger(ge.Logger(work / "build.log"))
    ge.STARTED = __import__("time").time()
    src = Path(args.input)
    text, meta = ge.extract_from_path(src)
    ge.check_ollama([ge.MODEL_FAST, ge.MODEL_MAIN])
    stem = src.stem
    out_dir = Path(args.out_dir)
    result = ge.run_glossary(
        text,
        meta,
        work=work,
        out_md=out_dir / f"{stem}_glossary.md",
        out_txt=out_dir / f"{stem}_glossary.txt",
        source_name=src.name,
        title=args.title or f"Glossary of {stem}",
        parallel=args.parallel,
    )
    ge.log(f"BUILD DONE. Terms: {len(result['terms'])}. Output: {result['paths']['md']}")
    return 0



def cmd_check(args: argparse.Namespace) -> int:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ge.set_logger(ge.Logger(work / "check.log"))
    ge.STARTED = __import__("time").time()
    book_path = Path(args.book)
    ref_path = Path(args.reference)
    book_text, book_meta = ge.extract_from_path(book_path)
    ref_text, _ref_meta = ge.extract_from_path(ref_path)
    ge.check_ollama([ge.MODEL_MAIN])
    stem = ref_path.stem
    out_dir = Path(args.out_dir)
    result = ge.run_check(
        book_text,
        book_meta,
        book_path.name,
        ref_text,
        ref_path.name,
        work=work,
        out_md=out_dir / f"{stem}_check.md",
        parallel=args.parallel,
    )
    ge.log(f"CHECK DONE. Output: {result['paths']['md']}")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ge.set_logger(ge.Logger(work / "summary.log"))
    ge.STARTED = __import__("time").time()
    src = Path(args.input)
    text, meta = ge.extract_from_path(src)
    ge.check_ollama([ge.MODEL_FAST, ge.MODEL_MAIN])
    stem = src.stem
    out_dir = Path(args.out_dir)
    result = ge.run_summary(
        text,
        meta,
        work=work,
        out_md=out_dir / f"{stem}_summary.md",
        source_name=src.name,
        title=args.title or f"Summary of {stem}",
        parallel=args.parallel,
    )
    ge.log(f"SUMMARY DONE. Output: {result['paths']['md']}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("clean", help="Clean and enrich an existing glossary")
    c.add_argument("--input", required=True)
    c.add_argument("--txt", default="")
    c.add_argument("--title", default="")
    c.add_argument("--source-name", default="")
    c.add_argument("--work", default=str(WORK))
    c.add_argument("--parallel", type=int, default=1)
    c.add_argument("--no-enrich", action="store_true")
    c.add_argument("--fresh", action="store_true")
    c.set_defaults(func=cmd_clean)

    b = sub.add_parser("build", help="Build a glossary from a document")
    b.add_argument("--input", required=True)
    b.add_argument("--work", default=str(WORK))
    b.add_argument("--out-dir", default=str(DEFAULT_OUT))
    b.add_argument("--title", default="")
    b.add_argument("--parallel", type=int, default=1)
    b.set_defaults(func=cmd_build)

    k = sub.add_parser("check", help="Check a glossary or notes against a source document")
    k.add_argument("--book", required=True, help="Path to the source document")
    k.add_argument("--reference", required=True)
    k.add_argument("--work", default=str(WORK))
    k.add_argument("--out-dir", default=str(DEFAULT_OUT))
    k.add_argument("--parallel", type=int, default=1)
    k.set_defaults(func=cmd_check)

    s = sub.add_parser("summary", help="Summarize a document")
    s.add_argument("--input", required=True)
    s.add_argument("--work", default=str(WORK))
    s.add_argument("--out-dir", default=str(DEFAULT_OUT))
    s.add_argument("--title", default="")
    s.add_argument("--parallel", type=int, default=1)
    s.set_defaults(func=cmd_summary)

    args = p.parse_args()
    try:
        return args.func(args)
    except Exception:
        ge.log("FATAL:\n" + __import__("traceback").format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
