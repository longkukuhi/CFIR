"""Build a training cache from an ordered gallery, AToMiC records and aligned summaries."""

import argparse
from array import array
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction"))
from build_calibration import gallery_blocks
from prepare_gallery import MANIFEST, verify_file
from prepare_queries import SPM_SHA, checked, rows, text_views, token_row


WIDTHS = {"sum64": 64, "titlesum96": 96, "titledoc96": 96, "titlesec24": 24,
          "titledoc192": 192, "richdoc192": 192}


def make_gallery(source, manifest, out):
    target = np.lib.format.open_memmap(out, "w+", dtype=np.float16,
                                       shape=(manifest["gallery_rows"], manifest["dimension"]))
    offset = 0
    for block in gallery_blocks(source, manifest, 16384):
        target[offset:offset + len(block)] = block
        offset += len(block)
    if offset != len(target):
        raise ValueError("Gallery row count differs from the manifest")
    target.flush()


def make_split(text_paths, qrels, summaries, gallery_ids, tokenizer, work, dest):
    import ijson
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(checked(tokenizer, SPM_SHA)))
    by_image = {uid: n for n, uid in enumerate(json.loads(gallery_ids.read_bytes()))}
    text_rows, image_rows = array("i"), array("i")
    # Keep summaries on disk. A repeated query uses its first judgment's summary.
    db = sqlite3.connect(work / "summaries.sqlite")
    try:
        db.execute("CREATE TABLE docs (id TEXT PRIMARY KEY, n INTEGER, summary TEXT)")
        with summaries.open("rb") as stream:
            notes = ijson.items(stream, "item")
            for pair, summary in zip(rows(qrels, ["text_id", "image_id"]), notes, strict=True):
                if not isinstance(summary, str):
                    raise ValueError("Expected one summary string per judgment")
                text_id = pair["text_id"]
                record = db.execute("SELECT n FROM docs WHERE id=?", (text_id,)).fetchone()
                if record is None:
                    index = db.total_changes
                    db.execute("INSERT INTO docs VALUES (?,?,?)", (text_id, index, summary))
                else:
                    index = record[0]
                text_rows.append(index)
                image_rows.append(by_image[pair["image_id"]])
        del by_image
        count = db.total_changes
        if not count:
            raise ValueError("Empty judgment file")
        db.commit()
        dest.mkdir()
        np.save(dest / "pair_text_idx.npy", np.asarray(text_rows, dtype=np.int32))
        pair_images = np.asarray(image_rows, dtype=np.int32)
        np.save(dest / "pair_img_row.npy", pair_images)
        np.save(dest / "unique_img_rows.npy", np.unique(pair_images))
        outputs = {name: np.lib.format.open_memmap(dest / f"tok_{name}.npy", "w+", dtype=np.int32,
                                                   shape=(count, width)) for name, width in WIDTHS.items()}
        seen = np.zeros(count, dtype=bool)
        fields = ["text_id", "page_title", "section_title", "context_section_description",
                  "context_page_description", "hierachy", "category"]
        for path in text_paths:
            for doc in rows(path, fields):
                record = db.execute("SELECT n, summary FROM docs WHERE id=?", (doc["text_id"],)).fetchone()
                if record is None:
                    continue
                index, summary = record
                if seen[index]:
                    raise ValueError(f"Duplicate document {doc['text_id']}")
                views = text_views(doc, summary)
                page = (doc.get("page_title") or "").strip()
                section = (doc.get("section_title") or "").strip()
                prefix = " - ".join(x for x in (page, "" if section.lower() == "introduction" else section) if x)
                description = (doc.get("context_section_description") or "").strip()[:500]
                views["sum64"] = summary
                views["titlesec24"] = prefix or summary[:80]
                views["titledoc96"] = (f"{prefix}: {description}" if prefix and description
                                       else prefix or description or summary)
                for name, width in WIDTHS.items():
                    outputs[name][index] = token_row(views[name], processor, width)
                seen[index] = True
        if not seen.all():
            raise ValueError(f"Missing {count - int(seen.sum())} documents referenced by judgments")
        for output in outputs.values():
            output.flush()
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True, help="Prepared AToMiC gallery directory")
    parser.add_argument("--cache", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("gallery", help="Build gallery_fp16.npy from the verified FP32 shards")
    split = commands.add_parser("split", help="Prepare one set of training or validation arrays")
    split.add_argument("--split", choices=["train", "validation"], required=True)
    split.add_argument("--texts", type=Path, nargs="+", required=True, help="AToMiC JSONL or Parquet shards")
    split.add_argument("--qrels", type=Path, required=True, help="Ordered split judgments, JSONL or Parquet")
    split.add_argument("--summaries", type=Path, required=True, help="JSON array of BART summaries in judgment order")
    split.add_argument("--tokenizer", type=Path, required=True, help="BEiT-3 SentencePiece model")
    args = parser.parse_args()
    target = args.cache / ("gallery_fp16.npy" if args.command == "gallery" else args.split)
    if target.exists():
        parser.error(f"Output already exists: {target}")
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    ids = args.gallery / "gallery_ids.json"
    verify_file(ids, manifest["image_ids"])
    with TemporaryDirectory(dir=args.cache) as temp:
        work = Path(temp)
        staged = work / target.name
        if args.command == "gallery":
            make_gallery(args.gallery, manifest, staged)
        else:
            make_split(args.texts, args.qrels, args.summaries, ids, args.tokenizer, work, staged)
        staged.rename(target)


if __name__ == "__main__":
    main()
