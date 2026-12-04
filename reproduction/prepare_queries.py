"""Prepare the CFIR AToMiC Base test queries, judgments and separate gallery calibration."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from atomic_assets import DATASET_URL

TEXT_REPO = "TREC-AToMiC/AToMiC-Texts-v0.2"
TEXT_REV = "72a73be2064bae0109a168fb8355fcf4ca3bfe2e"
QRELS_REPO = "TREC-AToMiC/AToMiC-Qrels-v0.2"
QRELS_REV = "0c930e96cb7c548a40101f0462080bd27a5d38b5"
QRELS_FILE = "data/test-00000-of-00001-beb9de66dd7a7cce.parquet"
SPM_SHA = "6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4"
VIEWS = {"richdoc192": 192, "titledoc192": 192, "titlesum96": 96}
N_TEST = 9873


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def fetch_asset(name, work, local, base_url, manifest):
    if local is not None:
        path = local / name
        if not path.is_file():
            raise SystemExit(f"Missing {name} under --asset-dir {local}")
        return checked(path, manifest["assets"][name]["sha256"])
    if not base_url:
        raise SystemExit(f"Need {name}. Supply --asset-dir for local files, or set --base-url "
                         "(or CFIR_DATA_BASE_URL) to the Hugging Face resolve directory.")
    path = work / name
    print(f"Downloading {name}", flush=True)
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/{name}", timeout=120) as src, path.open("wb") as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
    return checked(path, manifest["assets"][name]["sha256"])


def rows(path, columns):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def text_views(record, summary):
    pt = (record.get("page_title") or "").strip()
    st = (record.get("section_title") or "").strip()
    section = "" if st.lower() == "introduction" else st
    prefix = " - ".join(part for part in (pt, section) if part)
    sec = (record.get("context_section_description") or "").strip()
    page = (record.get("context_page_description") or "").strip()
    hierarchy = " > ".join(s.strip() for s in record.get("hierachy") or []
                            if isinstance(s, str) and s.strip() and s.strip().lower() != "introduction")
    title_hierarchy = " - ".join(s for s in (pt, hierarchy) if s) or prefix
    cats = ", ".join(s.strip() for s in (record.get("category") or [])[:6]
                     if isinstance(s, str) and s.strip())
    parts = [title_hierarchy, sec[:750], page[:450], f"Categories: {cats}" if cats else ""]
    return {"richdoc192": " | ".join(s for s in parts if s) or " ",
            "titledoc192": f"{prefix}: {sec[:1200]}" if prefix and sec else (prefix or sec[:1200] or " "),
            "titlesum96": f"{prefix}: {summary}" if prefix else summary}


def entity_strings(record, annotations):
    title = (record.get("page_title") or "").strip()
    section = (record.get("section_title") or "").strip()
    titles = [title] if title else []
    if section and section.lower() != "introduction":
        titles.append(f"{title} - {section}" if title else section)
    values = list(dict.fromkeys(titles + annotations["entities"]))
    if not values:
        values = [title or annotations["summary"][:60]]
    return [s for s in values if isinstance(s, str) and s.strip()]


def token_row(text, processor, width):
    pieces = processor.encode(text if text and text.strip() else " ", out_type=int)[:width - 2]
    body = [3 if n == processor.unk_id() else n + 1 for n in pieces] or [3]
    ids = [0, *body, 2]
    return ids + [1] * (width - len(ids))


def write_row(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def source_files(texts, qrels):
    if texts is not None and qrels is not None:
        return texts, qrels
    from huggingface_hub import hf_hub_download, list_repo_files

    if qrels is None:
        qrels = Path(hf_hub_download(QRELS_REPO, QRELS_FILE, repo_type="dataset", revision=QRELS_REV))
    if texts is None:
        names = sorted(f for f in list_repo_files(TEXT_REPO, repo_type="dataset", revision=TEXT_REV)
                       if f.startswith("data/") and f.endswith(".parquet"))
        if len(names) != 29:
            raise ValueError("Expected 29 shards for the pinned AToMiC text collection.")
        texts = (Path(hf_hub_download(TEXT_REPO, f, repo_type="dataset", revision=TEXT_REV)) for f in names)
    return texts, qrels


def rebuild(work, annotations, tokenizer, texts, qrels):
    import numpy as np
    import sentencepiece

    processor = sentencepiece.SentencePieceProcessor(model_file=str(checked(tokenizer, SPM_SHA)))
    with gzip.open(annotations, "rt", encoding="utf-8") as ann:
        notes = [json.loads(line) for line in ann]
    with (work / "sources.tsv").open("w", encoding="utf-8", newline="\n") as source_map:
        source_map.write("text_id\tpage_url\n")
        for a in notes:
            source_map.write(f"{a['text_id']}\t{a['page_url']}\n")
    shutil.copyfile(Path(__file__).with_name("QUERY_DATA_LICENSE.txt"), work / "DATA-LICENSE.txt")
    wanted = {a["text_id"] for a in notes}
    if len(notes) != len(wanted) or len(notes) != N_TEST:
        raise ValueError("Expected one annotation for each of 9,873 unique test queries.")
    texts, qrels = source_files(texts, qrels)
    judgments = {}
    for row in rows(qrels, ["text_id", "image_id", "rel"]):
        qid = row["text_id"]
        if qid in judgments or qid not in wanted or row["rel"] != 1:
            raise ValueError(f"Unexpected or repeated qrel for {qid}.")
        judgments[qid] = row["image_id"]
    if set(judgments) != wanted:
        raise ValueError("The test judgments and query annotations cover different IDs.")
    text_by_id = {}
    cols = ["text_id", "page_title", "section_title", "context_section_description",
            "context_page_description", "hierachy", "category"]
    for shard in texts:
        for row in rows(shard, cols):
            qid = row["text_id"]
            if qid in wanted:
                if qid in text_by_id:
                    raise ValueError(f"Duplicate text {qid}.")
                text_by_id[qid] = row
    if set(text_by_id) != wanted:
        raise ValueError(f"Found {len(text_by_id)} of {len(wanted)} test documents.")
    arrays = {name: np.empty((len(notes), width), dtype=np.int32) for name, width in VIEWS.items()}
    with (work / "queries.jsonl").open("w", encoding="utf-8", newline="\n") as queries, \
         (work / "qrels.jsonl").open("w", encoding="utf-8", newline="\n") as labels:
        for i, a in enumerate(notes):
            qid = a["text_id"]
            record = text_by_id[qid]
            write_row(queries, {"text_id": qid, "entities": entity_strings(record, a)})
            write_row(labels, {"text_id": qid, "Q0": "Q0", "image_id": judgments[qid], "rel": 1})
            for name, value in text_views(record, a["summary"]).items():
                arrays[name][i] = token_row(value, processor, VIEWS[name])
    for name, array in arrays.items():
        np.save(work / f"tok_{name}.npy", array, allow_pickle=False)


def unpack(archive, work, members):
    with zipfile.ZipFile(archive) as package:
        for name in members:
            with package.open(name) as src, (work / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)


def verified_directory(path, members):
    return all((path / name).is_file() and sha(path / name) == digest for name, digest in members.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Shared AToMiC Base input directory")
    parser.add_argument("--base-url", default=os.environ.get("CFIR_DATA_BASE_URL") or DATASET_URL,
                        help="Mirror URL (default: pinned Hugging Face data, override with CFIR_DATA_BASE_URL)")
    parser.add_argument("--asset-dir", type=Path, help="Local directory containing the downloaded query assets")
    parser.add_argument("--verify-only", action="store_true", help="Verify installed inputs offline")
    parser.add_argument("--with-training-sample", action="store_true",
                        help="Also prepare the optional 100k training sample in DATA/calibration-train")
    parser.add_argument("--from-source", action="store_true", help="Rebuild query features from official texts and qrels")
    parser.add_argument("--tokenizer", type=Path, help="Official beit3.spm for --from-source")
    parser.add_argument("--texts", type=Path, nargs="+", help="Supply local text shards (Parquet or JSONL)")
    parser.add_argument("--qrels", type=Path, help="Supply local official test qrels (Parquet or JSONL)")
    args = parser.parse_args()
    if args.from_source != bool(args.tokenizer) or ((args.texts or args.qrels) and not args.from_source):
        parser.error("Use --from-source and --tokenizer together when rebuilding from source texts.")
    manifest = json.loads(Path(__file__).with_name("query_manifest.json").read_text())
    if args.verify_only:
        if args.from_source:
            parser.error("--verify-only checks installed files. Use --from-source to rebuild them.")
        checks = {args.data / n: h for n, h in manifest["test_files"].items()}
        checks[args.data / "calibration.npy"] = manifest["assets"]["atomic-base-csls-k10.npy"]["sha256"]
        if args.with_training_sample:
            checks.update((args.data / "calibration-train" / n, h) for n, h in manifest["training_files"].items())
        for path, digest in checks.items():
            if not path.is_file():
                parser.error(f"Missing local input: {path}")
            checked(path, digest)
        print(f"Verified {N_TEST:,} test queries and the gallery calibration in {args.data}.")
        return
    args.data.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.data) as tmp:
        work = Path(tmp)
        members = manifest["test_files"]
        if args.from_source:
            anns = fetch_asset("atomic-base-query-annotations.jsonl.gz", work, args.asset_dir, args.base_url, manifest)
            rebuild(work, anns, args.tokenizer, args.texts, args.qrels)
        elif not verified_directory(args.data, members):
            bundle = fetch_asset("atomic-base-test-inputs.zip", work, args.asset_dir, args.base_url, manifest)
            unpack(bundle, work, members)
        outputs = {n: checked(work / n, h) for n, h in members.items() if (work / n).is_file()}
        remote_cal = "atomic-base-csls-k10.npy"
        dest_cal = args.data / "calibration.npy"
        if not dest_cal.exists() or sha(dest_cal) != manifest["assets"][remote_cal]["sha256"]:
            source = fetch_asset(remote_cal, work, args.asset_dir, args.base_url, manifest)
            shutil.copyfile(source, work / "calibration.npy")
            outputs["calibration.npy"] = work / "calibration.npy"
        if args.with_training_sample:
            training = manifest["training_files"]
            target = args.data / "calibration-train"
            if not verified_directory(target, training):
                sample = fetch_asset("atomic-base-calibration-train.zip", work, args.asset_dir, args.base_url, manifest)
                extracted = work / "calibration-train"
                extracted.mkdir()
                unpack(sample, extracted, training)
                for name, digest in training.items():
                    checked(extracted / name, digest)
                target.mkdir(exist_ok=True)
                for name in training:
                    (extracted / name).replace(target / name)
        for name, source in outputs.items():
            source.replace(args.data / name)
    print(f"Verified {N_TEST:,} test queries and the gallery calibration in {args.data}.")


if __name__ == "__main__":
    main()
