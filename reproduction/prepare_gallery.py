"""Download and verify the frozen AToMiC Base image gallery used by CFIR."""

import argparse
from hashlib import sha256
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from atomic_assets import DATASET_URL


MANIFEST = Path(__file__).with_name("gallery_manifest.json")
CHUNK = 4 * 1024 * 1024


def validate(record, byte_count, digest):
    if byte_count != record["bytes"] or digest != record["sha256"]:
        raise ValueError(f"{record['name']}: size or SHA-256 differs from gallery_manifest.json")


def verify_file(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"{record['name']}: unexpected byte count")
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
        validate(record, handle.tell(), digest.hexdigest())


def download(url, destination, record):
    # A partial transfer never replaces a completed shard. Concurrent downloads
    # use different temporary files and can only publish the same verified bytes.
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as out:
        partial = Path(out.name)
    try:
        for attempt in range(3):
            try:
                digest = sha256()
                with urlopen(url, timeout=120) as response, partial.open("wb") as out:
                    for block in iter(lambda: response.read(CHUNK), b""):
                        out.write(block)
                        digest.update(block)
                        if out.tell() > record["bytes"]:
                            raise ValueError(f"Response exceeds expected size for {record['name']}")
                    if out.tell() < record["bytes"]:
                        raise IncompleteRead(b"", record["bytes"] - out.tell())
                    validate(record, out.tell(), digest.hexdigest())
                    out.flush()
                    os.fsync(out.fileno())
                partial.replace(destination)
                return
            except (URLError, TimeoutError, IncompleteRead, ConnectionError) as exc:
                if isinstance(exc, HTTPError) and exc.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Evaluation data directory")
    parser.add_argument("--base-url", default=os.environ.get("CFIR_DATA_BASE_URL") or DATASET_URL,
                        help="Mirror URL (default: pinned Hugging Face data, override with CFIR_DATA_BASE_URL)")
    parser.add_argument("--asset-dir", type=Path, help="Local directory containing the downloaded gallery assets")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files offline")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    ids = manifest["image_ids"]
    files = [(args.data / ids["name"], ids)]
    files.extend((args.data / "gallery" / shard["name"], shard) for shard in manifest["shards"])
    for index, (target, record) in enumerate(files, 1):
        print(f"[{index}/{len(files)}] {target}", flush=True)
        if args.verify_only:
            if not target.is_file():
                parser.error(f"Missing local gallery file: {target}")
            verify_file(target, record)
            continue
        if target.is_file():
            try:
                verify_file(target, record)
                continue
            except ValueError:
                print(f"Invalid local copy: {target}", flush=True)
        if args.asset_dir is not None:
            source = args.asset_dir / record["name"]
            if not source.is_file():
                source = args.asset_dir / target.relative_to(args.data)
            if not source.is_file():
                parser.error(f"Missing {record['name']} under --asset-dir {args.asset_dir}")
            url = source.resolve().as_uri()
        elif args.base_url:
            url = f"{args.base_url.rstrip('/')}/{record['name']}"
        else:
            parser.error(f"{target} is missing or invalid. Supply --asset-dir for local files, or "
                         "set --base-url (or CFIR_DATA_BASE_URL) to the Hugging Face resolve directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        download(url, target, record)
    print(f"Verified {manifest['gallery_rows']:,} image IDs and {len(files) - 1} FP32 shards.")


if __name__ == "__main__":
    main()
