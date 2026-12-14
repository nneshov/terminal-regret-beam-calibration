"""Download pinned public author arrays as opaque bytes and verify their hashes.

No power array is interpreted. The complete linear-power files are stored in
raw_locked even though the loader later permits only specific approved rows.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check_file(path, entry):
    h = hashlib.sha256()
    git = hashlib.sha1(b"blob " + str(entry["size"]).encode() + b"\0")
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
            git.update(chunk)
            size += len(chunk)
    if size != entry["size"] or git.hexdigest() != entry["git_blob_sha1"]:
        raise ValueError(f"Source size/Git blob mismatch: {path.name}")
    return dict(bytes=size, git_blob_sha1=git.hexdigest(), sha256=h.hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true",
                        help="Fetch sequence IDs before preparing frozen split manifests; no power files.")
    args = parser.parse_args()
    source = json.loads((DATA / "SOURCE_FILES.json").read_text())
    if not args.metadata_only:
        for scenario in (1, 8):
            if not (DATA / "manifests" / f"scenario{scenario}_split.json").is_file():
                raise SystemExit("Freeze the metadata split manifests before obtaining power files.")
    verified = {}
    for name, entry in source["files"].items():
        if args.metadata_only and not name.endswith("_sequence_id"):
            continue
        path = ROOT / entry["local_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            request = Request(entry["url"], headers={"User-Agent": "research-data-reproduction"})
            temporary = path.with_suffix(path.suffix + ".part")
            with urlopen(request, timeout=30) as response, temporary.open("wb") as stream:
                if response.status != 200:
                    raise ValueError(f"Unexpected public download status {response.status}")
                transferred = 0
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    transferred += len(chunk)
                    if transferred > entry["size"]:
                        raise ValueError("Response exceeds the pinned expected size")
                    stream.write(chunk)
            check_file(temporary, entry)
            temporary.replace(path)
        verified[name] = {**entry, **check_file(path, entry),
                          "power_values_interpreted": False,
                          "verified_utc": datetime.now(timezone.utc).isoformat()}
        print(name, "verified", verified[name]["bytes"], "bytes; no power values interpreted", flush=True)
    output = dict(repository=source["repository"], commit_sha=source["commit_sha"],
                  source_manifest_sha256=hashlib.sha256((DATA / "SOURCE_FILES.json").read_bytes()).hexdigest(),
                  files=verified, power_values_interpreted=False,
                  download_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output_name = "METADATA_FILE_VERIFICATION.json" if args.metadata_only else "FILE_VERIFICATION.json"
    (DATA / output_name).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
