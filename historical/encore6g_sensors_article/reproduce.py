"""Portable verification and reproduction helpers; never modify frozen evidence.

This post-evaluation utility verifies the existing research record. It does
not refit, select policies, reseal sources, or create a new holdout claim.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.request import Request, urlopen

DEFAULT_ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path leaves declared project: {relative}")
    return target


def read(path):
    return json.loads(Path(path).read_text())


def emit(report, out=None):
    if out is not None:
        out = Path(out)
        if out.exists():
            raise FileExistsError(f"Preserve existing evidence; choose a new output: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


def verify(root, allow_missing_external=False):
    root = Path(root).resolve()
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(),
              "bundle_root": str(root), "helper_sha256": sha(__file__),
              "frozen_source_files_changed": False, "stages": {}}
    for stage in (2, 3):
        base = root / f"encore6g_sensors_stage{stage}"
        seal_path = base / "frozen/SOURCE_SEAL.json"
        seal = read(seal_path)
        for relative, expected in seal["hashes"].items():
            path = inside(base, relative)
            if not path.is_file() or sha(path) != expected:
                raise ValueError(f"Missing/changed sealed input: stage{stage}/{relative}")
        detail = {"sealed_files": len(seal["hashes"]), "seal_sha256": sha(seal_path),
                  "policy_sha256": sha(base / "frozen/POLICIES.json")}
        if stage == 2:
            unlock = read(base / "data/locked/UNLOCK_MANIFEST.json")
            expected = {"frozen_protocol_sha256": sha(base / "frozen/TEST_PLAN.json"),
                        "frozen_hyperparameters_sha256": detail["policy_sha256"],
                        "source_model_seal_sha256": detail["seal_sha256"]}
            for key, value in expected.items():
                if unlock.get(key) != value:
                    raise ValueError("Stage2 unlock differs from frozen artifacts: " + key)
            if not {"B", "C"}.issubset(set(unlock["operators"])):
                raise ValueError("Stage2 published test operators are not unlocked")
            catalog = read(base / "data/file_catalog.json")
            for entry in catalog.values():
                path = inside(base / "data", entry["npz"])
                if sha(path) != entry["npz_sha256"]:
                    raise ValueError("Prepared NPZ does not match catalog: " + entry["npz"])
            detail["prepared_npz_files"] = len(catalog)
            provenance = base / "results/EVALUATION_PROVENANCE.json"
        else:
            unlock = read(base / "data/TEST_UNLOCK.json")
            if unlock.get("model_policy_seal_sha256") != detail["seal_sha256"]:
                raise ValueError("Stage3 unlock differs from actual source/model seal")
            if unlock.get("protocol_sha256") != sha(base / "PROTOCOL.json"):
                raise ValueError("Stage3 unlock differs from protocol")
            if unlock.get("split_manifest_sha256", {}).get("8") != sha(base / "data/manifests/scenario8_split.json"):
                raise ValueError("Stage3 unlock differs from scenario8 partition")
            if 8 not in unlock.get("scenarios", []):
                raise ValueError("Published scenario8 test is not unlocked")
            source = read(base / "data/SOURCE_FILES.json")
            evidence = read(base / "data/FILE_VERIFICATION.json")
            if evidence["source_manifest_sha256"] != sha(base / "data/SOURCE_FILES.json"):
                raise ValueError("Stage3 source manifest and byte verification disagree")
            checked, missing = [], []
            for name, entry in evidence["files"].items():
                pinned = source["files"][name]
                if any(entry[key] != pinned[key] for key in ("url", "local_path", "size", "git_blob_sha1")):
                    raise ValueError("Stage3 source entries disagree: " + name)
                path = inside(base, entry["local_path"])
                if not path.exists():
                    missing.append(entry["local_path"])
                    continue
                if path.stat().st_size != entry["size"] or sha(path) != entry["sha256"]:
                    raise ValueError("Stage3 source bytes do not match recorded hash: " + name)
                checked.append(name)
            if missing and not allow_missing_external:
                raise FileNotFoundError("Run fetch-external for missing source arrays: " + ", ".join(missing))
            detail.update(external_files_verified=checked, missing_external_files=missing)
            provenance = base / "results/VERIFICATION.json"
        if provenance.exists():
            prior = read(provenance)
            if prior["source_seal_sha256"] != detail["seal_sha256"] or prior["policy_sha256"] != detail["policy_sha256"]:
                raise ValueError("Saved result provenance differs from frozen inputs")
            detail["saved_result_provenance_verified"] = True
        report["stages"][str(stage)] = detail
    report["passed"] = True
    return report


def fetch_external(root):
    before = verify(root, allow_missing_external=True)
    base = Path(root) / "encore6g_sensors_stage3"
    source = read(base / "data/SOURCE_FILES.json")
    evidence = read(base / "data/FILE_VERIFICATION.json")
    downloaded, cached = [], []
    for name, entry in evidence["files"].items():
        path = inside(base, entry["local_path"])
        if path.exists():
            cached.append(name)
            continue  # Existing files were already hash-verified above.
        url = source["files"][name]["url"]
        expected_prefix = "https://raw.githubusercontent.com/jmoraispk/Position-Beam-Prediction/" + source["commit_sha"] + "/"
        if not url.startswith(expected_prefix):
            raise ValueError("Download URL is not the pinned public author revision")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".download-part")
        if temporary.exists():
            raise FileExistsError("Review prior incomplete download before retrying: " + str(temporary))
        h = hashlib.sha256()
        git = hashlib.sha1(b"blob " + str(entry["size"]).encode() + b"\0")
        size = 0
        request = Request(url, headers={"User-Agent": "research-reproduction"})
        try:
            with urlopen(request, timeout=30) as response, temporary.open("xb") as stream:
                if response.status != 200:
                    raise ValueError(f"Unexpected HTTP status {response.status}")
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    size += len(block)
                    if size > entry["size"]:
                        raise ValueError("Downloaded response exceeds pinned size")
                    h.update(block); git.update(block); stream.write(block)
            if size != entry["size"] or h.hexdigest() != entry["sha256"] or git.hexdigest() != entry["git_blob_sha1"]:
                raise ValueError("Downloaded file differs from pinned size/SHA256/Git identity")
            temporary.replace(path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        downloaded.append(name)
    after = verify(root)
    assert before["stages"]["3"]["seal_sha256"] == after["stages"]["3"]["seal_sha256"]
    return {"passed": True, "downloaded": downloaded, "cached": cached,
            "sealed_manifests_rewritten": False, "power_values_interpreted": False,
            "stage3_seal_sha256": after["stages"]["3"]["seal_sha256"]}


def copy_inputs(root, destination, include_external=False):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Disposable-copy destination must be new: " + str(destination))
    verify(root, allow_missing_external=not include_external)
    destination.mkdir(parents=True)
    copied = []
    for stage in (2, 3):
        name = f"encore6g_sensors_stage{stage}"
        source_base, dest_base = root / name, destination / name
        seal = read(source_base / "frozen/SOURCE_SEAL.json")
        names = set(seal["hashes"]) | {"frozen/SOURCE_SEAL.json"}
        if stage == 2:
            names.add("data/locked/UNLOCK_MANIFEST.json")
            for item in read(source_base / "data/file_catalog.json").values():
                names.add("data/" + item["npz"])
            names.update(str(p.relative_to(source_base)) for p in (source_base / "data/manifests").glob("*.json"))
        else:
            names.add("data/TEST_UNLOCK.json")
            for key, item in read(source_base / "data/FILE_VERIFICATION.json")["files"].items():
                if include_external or key.endswith("_sequence_id"):
                    names.add(item["local_path"])
        for relative in sorted(names):
            source, dest = inside(source_base, relative), inside(dest_base, relative)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            copied.append(str(dest.relative_to(destination)))
    article = destination / "encore6g_sensors_article"
    article.mkdir()
    for name in ("reproduce.py", "requirements-reproduction.txt", "REPRODUCIBILITY.md"):
        source = root / "encore6g_sensors_article" / name
        if source.exists():
            shutil.copy2(source, article / name)
    return {"passed": True, "destination": str(destination), "copied_stage_inputs": len(copied),
            "copied_results": False, "stage1_or_ran_pivot_included": False,
            "external_power_bytes_copied": include_external,
            "verification": verify(destination, allow_missing_external=not include_external)}


def summarize(root, out):
    import numpy as np
    import pandas as pd
    verify(root, allow_missing_external=True)
    out = Path(out)
    if out.exists():
        raise FileExistsError("Summary directory must be new: " + str(out))
    out.mkdir(parents=True)
    report = {"saved_outcomes_only": True, "raw_powers_loaded": False,
              "models_refitted": False, "checked": {}, "comparisons": 0}
    for stage in (2, 3):
        base = Path(root) / f"encore6g_sensors_stage{stage}"
        frame = pd.read_csv(base / "results/all_metrics.csv")
        identity = "operator" if stage == 2 else "scenario"
        count = 0
        for group, group_rows in frame.groupby(identity, sort=True):
            archive = (base / "results" / str(group) / "policy_outcomes.npz" if stage == 2
                       else base / "results" / f"scenario{int(group)}_outcomes.npz")
            with np.load(archive, allow_pickle=False) as outcomes:
                for row in group_rows.to_dict("records"):
                    key = row["policy_id"]
                    cost, regret = outcomes[key + "_cost"], outcomes[key + "_regret"]
                    if len(cost) != len(regret):
                        raise ValueError("Outcome lengths differ: " + key)
                    b = int(row["n_beams"]) if stage == 2 else 64
                    fail = regret > row["delta"] + 1e-7
                    measured = {"n": len(regret), "mean_queries": cost.mean(),
                                "query_fraction": cost.mean() / b,
                                "measurement_saving_fraction": 1 - cost.mean() / b,
                                "violation_rate": fail.mean(), "violation_count": fail.sum(),
                                "mean_regret_db": regret.mean(), "p95_regret_db": np.quantile(regret, .95),
                                "p99_regret_db": np.quantile(regret, .99), "max_regret_db": regret.max(),
                                "top1_power_match_fraction": np.mean(regret <= 1e-9)}
                    if stage == 3:
                        sequences = outcomes["sequence_id"]
                        groups = np.unique(sequences)
                        failures = [bool(fail[sequences == g].any()) for g in groups]
                        measured.update(n_rows=len(regret), n_sequences=len(groups),
                                        row_violation_count=fail.sum(), row_violation_rate=fail.mean(),
                                        sequence_failure_count=sum(failures), sequence_failure_rate=np.mean(failures),
                                        sequence_balanced_mean_queries=np.mean([cost[sequences == g].mean() for g in groups]),
                                        full_scan_fraction=np.mean(cost == b))
                    for field, value in measured.items():
                        if not np.isclose(float(row[field]), float(value), rtol=1e-10, atol=1e-10):
                            raise ValueError(f"Saved metric differs from outcome: {key} {field}")
                        report["comparisons"] += 1
                    count += 1
        primary = frame[(frame["delta"] == 3.) & (frame["alpha"] == .05)].copy()
        primary.to_csv(out / f"stage{stage}_all_primary_methods.csv", index=False)
        report["checked"][f"stage{stage}"] = {"policies": count, "primary_rows": len(primary)}
    report["passed"] = True
    (out / "OUTCOME_METRIC_CHECK.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def compare(root, stage, candidate):
    import numpy as np
    import pandas as pd
    base = Path(root) / f"encore6g_sensors_stage{stage}"
    expected = pd.read_csv(base / "results/all_metrics.csv").set_index("policy_id")
    candidate = Path(candidate)
    if candidate.is_dir():
        candidate = candidate / "all_metrics.csv"
    found = pd.read_csv(candidate).set_index("policy_id")
    if not expected.index.is_unique or not found.index.is_unique:
        raise ValueError("Repeated policy IDs")
    identity = "operator" if stage == 2 else "scenario"
    wanted = expected[expected[identity].isin(found[identity].unique())]
    if set(wanted.index) != set(found.index):
        raise ValueError("Reproduction lacks or adds a declared policy for its selected cohorts")
    found = found.loc[wanted.index]
    metrics = ["n", "mean_queries", "query_fraction", "measurement_saving_fraction", "violation_rate",
               "violation_count", "mean_regret_db", "p95_regret_db", "p99_regret_db", "max_regret_db",
               "top1_power_match_fraction"]
    if stage == 3:
        metrics += ["n_rows", "n_sequences", "row_violation_count", "row_violation_rate",
                    "sequence_failure_count", "sequence_failure_rate", "sequence_balanced_mean_queries",
                    "full_scan_fraction"]
    for field in metrics:
        if not np.allclose(wanted[field], found[field], rtol=1e-10, atol=1e-10, equal_nan=True):
            raise ValueError("Reproduction metric differs: " + field)
    return {"passed": True, "stage": stage, "candidate": str(candidate.resolve()),
            "cohorts": [str(x) for x in found[identity].unique()], "policies": len(found),
            "numeric_columns": metrics, "absolute_tolerance": 1e-10, "relative_tolerance": 1e-10,
            "wall_clock_timing_compared": False, "original_results_modified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Parent of the three sibling project directories")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("verify"); p.add_argument("--allow-missing-external", action="store_true"); p.add_argument("--out", type=Path)
    p = commands.add_parser("fetch-external"); p.add_argument("--out", type=Path)
    p = commands.add_parser("make-copy"); p.add_argument("--dest", type=Path, required=True); p.add_argument("--include-external", action="store_true"); p.add_argument("--out", type=Path)
    p = commands.add_parser("summarize"); p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("compare"); p.add_argument("--stage", type=int, choices=(2,3), required=True); p.add_argument("--candidate", type=Path, required=True); p.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        result = verify(args.root, args.allow_missing_external)
    elif args.command == "fetch-external":
        result = fetch_external(args.root)
    elif args.command == "make-copy":
        result = copy_inputs(args.root, args.dest, args.include_external)
    elif args.command == "summarize":
        emit(summarize(args.root, args.out)); return
    else:
        result = compare(args.root, args.stage, args.candidate)
    emit(result, args.out)


if __name__ == "__main__":
    main()
