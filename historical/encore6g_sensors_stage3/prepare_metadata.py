"""Freeze whole-sequence source-order partitions using sequence metadata only.

This script never opens a power file. Scenario 1 is development throughout;
scenario 8 uses 41 training, 21 calibration and 21 locked test sequences.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source = json.loads((DATA / "SOURCE_FILES.json").read_text())
    (DATA / "manifests").mkdir(exist_ok=True)
    if any((DATA / "manifests" / f"scenario{s}_split.json").exists() for s in (1, 8)):
        raise SystemExit("Split manifests already exist; do not overwrite a frozen partition.")
    for scenario in (1, 8):
        entry = source["files"][f"scenario{scenario}_sequence_id"]
        path = ROOT / entry["local_path"]
        if sha(path) != entry["sha256"]:
            raise ValueError("Sequence metadata hash differs from the selected source.")
        ids = np.load(path, allow_pickle=False)
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Expected one integer run identifier per source vector.")
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        stops = np.r_[starts[1:], len(ids)]
        order = ids[starts]
        if len(order) != len(np.unique(ids)):
            raise ValueError("A sequence is not contiguous; do not silently split or reorder it.")
        if scenario == 1:
            boundaries = [int(np.floor(.6 * len(order))), int(np.floor(.8 * len(order)))]
            expected = [17, 6, 6]
        else:
            boundaries = [int(np.floor(.5 * len(order))), int(np.floor(.75 * len(order)))]
            expected = [41, 21, 21]
        groups = dict(zip(("train", "calibration", "test"), np.split(order, boundaries)))
        if [len(groups[k]) for k in groups] != expected:
            raise ValueError("Metadata does not match the prespecified sequence counts.")
        assignment = {int(value): name for name, values in groups.items() for value in values}
        records = [dict(sequence_id=int(value), sequence_order=index,
                        first_sample_index=int(start), stop_sample_index_exclusive=int(stop),
                        n_rows=int(stop - start), split=assignment[int(value)])
                   for index, (value, start, stop) in enumerate(zip(order, starts, stops))]
        rows = {name: np.flatnonzero(np.isin(ids, values)).tolist() for name, values in groups.items()}
        if sorted(sum(rows.values(), [])) != list(range(len(ids))):
            raise AssertionError("Every source row must belong to exactly one partition.")
        manifest = dict(
            scenario_id=scenario, created_utc=datetime.now(timezone.utc).isoformat(),
            status="Frozen from sequence metadata before any power-value analysis",
            development_only=scenario == 1, test_locked=scenario == 8,
            source_commit=source["commit_sha"], source_files_manifest_sha256=sha(DATA / "SOURCE_FILES.json"),
            sequence_metadata_sha256=sha(path), source_rows=len(ids), candidate_count=64,
            n_sequences=len(order), sequence_ids_nondecreasing=bool(np.all(ids[1:] >= ids[:-1])),
            each_sequence_contiguous=True,
            ordering="First appearance in the author's preserved CSV/source row order; calendar chronology is not established",
            contains_utc_timestamps=False,
            split_rule="floor(.6*sequences), floor(.8*sequences)" if scenario == 1 else
                       "floor(.5*sequences), floor(.75*sequences)",
            sequence_ids={name: values.tolist() for name, values in groups.items()},
            sequence_counts={name: len(values) for name, values in groups.items()},
            row_counts={name: len(values) for name, values in rows.items()},
            row_indices=rows, sequences=records,
            power_values_inspected_before_freeze=False,
            protocol_file="PROTOCOL.json",
            protocol_sha256=sha(ROOT / "PROTOCOL.json") if (ROOT / "PROTOCOL.json").is_file() else None,
        )
        target = DATA / "manifests" / f"scenario{scenario}_split.json"
        target.write_text(json.dumps(manifest, indent=2) + "\n")
        print("Scenario", scenario, "sequences", manifest["sequence_counts"], "rows", manifest["row_counts"], flush=True)


if __name__ == "__main__":
    main()
