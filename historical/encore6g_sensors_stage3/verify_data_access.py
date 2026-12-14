"""Verify allowed partitions and access guards without examining scenario 8 test powers."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import platform
from unittest.mock import patch

import numpy as np
from data_access import load_split, InvalidPowerValues

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "PRE_TEST_DATA_VERIFICATION.json")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Verification evidence already exists; use --out for a separate reproduction.")
    report = dict(
        verified_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=sha(ROOT / "PROTOCOL.json"),
        loader_sha256=sha(ROOT / "data_access.py"),
        verifier_sha256=sha(Path(__file__)),
        python_version=platform.python_version(), numpy_version=np.__version__,
        scenario8_test_powers_inspected=False,
        source_order_is_calendar_chronology=False,
        manifests={}, partitions={}, guard_checks={},
    )
    for scenario in (1, 8):
        path = ROOT / "data" / "manifests" / f"scenario{scenario}_split.json"
        manifest = json.loads(path.read_text())
        groups = [set(manifest["sequence_ids"][s]) for s in ("train", "calibration", "test")]
        rows = [set(manifest["row_indices"][s]) for s in ("train", "calibration", "test")]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            assert not groups[a] & groups[b], "A sequence crosses partitions"
            assert not rows[a] & rows[b], "A sample crosses partitions"
        assert set.union(*rows) == set(range(manifest["source_rows"]))
        report["manifests"][str(scenario)] = dict(
            sha256=sha(path), sequence_counts=manifest["sequence_counts"],
            row_counts=manifest["row_counts"],
            disjoint_complete_partition=True, whole_sequence_partition=True,
            source_order_preserved=True,
        )
    # Replacing the array reader ensures these checks cannot accidentally read
    # the held-out array even if a future access-control edit introduces a bug.
    with patch("data_access.np.load", side_effect=AssertionError("Locked guard attempted an array read")):
        try:
            load_split(8, "test")
        except RuntimeError as error:
            assert "remain locked" in str(error)
            report["guard_checks"]["test_default_rejected_before_array_read"] = True
        else:
            raise AssertionError("Scenario 8 test was accessible without explicit permission")
        if not (ROOT / "data" / "TEST_UNLOCK.json").exists():
            try:
                load_split(8, "test", allow_locked=True)
            except RuntimeError as error:
                assert "Missing explicit" in str(error)
                report["guard_checks"]["test_without_root_unlock_rejected_before_array_read"] = True
            else:
                raise AssertionError("Scenario 8 test was accessible without a root unlock")
    for scenario, split in ((1, "train"), (1, "calibration"), (1, "test"),
                            (8, "train"), (8, "calibration")):
        name = f"scenario{scenario}_{split}"
        try:
            data = load_split(scenario, split)
        except InvalidPowerValues as error:
            report["partitions"][name] = {"passed": False, **error.details}
            report["stopped_on_invalid_requested_split"] = True
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            raise
        assert np.all(np.isfinite(data["powers"]))
        assert np.all(data["power_linear"] > 0)
        assert np.all(np.diff(data["sample_index"]) > 0)
        report["partitions"][name] = dict(
            passed=True, n_rows=len(data["powers"]), n_beams=data["n_beams"],
            n_sequences=int(len(np.unique(data["sequence_id"]))),
            nonfinite_entries=0, nonpositive_finite_entries=0,
            rows_dropped=0, values_clipped=0,
            power_units=data["power_units"],
            development_only=data["development_only"],
            source_sha256=data["source_sha256"], manifest_sha256=data["manifest_sha256"],
        )
        print(name, report["partitions"][name]["n_rows"], "rows,",
              report["partitions"][name]["n_sequences"], "sequences: positive and finite", flush=True)
        del data
    report["all_allowed_partitions_passed"] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("Scenario 8 test powers remain uninspected; verification:", args.out)


if __name__ == "__main__":
    main()
