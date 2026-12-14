"""Guarded access to fixed whole-sequence DeepSense partitions.

Complete source files are downloaded/hash-verified as opaque bytes. Loading
maps the file and copies only the requested row indices. Scenario 8 test rows
require a separate explicit unlock; no test powers are used to validate an
accessible partition or to choose a conversion floor.
"""
from pathlib import Path
import hashlib
import json
import re
import numpy as np

ROOT = Path(__file__).resolve().parent


class InvalidPowerValues(ValueError):
    """Contains counts for the requested split only; no invalid rows are dropped."""
    def __init__(self, details):
        self.details = details
        super().__init__("Invalid power values in the requested split: " + json.dumps(details, sort_keys=True))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(scenario, split, *, allow_locked=False, project_root=ROOT, protocol_path=None):
    """Return log powers, linear powers and run/source-order metadata.

    `validation` is an alias of `calibration`. No date is fabricated. Scenario
    1's test-labelled partition is development data. Scenario 8 test access
    requires allow_locked=True and data/TEST_UNLOCK.json matching both the
    current protocol hash and the scenario 8 split-manifest hash.
    """
    root = Path(project_root)
    scenario = int(scenario)
    split = "calibration" if split == "validation" else split
    if scenario not in (1, 8) or split not in ("train", "calibration", "test"):
        raise ValueError("Expected scenario 1/8 and train/calibration/test partition.")
    protocol = Path(protocol_path) if protocol_path is not None else root / "PROTOCOL.json"
    if not protocol.is_file():
        raise RuntimeError("The fixed stage3 protocol must exist before any power-value loading.")
    state = json.loads(protocol.read_text())
    if not state or not isinstance(state, dict):
        raise RuntimeError("The protocol must be a nonempty JSON object.")
    protocol_hash = _sha(protocol)
    data = root / "data"
    manifest_path = data / "manifests" / f"scenario{scenario}_split.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = _sha(manifest_path)
    if manifest.get("protocol_sha256") not in (None, protocol_hash):
        raise RuntimeError("Protocol changed after the data partition was frozen; do not silently proceed.")
    locked = scenario == 8 and split == "test"
    if locked:
        if not allow_locked:
            raise RuntimeError("Scenario 8 test powers remain locked until models and thresholds are sealed.")
        unlock_path = data / "TEST_UNLOCK.json"
        if not unlock_path.is_file():
            raise RuntimeError("Missing explicit root-written TEST_UNLOCK.json.")
        unlock = json.loads(unlock_path.read_text())
        if 8 not in unlock.get("scenarios", []):
            raise RuntimeError("Scenario 8 is not explicitly unlocked.")
        if unlock.get("protocol_sha256") != protocol_hash:
            raise RuntimeError("Unlock does not match the frozen protocol.")
        if unlock.get("split_manifest_sha256", {}).get("8") != manifest_hash:
            raise RuntimeError("Unlock does not match the frozen scenario 8 partition.")
        if not re.fullmatch(r"[0-9a-f]{64}", str(unlock.get("model_policy_seal_sha256", ""))):
            raise RuntimeError("Unlock must identify a model/policy seal SHA-256.")
        if not unlock.get("unlocked_by") or not unlock.get("unlocked_at"):
            raise RuntimeError("Unlock must record who and when.")
    source_path = data / "SOURCE_FILES.json"
    if _sha(source_path) != manifest["source_files_manifest_sha256"]:
        raise ValueError("Selected source manifest changed after the data split was frozen.")
    source = json.loads(source_path.read_text())
    verified = json.loads((data / "FILE_VERIFICATION.json").read_text())
    if verified["source_manifest_sha256"] != _sha(source_path):
        raise ValueError("Downloaded-file verification refers to another source manifest.")
    entry = verified["files"][f"scenario{scenario}_power_linear"]
    path = root / entry["local_path"]
    if path.stat().st_size != entry["size"] or _sha(path) != entry["sha256"]:
        raise ValueError("Opaque power source hash differs from the verified source.")
    sequence_entry = source["files"][f"scenario{scenario}_sequence_id"]
    sequence_path = root / sequence_entry["local_path"]
    if _sha(sequence_path) != manifest["sequence_metadata_sha256"]:
        raise ValueError("Sequence metadata changed after split freeze.")
    sequence = np.load(sequence_path, allow_pickle=False)
    indices = np.asarray(manifest["row_indices"][split], dtype=np.int64)
    if not np.all(np.isin(sequence[indices], manifest["sequence_ids"][split])):
        raise ValueError("Frozen row membership and sequence membership disagree.")
    # NPY mapping reads its header. Only the requested indexed rows are copied;
    # no test-row reductions, clipping thresholds or eligibility checks occur.
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(mapped.shape) != entry["shape"] or str(mapped.dtype) != entry["dtype"]:
        raise ValueError("Mapped source shape/type differs from pinned header metadata.")
    linear = np.array(mapped[indices], dtype=np.float64, copy=True)
    del mapped
    finite = np.isfinite(linear)
    nonpositive = finite & (linear <= 0)
    invalid = ~finite | nonpositive
    if invalid.any():
        raise InvalidPowerValues(dict(
            scenario=scenario, split=split, n_rows=len(linear), n_beams=linear.shape[1],
            nonfinite_entries=int((~finite).sum()), nonpositive_finite_entries=int(nonpositive.sum()),
            affected_rows=int(np.any(invalid, axis=1).sum()),
            affected_sequences=int(len(np.unique(sequence[indices][np.any(invalid, axis=1)]))),
        ))
    powers = 10.0 * np.log10(linear)
    lookup = {int(row["sequence_id"]): int(row["sequence_order"]) for row in manifest["sequences"]}
    selected_sequence = sequence[indices].astype(np.int64)
    return dict(
        powers=powers, power_linear=linear,
        sequence_id=selected_sequence,
        sequence_order=np.array([lookup[int(v)] for v in selected_sequence], dtype=np.int64),
        group_id=np.array([f"scenario{scenario}:sequence{int(v)}" for v in selected_sequence], dtype=str),
        sample_index=indices, row_id=np.array([f"scenario{scenario}:row{int(v)}" for v in indices], dtype=str),
        scenario_id=np.full(len(indices), scenario, dtype=np.int64),
        split=np.full(len(indices), split, dtype=str),
        development_only=scenario == 1, locked_test=locked,
        n_beams=int(linear.shape[1]), power_units="10log10 of linear received-power units; not calibrated dBm",
        ordering="Preserved author source order; calendar chronology unverified",
        manifest_sha256=manifest_hash, source_sha256=entry["sha256"], protocol_sha256=protocol_hash,
    )
