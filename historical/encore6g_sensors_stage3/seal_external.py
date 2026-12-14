"""Seal all external-study settings and models before first scenario8 test."""
from pathlib import Path
from datetime import datetime, timezone
import json
from run_external import sha, dump

ROOT = Path(__file__).resolve().parent


def main():
    seal_path = ROOT / "frozen/SOURCE_SEAL.json"
    unlock_path = ROOT / "data/TEST_UNLOCK.json"
    if seal_path.exists() or unlock_path.exists():
        raise RuntimeError("External study is already sealed/unlocked")
    audit = ROOT / "STAGE3_AUDIT.md"
    if not audit.exists():
        raise RuntimeError("Independent external implementation audit is required before first evaluation")
    policies = json.loads((ROOT / "frozen/POLICIES.json").read_text())
    if len(policies) != 378 or any(p["scenario"] not in (1,8) for p in policies):
        raise RuntimeError("Unexpected declared external policy universe")
    files = set(ROOT.rglob("*.py"))
    files.update(ROOT / p for p in ("PROTOCOL.json", "frozen/POLICIES.json", "frozen/MODEL_METADATA.json",
        "frozen/calibration_metrics.csv", "frozen/calibration_scores.npz", "data/SOURCE_FILES.json",
        "data/FILE_VERIFICATION.json", "data/PRE_TEST_DATA_VERIFICATION.json", "data/manifests/scenario1_split.json",
        "data/manifests/scenario8_split.json", "STAGE3_AUDIT.md"))
    files.update(ROOT.glob("models/*/*.joblib"))
    metadata = json.loads((ROOT / "frozen/MODEL_METADATA.json").read_text())
    for m in metadata:
        path = ROOT / "models" / str(m["scenario"]) / (m["model_id"] + ".joblib")
        if sha(path) != m["model_sha256"]:
            raise RuntimeError("Model artifact changed after calibration")
    stamp = datetime.now(timezone.utc).isoformat()
    dump(seal_path, {"recorded_utc": stamp, "client_research_date": "2026-11-27",
        "internal_freeze_not_external_preregistration": True, "scenario8_test_values_inspected": False,
        "hashes": {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}})
    dump(unlock_path, {"scenarios": [8], "protocol_sha256": sha(ROOT / "PROTOCOL.json"),
        "split_manifest_sha256": {"8": sha(ROOT / "data/manifests/scenario8_split.json")},
        "model_policy_seal_sha256": sha(seal_path), "unlocked_by": "/root", "unlocked_at": stamp,
        "authorization": "User requested autonomous research experiments; this unlock follows fixed models and calibrated thresholds",
        "scenario1_role": "development only"})
    print(json.dumps({"policies": len(policies), "files_sealed": len(files),
                      "policy_sha256": sha(ROOT / "frozen/POLICIES.json"), "seal_sha256": sha(seal_path)}, indent=2))


if __name__ == "__main__":
    main()
