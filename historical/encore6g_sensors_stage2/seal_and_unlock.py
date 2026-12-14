"""Root workflow gate: seal fixed policies/models before first B/C evaluation.

This is an internal chronological research record, not external preregistration.
It implements the user's authorization for autonomous experiments.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
from freeze_evaluation import file_sha, write_json

ROOT = Path(__file__).resolve().parent


def main():
    unlock = ROOT / "data" / "locked" / "UNLOCK_MANIFEST.json"
    seal_path = ROOT / "frozen" / "SOURCE_SEAL.json"
    if unlock.exists() or seal_path.exists():
        raise SystemExit("Already sealed/unlocked. Do not rewrite first-evaluation provenance.")
    audit = ROOT / "AUDIT_BEFORE_TEST.md"
    if not audit.exists():
        raise SystemExit("Independent implementation audit must be completed before unlocking")
    verification = ROOT / "frozen" / "VALIDATION_REPLAY_CHECK.json"
    if not verification.exists():
        raise SystemExit("Current model artifacts must reproduce all frozen validation metrics before unlocking")
    verification_state = json.loads(verification.read_text())
    if not verification_state.get("passed") or verification_state["policies_sha256"] != file_sha(ROOT / "frozen" / "POLICIES.json"):
        raise SystemExit("Validation replay check does not cover the current frozen policies")
    policies = json.loads((ROOT / "frozen" / "POLICIES.json").read_text())
    paths = set()
    for p in policies:
        if "model_id" in p:
            paths.add(ROOT / "models" / p["operator"] / (p["model_id"] + ".joblib"))
    for path in ROOT.rglob("*.py"):
        if "literature_sources" not in path.parts:
            paths.add(path)
    paths.update(ROOT / name for name in (
        "RESEARCH_PROTOCOL.json", "frozen/POLICIES.json", "frozen/TEST_PLAN.json",
        "frozen/SELECTION_INPUT_HASHES.json", "data/file_catalog.json", "data/preparation_metadata.json",
        "EVALUATION_PLAN.md", "AUDIT_BEFORE_TEST.md", "frozen/VALIDATION_REPLAY_CHECK.json"))
    source_hashes = json.loads((ROOT / "frozen" / "SELECTION_INPUT_HASHES.json").read_text())
    for name, expected in source_hashes.items():
        if file_sha(ROOT / name) != expected:
            raise RuntimeError("Selection inputs changed after policies were frozen: " + name)
        paths.add(ROOT / name)
    timestamp = datetime.now(timezone.utc).isoformat()
    seal = {"recorded_utc": timestamp, "client_research_date": "2026-11-27",
            "kind": "internal freeze, not external preregistration",
            "B_C_test_model_outcomes_seen": False,
            "hashes": {str(path.relative_to(ROOT)): file_sha(path) for path in sorted(paths)}}
    write_json(seal_path, seal)
    manifest = {"operators": ["B", "C"],
                "frozen_protocol_sha256": file_sha(ROOT / "frozen" / "TEST_PLAN.json"),
                "frozen_hyperparameters_sha256": file_sha(ROOT / "frozen" / "POLICIES.json"),
                "source_model_seal_sha256": file_sha(seal_path), "unlocked_by": "/root",
                "unlocked_at": timestamp, "client_research_date": "2026-11-27",
                "authorization": "User requested autonomous experiments until a defensible paper contribution; no further consent requested",
                "scope": "First frozen-policy evaluation only; no refitting or test-based policy selection"}
    write_json(unlock, manifest)
    print(json.dumps({"policies": len(policies), "sealed_files": len(paths),
                      "policy_sha256": manifest["frozen_hyperparameters_sha256"],
                      "seal_sha256": manifest["source_model_seal_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
