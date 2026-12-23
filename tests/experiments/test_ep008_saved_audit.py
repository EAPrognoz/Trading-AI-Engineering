from pathlib import Path
import runpy


def test_saved_run_audit_recomputes_frozen_metrics_without_fitting():
    repo = Path(__file__).resolve().parents[2]
    audit = runpy.run_path(
        str(repo / "experiments/ep008_joint_five_observation_predictability/audit_saved.py")
    )["audit"]

    report = audit()

    assert report["source"]["archive_sha256"] == (
        "e39ffa4c4e8cf3207f2b2589ce5ed5aea56253b35e33c66928d1f7ed76a9d941"
    )
    assert report["source"]["observations"] == 6654
    assert report["source"]["duplicate_dates"] == 0
    assert report["source"]["weekdays_without_rate"] == 129
    assert report["source"]["forward_fill_applied"] is False
    assert report["saved_run"]["cold_rows"] == 186
    scores = report["saved_run"]["metrics_recomputed_from_saved_predictions"]
    assert scores["return_mae_bps"]["zero"] == 64.78548406322781
    assert scores["movement_qlike"]["linear"] == 203184.80402315964
    assert scores["movement_linear_floor_clipped_count"] == 3
    assert scores["quantile_mean_pinball_bps"]["boosting"] == 16.589947216430474


def test_audit_rejects_inconsistent_frozen_identity(tmp_path):
    import csv
    import shutil
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[2]
    experiment = repo / "experiments/ep008_joint_five_observation_predictability"
    run = experiment / "runs/ep008-9f1cb85ac383e69b9704c537"
    command = [sys.executable, str(experiment / "audit_saved.py"), "--run-dir", str(tmp_path)]
    for filename in ("cold_ids.csv", "cold_predictions.csv"):
        shutil.copyfile(run / filename, tmp_path / filename)
    canonical = subprocess.run(command, capture_output=True, check=True).stdout
    ids_path = tmp_path / "cold_ids.csv"
    with ids_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    row_index = next(i for i, row in enumerate(rows) if row["decision_date"] == "2026-04-02")

    for column, wrong_date in (("decision_date", "2026-04-01"), ("endpoint_date", "2026-04-07")):
        changed = [dict(row) for row in rows]
        changed[row_index][column] = wrong_date
        with ids_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(changed)
        rejected = subprocess.run(command, capture_output=True)
        assert rejected.returncode != 0, column
        assert rejected.stdout == b""
        assert b"saved prediction dates do not match the frozen ID file" in rejected.stderr

    with ids_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows[:row_index] + rows[row_index + 1:])
    rejected = subprocess.run(command, capture_output=True)
    assert rejected.returncode != 0
    assert rejected.stdout == b""
    assert b"saved prediction IDs do not match the frozen ID file" in rejected.stderr

    shutil.copyfile(run / "cold_ids.csv", ids_path)
    assert subprocess.run(command, capture_output=True, check=True).stdout == canonical
