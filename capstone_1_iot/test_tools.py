"""Capstone 1 (IoT Fleet): Verify 5-fault hardening, custom tools, ingestion, and memory speedup."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_1_iot.agent import run_agent
from capstone_1_iot.ingest import ingest_domain_kb
from capstone_1_iot.tools import (
    TOOL_REGISTRY,
    compute_mosfet_power_loss,
    list_dir,
    query_specs,
    rank_maintenance_priority,
    read_telemetry,
    write_report,
)


def test_iot_tools_handle_missing_corrupt_and_traversal(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "bad.json").write_text(
        json.dumps([
            {"node_id": "N1", "bus_v": "NaN", "vds_peak_v": 50, "temp_c": 40},
            {"node_id": "N2", "bus_v": 24.0, "vds_peak_v": "Inf", "temp_c": 40},
            {"bus_v": 24.0, "vds_peak_v": 50, "temp_c": 40},
            {"node_id": "N3", "bus_v": True, "vds_peak_v": 50, "temp_c": 40},
        ]),
        encoding="utf-8",
    )
    (data_dir / "broken.json").write_text("{not valid json", encoding="utf-8")
    (data_dir / "obj.json").write_text('{"node_id": "N1"}', encoding="utf-8")

    miss = read_telemetry(tmp_path, "nope.json")
    assert miss["ok"] is False and "data/bad.json" in miss["hints"]

    res = read_telemetry(tmp_path, "data/bad.json")
    assert res["ok"] is True and len(res["quarantined"]) == 4 and len(res["records"]) == 0

    broken = read_telemetry(tmp_path, "data/broken.json")
    assert broken["ok"] is False and broken["error"] == "JSONDecodeError"

    obj = read_telemetry(tmp_path, "data/obj.json")
    assert obj["ok"] is False and obj["error"] == "SchemaError"

    # Path traversal guards across all file-access tools
    assert list_dir(tmp_path, "../../")["error"] == "PermissionError"
    assert read_telemetry(tmp_path, "../../.env")["error"] == "PermissionError"
    assert write_report(tmp_path, "../../escape.md", "nope")["error"] == "PermissionError"


def test_custom_registered_tools_nominal_and_invalid(tmp_path: Path):
    assert len(TOOL_REGISTRY) >= 6

    loss_ok = compute_mosfet_power_loss(tmp_path, id_a=10.0, rds_ohm=0.077, ta_c=45.0, r_theta_ja=6.2)
    assert loss_ok["ok"] is True
    assert loss_ok["p_loss_w"] == 7.7
    assert loss_ok["tj_c"] == 92.74
    assert loss_ok["within_derated_limit"] is True

    loss_bad = compute_mosfet_power_loss(tmp_path, id_a=-5.0, rds_ohm=0.077, ta_c=45.0, r_theta_ja=6.2)
    assert loss_bad["ok"] is False and loss_bad["error"] == "ValueError"
    assert compute_mosfet_power_loss(tmp_path, id_a=float("nan"), rds_ohm=0.1, ta_c=25.0, r_theta_ja=5.0)["ok"] is False

    ranked = rank_maintenance_priority(
        tmp_path,
        [
            {"node_id": "NODE-OK", "bus_v": 24.0, "vds_peak_v": 50.0, "temp_c": 45.0},
            {"node_id": "NODE-WARN", "bus_v": 15.0, "vds_peak_v": 60.0, "temp_c": 60.0},
            {"node_id": "NODE-CRIT", "bus_v": 16.0, "vds_peak_v": 115.0, "temp_c": 96.0},
        ],
    )
    assert ranked["ok"] is True
    assert ranked["critical_nodes"] == ["NODE-CRIT"]
    assert ranked["warning_nodes"] == ["NODE-WARN"]
    assert rank_maintenance_priority(tmp_path, "not-a-list")["error"] == "SchemaError"


def test_idempotent_ingest_and_agent_self_heal_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    db_dir = tmp_path / "capstone_memory"

    count1 = ingest_domain_kb(tmp_path / "data", db_dir)
    count2 = ingest_domain_kb(tmp_path / "data", db_dir)
    assert count1 >= 6 and count1 == count2

    spec_hit = query_specs(tmp_path, "TVS clamp avalanche and junction temperature")
    assert spec_hit["ok"] is True and len(spec_hit["hits"]) >= 1

    goal = "Diagnose IoT fleet overvoltage and thermal anomalies."
    r1 = run_agent(goal, workdir=tmp_path, db_dir=db_dir, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "iot_report.md").exists()

    report_text = (tmp_path / "out" / "iot_report.md").read_text(encoding="utf-8")
    for expected_fault in ("NODE-02", "NODE-04", "NODE-06", "NODE-07", "NODE-09", "NODE-10"):
        assert expected_fault in report_text

    r2 = run_agent(goal, workdir=tmp_path, db_dir=db_dir, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]
