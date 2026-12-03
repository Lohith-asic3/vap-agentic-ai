"""Capstone 1 (IoT Fleet): Six sandboxed deterministic tools with 5-fault hardening."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb


def _resolve_in_workdir(workdir: Path, rel_path: str) -> Path | None:
    """Resolve rel_path strictly inside workdir, returning None on path escape."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None
    root = workdir.resolve()
    target = (root / rel_path).resolve()
    if root not in target.parents and target != root:
        return None
    return target


def _is_finite_number(val: object) -> bool:
    """Return True only for finite int/float values (rejecting bool, NaN, Inf, None)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def list_dir(workdir: Path, directory: str = ".") -> dict:
    """List files and subdirectories within workdir."""
    try:
        target = _resolve_in_workdir(workdir, directory)
        if target is None:
            return {"ok": False, "error": "PermissionError", "detail": "Path outside workspace."}
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_telemetry(workdir: Path, filepath: str) -> dict:
    """Read telemetry JSON list, quarantining NaN/Inf/malformed rows safely."""
    try:
        target = _resolve_in_workdir(workdir, filepath)
        if target is None:
            return {"ok": False, "error": "PermissionError", "detail": "Path escapes workspace."}
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON list of telemetry records."}
        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict):
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue
            node_id = row.get("node_id")
            if not isinstance(node_id, str) or not node_id.strip():
                quarantined.append({"index": idx, "reason": "missing_node_id"})
                continue
            if "bus_v" not in row or "vds_peak_v" not in row or "temp_c" not in row:
                quarantined.append({"index": idx, "node_id": node_id, "reason": "missing_telemetry_fields"})
                continue
            vals = [row["bus_v"], row["vds_peak_v"], row["temp_c"]]
            if not all(_is_finite_number(v) for v in vals):
                quarantined.append({"index": idx, "node_id": node_id, "reason": "NaN_or_non_numeric"})
                continue
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_specs(workdir: Path, query_text: str) -> dict:
    """Query indexed MOSFET & thermal specification rules from ChromaDB."""
    try:
        if not isinstance(query_text, str) or not query_text.strip():
            return {"ok": False, "error": "ValueError", "detail": "query_text must be a non-empty string."}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("iot_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(3, col.count()), include=["documents", "distances"])
        return {
            "ok": True,
            "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])],
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    """Write diagnostic Markdown report strictly inside workdir."""
    try:
        target = _resolve_in_workdir(workdir, filepath)
        if target is None:
            return {"ok": False, "error": "PermissionError", "detail": "Path escapes workspace."}
        if not isinstance(content, str):
            return {"ok": False, "error": "TypeError", "detail": "Report content must be a string."}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def compute_mosfet_power_loss(
    workdir: Path,
    id_a: float,
    rds_ohm: float,
    ta_c: float,
    r_theta_ja: float,
) -> dict:
    """Compute MOSFET conduction loss P = Id^2 * Rds(on) and junction temperature Tj."""
    try:
        del workdir  # Uniform TOOL_REGISTRY(workdir, **args) signature.
        if not all(_is_finite_number(v) for v in (id_a, rds_ohm, ta_c, r_theta_ja)):
            return {"ok": False, "error": "ValueError", "detail": "All thermal inputs must be finite numbers."}
        if float(id_a) < 0 or float(rds_ohm) < 0 or float(r_theta_ja) < 0:
            return {"ok": False, "error": "ValueError", "detail": "Current, Rds(on), and R_theta_ja must be >= 0."}
        p_loss_w = round((float(id_a) ** 2) * float(rds_ohm), 4)
        tj_c = round(float(ta_c) + p_loss_w * float(r_theta_ja), 2)
        return {
            "ok": True,
            "p_loss_w": p_loss_w,
            "tj_c": tj_c,
            "within_derated_limit": tj_c <= 150.0,
            "within_silicon_limit": tj_c <= 175.0,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def rank_maintenance_priority(workdir: Path, records: list[dict]) -> dict:
    """Classify valid telemetry records into CRITICAL, WARNING, or NOMINAL priority."""
    try:
        del workdir  # Uniform TOOL_REGISTRY(workdir, **args) signature.
        if not isinstance(records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected list of telemetry records."}
        ranked = []
        for row in records:
            if not isinstance(row, dict) or not isinstance(row.get("node_id"), str):
                continue
            vds = row.get("vds_peak_v")
            temp = row.get("temp_c")
            bus = row.get("bus_v")
            if not all(_is_finite_number(v) for v in (vds, temp, bus)):
                continue
            breaches = []
            severity = 0.0
            if float(vds) > 100.0:
                breaches.append("overvoltage")
                severity += 40.0 + (float(vds) - 100.0)
            if float(temp) > 85.0:
                breaches.append("overtemp")
                severity += 35.0 + (float(temp) - 85.0)
            if float(bus) < 18.0:
                breaches.append("brownout")
                severity += 25.0 + (18.0 - float(bus))

            if len(breaches) >= 2 or float(vds) > 110.0 or float(temp) > 95.0:
                priority = "CRITICAL"
            elif len(breaches) == 1:
                priority = "WARNING"
            else:
                priority = "NOMINAL"

            ranked.append({
                "node_id": row["node_id"],
                "priority": priority,
                "severity": round(severity, 2),
                "breaches": breaches,
            })

        ranked.sort(key=lambda item: (-item["severity"], item["node_id"]))
        return {
            "ok": True,
            "ranked": ranked,
            "critical_nodes": [r["node_id"] for r in ranked if r["priority"] == "CRITICAL"],
            "warning_nodes": [r["node_id"] for r in ranked if r["priority"] == "WARNING"],
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_telemetry": read_telemetry,
    "query_specs": query_specs,
    "write_report": write_report,
    "compute_mosfet_power_loss": compute_mosfet_power_loss,
    "rank_maintenance_priority": rank_maintenance_priority,
}
