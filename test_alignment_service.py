"""
Unit tests for alignment microservice.
Standards: RDSO / Indian Railways BG
Tests run with pure in-memory synthetic data without external network/file dependencies.
"""
from __future__ import annotations

import io
import math
import sys
from pathlib import Path

# Ensure alignment directory is in sys.path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

import pytest
from fastapi.testclient import TestClient

from main import app
from alignment_router import _detect, router
from alignment_models import PlanProfileResponse


SYNTHETIC_KML = b"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>Synthetic Corridor</name>
    <Placemark>
      <name>Main Line Alignment</name>
      <LineString>
        <coordinates>
          87.750000,21.780000,0
          87.755000,21.782000,0
          87.760000,21.788000,0
          87.765000,21.792000,0
        </coordinates>
      </LineString>
    </Placemark>
  </Document>
</kml>
"""


def test_detect_worker_synthetic():
    """Verify _detect parses KML, detects PIs, and computes geometry."""
    res = _detect(
        data=SYNTHETIC_KML,
        is_kmz=False,
        tolerance=5.0,
        angle=0.5,
        line_index=0,
        start_chainage_m=0.0,
    )
    assert res.detected_files is not None
    det = res.detected_files
    assert det["epsg"] == 32645
    assert det["total_length_m"] > 1000.0
    assert len(det["stations"]) > 10
    assert len(det["raw_lines"]) >= 3
    assert len(det["raw_vertices"]) == 4


def test_detect_api_endpoint():
    """Verify POST /detect endpoint parses uploaded KML and returns detection results synchronously."""
    client = TestClient(app)
    response = client.post(
        "/api/v1/alignment-studio/detect",
        files={"file": ("corridor.kml", io.BytesIO(SYNTHETIC_KML), "application/vnd.google-earth.kml+xml")},
        data={"simplification_tolerance_m": "5.0", "minimum_deflection_deg": "0.5"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "detected_files" in data
    det = data["detected_files"]
    assert det["epsg"] == 32645
    assert det["total_length_m"] > 1000.0
    assert len(det["stations"]) > 0


def test_api_routes_registered():
    """Verify that the FastAPI app contains the expected endpoints."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ONLINE"
    assert any("/detect" in ep for ep in data["endpoints"])
    assert "POST /api/v1/alignment-studio/vertical/generate-formation" in data["endpoints"]


def test_curve_solver_enforces_cant_excess_limit():
    """Verify HorizontalCurveSolver never selects Ca that violates Ce <= 75 mm."""
    from horizontal.curve_solver import CurveDirection, HorizontalCurveSolver

    solver = HorizontalCurveSolver()
    for radius_m in (200.0, 450.0, 700.0, 1400.0, 1750.0, 1800.0, 2010.0, 2050.0, 3500.0):
        curve = solver.solve_curve(
            curve_id=f"R{int(radius_m)}",
            pi_chainage=2000.0,
            deflection_angle_deg=25.0,
            direction=CurveDirection.RIGHT,
            radius_m=radius_m,
            speed_kmh=160.0,
            bound_transition=True,
        )
        assert curve.cant_actual_mm <= solver.max_cant_mm
        assert curve.cant_excess_mm is not None
        assert curve.cant_excess_mm <= solver.max_cant_excess_mm
        assert not any("Cant excess" in w for w in curve.warnings)

    # Specific IR schedule & boundary rounding checks (including never rounding upward past C_goods + 75)
    ir_schedule_cases = [
        ("C1", 700.0, 22.11, 155.0, 105.0),
        ("C2", 1400.0, 22.27, 115.0, 135.0),
        ("C3", 3500.0, 4.70, 60.0, 160.0),
        ("C4", 3500.0, 4.04, 60.0, 160.0),
        ("C5", 1800.0, 59.69, 105.0, 150.0),
        ("C6", 2050.0, 24.73, 100.0, 160.0),
        ("C7", 2050.0, 24.19, 100.0, 160.0),
        ("C8", 3500.0, 16.43, 60.0, 160.0),
        ("C9", 1750.0, 56.10, 105.0, 150.0),
    ]
    for cid, rad_m, delta_deg, exp_ca, exp_vmax in ir_schedule_cases:
        res = solver.solve_curve(
            cid, 2000.0, delta_deg, CurveDirection.RIGHT, radius_m=rad_m, speed_kmh=160.0, bound_transition=True
        )
        assert res.cant_actual_mm == exp_ca
        assert res.max_permissible_speed_kmh == exp_vmax
        assert res.cant_deficiency_mm <= solver.max_cant_deficiency_mm
        assert res.cant_excess_mm is not None and res.cant_excess_mm <= solver.max_cant_excess_mm
        if res.cant_actual_mm > 0:
            inv_grad = (res.transition_length_m * 1000.0) / res.cant_actual_mm
            assert inv_grad >= 720.0
            roc_mm_s = res.cant_actual_mm / (res.transition_length_m / (res.max_permissible_speed_kmh / 3.6))
            assert roc_mm_s <= 55.0


def test_curve_solver_curve10_unbounded_and_bounded_modes():
    """Verify Curve 10 (R=2010m, Delta=1.5586deg) matches IR sheet unbounded and enforces safety limits when bounded."""
    from horizontal.curve_solver import CurveDirection, HorizontalCurveSolver

    solver = HorizontalCurveSolver()
    r10, delta10, pi10 = 2010.0, 1.5586111111111112, 2659.102880109931

    # Unbounded mode matches IR Curve 10 calculation sheet C-10 (with exact geometric tangent T = 72.343m)
    c10_unb = solver.solve_curve("C10", pi10, delta10, CurveDirection.RIGHT, radius_m=r10, speed_kmh=160.0, bound_transition=False)
    assert c10_unb.cant_actual_mm == 100.0
    assert c10_unb.max_permissible_speed_kmh == 160.0
    assert c10_unb.transition_length_m == 90.0
    assert c10_unb.cant_deficiency_mm == 75.25
    assert c10_unb.cant_excess_mm == 71.08
    assert c10_unb.tangent_length_m == 72.343

    # Bounded mode keeps Lc > 0 AND backward-enforces 1:720 gradient and <= 55 mm/s rate limits
    c10_bnd = solver.solve_curve("C10", pi10, delta10, CurveDirection.RIGHT, radius_m=r10, speed_kmh=160.0, bound_transition=True)
    assert c10_bnd.transition_length_m == 23.24
    assert c10_bnd.circular_length_m > 0.0
    assert c10_bnd.cant_actual_mm == 30.0
    assert c10_bnd.max_permissible_speed_kmh == 100.0
    assert c10_bnd.cant_deficiency_mm <= 75.0
    assert c10_bnd.cant_excess_mm is not None and c10_bnd.cant_excess_mm <= 75.0
    assert (c10_bnd.transition_length_m * 1000.0) / c10_bnd.cant_actual_mm >= 720.0
    time_s = c10_bnd.transition_length_m / (c10_bnd.max_permissible_speed_kmh / 3.6)
    assert c10_bnd.cant_actual_mm / time_s <= 55.0
    assert c10_bnd.cant_deficiency_mm / time_s <= 55.0
    assert any("Bounded transition" in w for w in c10_bnd.warnings)
    assert not any("slightly exceeds limit" in w for w in c10_bnd.warnings)

    # Zero-transition tiny deflection omits cant and keeps speed safe under Cd <= 75 mm
    c_tiny = solver.solve_curve("TINY", 2000.0, 0.3, CurveDirection.LEFT, radius_m=2010.0, speed_kmh=160.0, bound_transition=True)
    assert c_tiny.transition_length_m == 0.0
    assert c_tiny.cant_actual_mm == 0.0
    assert c_tiny.cant_excess_mm == 0.0
    assert c_tiny.cant_deficiency_mm <= 75.0
    assert c_tiny.max_permissible_speed_kmh == 100.0


def test_frontend_ui_served():
    """Verify the Frontend Studio UI HTML, CSS, and JS assets are served by FastAPI."""
    client = TestClient(app)
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json().get("ui") == "/ui"

    ui_resp = client.get("/ui")
    assert ui_resp.status_code == 200
    assert "Railway Alignment Studio" in ui_resp.text

    js_resp = client.get("/ui/static/app.js")
    assert js_resp.status_code == 200
    assert "/api/v1/alignment-studio/detect" in js_resp.text

    css_resp = client.get("/ui/static/styles.css")
    assert css_resp.status_code == 200



