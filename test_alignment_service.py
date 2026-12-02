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


def test_clamp_cant_to_excess_limit_matches_user_formula():
    """Verify clamp_cant_to_excess_limit matches calculate_cant(r) and keeps Ce < 75 mm strictly."""
    from horizontal.curve_solver import clamp_cant_to_excess_limit

    for r in (200.0, 450.0, 650.0, 700.0, 1000.0, 1400.0, 1700.0, 1750.0, 1800.0, 2000.0, 2010.0, 2050.0, 2500.0, 3500.0):
        c_goods = 13.76 * (65.0 * 65.0) / r
        ca = clamp_cant_to_excess_limit(160.0, c_goods, max_cant_excess_mm=75.0, step_mm=5.0)
        ce = ca - c_goods
        assert ce <= 75.0
        assert ca % 5.0 == 0.0
        # Increasing by 5mm would reach or exceed the 75mm limit (or exceed 160mm cap)
        assert ca == 160.0 or (ca + 5.0 - c_goods) >= 75.0

    # Exact step boundary: if c_goods=80 => 160-80=80 (>75), diff=5 -> rem=2 -> drops by 10mm to 150 (Ce=70 < 75)
    assert clamp_cant_to_excess_limit(160.0, 80.0, max_cant_excess_mm=75.0, step_mm=5.0) == 150.0


def test_curve_solver_cant_excess_and_permissible_speed_schedule():
    """Verify HorizontalCurveSolver enforces Ce <= 75 mm and computes exact IR Prop.Curve List Ca & Vmax."""
    from horizontal.curve_solver import CurveDirection, HorizontalCurveSolver

    solver = HorizontalCurveSolver()
    cases = [
        # (radius_m, design_speed_kmh, expected_ca_mm, expected_vmax_kmh)
        (450.0, 160.0, 160.0, 85.0),
        (700.0, 160.0, 155.0, 105.0),
        (1400.0, 160.0, 115.0, 135.0),
        (1400.0, 135.0, 115.0, 135.0),
        (1750.0, 160.0, 105.0, 150.0),
        (1800.0, 160.0, 105.0, 150.0),
        (1800.0, 140.0, 105.0, 140.0),
        (2000.0, 160.0, 100.0, 155.0),
        (2010.0, 160.0, 100.0, 160.0),
        (2050.0, 160.0, 100.0, 160.0),
        (2500.0, 160.0, 80.0, 160.0),
        (3500.0, 160.0, 60.0, 160.0),
        (1400.0, 100.0, 100.0, 100.0),
    ]
    for idx, (radius_m, speed_kmh, exp_ca, exp_vmax) in enumerate(cases, start=1):
        res = solver.solve_curve(
            curve_id=f"C{idx}",
            pi_chainage=2500.0,
            deflection_angle_deg=22.0,
            direction=CurveDirection.RIGHT,
            radius_m=radius_m,
            speed_kmh=speed_kmh,
            bound_transition=True,
        )
        assert res.cant_actual_mm == exp_ca
        assert res.max_permissible_speed_kmh == exp_vmax
        assert res.cant_excess_mm is not None and res.cant_excess_mm <= 75.0
        assert res.cant_deficiency_mm <= 75.5


def test_horizontal_geometry_cant_excess_limit():
    """Verify HorizontalGeometry shared solver keeps Ce <= 75 mm and Vmax accurate across tricky radii."""
    from modules.horizontal_geometry import HorizontalGeometry

    hg = HorizontalGeometry({"railway": {"design_speed": 160.0, "equil_speed": 120.0, "goods_speed": 65.0}})
    for radius_m, exp_ca, exp_vmax in [
        (700.0, 155.0, 105.0),
        (1400.0, 115.0, 135.0),
        (1700.0, 105.0, 145.0),
        (2000.0, 100.0, 155.0),
        (2050.0, 100.0, 160.0),
        (2500.0, 80.0, 160.0),
        (3500.0, 60.0, 160.0),
    ]:
        _deg, ca, vmax, cd, ce = hg._solve_curve_cant_and_speed(radius_m)
        assert ca == exp_ca
        assert vmax == exp_vmax
        assert ce <= 75.0
        assert cd <= 75.5


