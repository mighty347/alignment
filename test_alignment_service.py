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
        (450.0, 160.0, solver.max_cant_mm, 85.0),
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


def test_pi_detector_bounds_tangent_search_between_reverse_curves():
    """Verify reverse curves separated by a short (<4 segment) tangent never collapse onto one PI."""
    from geospatial.kml_ingestor import AlignmentStationPoint
    from horizontal.curve_solver import CurveDirection
    from horizontal.pi_detector import detect_pis

    # Construct stations spaced every 20m: straight -> RIGHT curve (640m) -> 60m straight (3 segs) -> LEFT curve (600m) -> straight
    pts_xy: list[tuple[float, float]] = [(0.0, float(i * 20)) for i in range(0, 15)]
    heading = math.pi / 2.0  # North (+Y) -> moving +X / +Y easily tracked
    x, y = pts_xy[-1]

    def append_steps(count: int, d_heading: float) -> None:
        nonlocal x, y, heading
        for _ in range(count):
            heading += d_heading
            x += 20.0 * math.cos(heading)
            y += 20.0 * math.sin(heading)
            pts_xy.append((x, y))

    # RIGHT turn (negative heading change): 25 steps of 20m (~500m arc)
    append_steps(25, -20.0 / 640.0)
    # Short straight between curves: ONLY 3 segments (60m) < straight_tangent_min_segments=4
    append_steps(3, 0.0)
    # LEFT turn (positive heading change): 25 steps of 20m (~500m arc)
    append_steps(25, 20.0 / 600.0)
    # Exit straight
    append_steps(15, 0.0)

    stations = []
    ch = 0.0
    for idx, (px, py) in enumerate(pts_xy):
        if idx > 0:
            ch += math.hypot(px - pts_xy[idx - 1][0], py - pts_xy[idx - 1][1])
        stations.append(
            AlignmentStationPoint(
                station_index=idx,
                chainage_m=ch,
                chainage_display=f"0+{ch:06.2f}",
                easting_m=px,
                northing_m=py,
                lon_deg=0.0,
                lat_deg=0.0,
            )
        )

    pis = detect_pis(
        stations,
        simplification_tolerance_m=5.0,
        minimum_deflection_deg=1.0,
        straight_tangent_min_segments=4,
    )
    assert len(pis) == 2
    assert pis[0].direction == CurveDirection.RIGHT
    assert pis[1].direction == CurveDirection.LEFT
    dist_between = math.hypot(pis[1].easting_m - pis[0].easting_m, pis[1].northing_m - pis[0].northing_m)
    assert dist_between > 200.0
    assert pis[1].survey_chainage_m > pis[0].survey_chainage_m


def test_detect_cleans_collinear_kml_foldback_spikes():
    """Verify /detect removes 180-deg backtracking KML spikes and still computes curves cleanly."""
    foldback_kml = b"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <Placemark>
      <name>Foldback Corridor</name>
      <LineString>
        <coordinates>
          87.750000,21.780000,0
          87.755000,21.780000,0
          87.753000,21.780000,0
          87.760000,21.780000,0
          87.765000,21.785000,0
          87.772000,21.785000,0
        </coordinates>
      </LineString>
    </Placemark>
  </Document>
</kml>
"""
    client = TestClient(app)
    resp = client.post(
        "/api/v1/alignment-studio/detect",
        files={"file": ("foldback.kml", io.BytesIO(foldback_kml), "application/vnd.google-earth.kml+xml")},
        data={"simplification_tolerance_m": "5.0", "minimum_deflection_deg": "1.0"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "curves" in body
    assert len(body["curves"]) == 2
    first = body["curves"][0]
    for key in (
        "sr_no",
        "delta",
        "radius",
        "degree",
        "tptc_1",
        "tpcc_1",
        "tpcc_2",
        "tptc_2",
        "transition_length_m",
        "circular_curve_length_m",
        "total_circular_length_m",
        "tangent_length_m",
        "cant_ca_mm",
        "speed_potential_kmph",
    ):
        assert key in first



