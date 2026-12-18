"""
Standalone synthetic tests for the Greenfield Composite Microservice (greenfield/).
Runs completely independently of plan_profile_generator/ with zero live DB or S3.
"""
from __future__ import annotations

import io
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, Optional

import ezdxf
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

_ALIGN_ROOT = Path(__file__).resolve().parent.parent
if str(_ALIGN_ROOT) not in sys.path:
    sys.path.insert(0, str(_ALIGN_ROOT))

import main as gf_main
from brownfield import brownfield_router as bf_router
from greenfield import greenfield_router as gf_router
from modules.esp_drawer import ESPDrawer
from modules.greenfield_db_repository import (
    GreenfieldDBBundle,
    GreenfieldProjectMeta,
    GreenfieldVersionMeta,
    SheetWriteRecord,
    VersionNotFoundError,
)
from template_models import GeometryBandStyles, LSectionSheetTemplate


def test_unrecognized_optional_dxf_styles_fall_back() -> None:
    styles = GeometryBandStyles.model_validate({"curveStyle": "", "gradientStyle": "unknown-style"})
    assert styles.model_dump(exclude_none=True) == {}

    template = LSectionSheetTemplate.model_validate({
        "id": "test-template", "name": "Test Template", "curveStyle": "unknown-style",
        "profileViewport": {"curveStyle": "unknown-style", "gradientStyle": "RDSO Sheet (PDF style)"},
    })
    assert template.curve_style is None
    assert template.profile_viewport.curve_style is None
    assert template.profile_viewport.gradient_style == "rdso_pdf"


@pytest.mark.parametrize(
    ("viewport_styles", "expected_styles"),
    [
        ({"curveStyle": "rdso_pdf", "gradientStyle": "rdso_pdf"}, ["rdso_transition", "stepped", "rdso_pdf"]),
        ({}, ["rdso_transition", "stepped", "rdso_slope"]),
    ],
)
def test_greenfield_dxf_resolves_styles_for_each_band(
    viewport_styles: dict[str, str], expected_styles: list[str],
) -> None:
    template = LSectionSheetTemplate.model_validate({
        "id": "test-template",
        "name": "Test Template",
        "profileViewport": viewport_styles,
        "dataBands": [
            {"key": "horizontal_geometry", "label": "Horizontal geometry", "renderStyle": "rdso"},
            {"key": "proposed_gradient", "label": "Proposed gradient", "renderStyle": "rdso"},
            {"key": "existing_gradient", "label": "Existing gradient"},
        ],
    })
    drawer = ESPDrawer({
        "custom_bands_explicit": True,
        "custom_bands": [
            {"id": "horizontal_geometry", "title": "Horizontal geometry", "renderStyle": "rdso"},
            {"id": "Proposed-Gradient", "title": "Proposed gradient", "renderStyle": "stepped"},
        ],
    }, template=template)
    levels = np.array([100.0, 101.0])
    bands = drawer.resolve_active_bands(
        np.array([0.0, 20.0]), levels, levels,
        ip_df=pd.DataFrame({"chainage_m": [10.0]}),
        profile_df=pd.DataFrame({"chainage_m": [0.0, 20.0], "existing_rail_level_m": levels}),
    )
    assert [
        band.get("render_style", "rdso_slope") for band in bands
    ] == expected_styles


@pytest.mark.parametrize(
    ("selection", "canonical", "arcs", "polylines", "solids"),
    [
        ("transition-circular-arc", "rdso_transition", 0, 3, 0),
        ("rdso_sheet", "rdso_pdf", 0, 3, 0),
        ("circular-only", "full_circular", 0, 1, 0),
        ("trapezoid", "trapezoid", 0, 0, 0),
        ("transition-block", "block_envelope", 0, 2, 2),
        ("arc", "arc", 0, 0, 0),
        ("minimal", "minimal_line", 0, 0, 0),
        ("sloped_transition", "sloped_transition", 1, 0, 0),
    ],
)
def test_selected_curve_style_renders_expected_geometry(
    selection: str, canonical: str, arcs: int, polylines: int, solids: int,
) -> None:
    assert GeometryBandStyles(curveStyle=selection).curve_style == canonical
    template = LSectionSheetTemplate.model_validate({
        "id": "test-template", "name": "Test Template",
        "dataBands": [{"key": "hgeom", "label": "Horizontal Geometry", "curveStyle": selection}],
        "sidebar": {"lsectionDesignOptions": {
            "bandCurveStyle": "minimal", "showCurveDetailBox": selection != "circular-only",
        }},
    })
    drawer = ESPDrawer({}, template=template)
    curves = pd.DataFrame([{
        "chainage_m": 600.0, "radius_m": 700.0, "curve_length_m": 600.0, "tangent_length_m": 300.0,
        "transition_length_m": 100.0, "circular_curve_length_m": 400.0, "direction": "RIGHT",
    }])
    chainages = np.arange(0.0, 1501.0, 20.0)
    levels = np.full(len(chainages), 100.0)
    band, = drawer.resolve_active_bands(chainages, levels, levels, ip_df=curves)
    assert band["render_style"] == canonical
    drawing = ezdxf.new().modelspace()
    drawer._draw_horizontal_geometry_row(drawing, curves, 0.0, 20.0, 300.0, style=band["render_style"])
    assert len(drawing.query("ARC")) == arcs
    assert len(drawing.query("LWPOLYLINE")) == polylines
    assert len(drawing.query("SOLID")) == solids
    lines = list(drawing.query("LINE"))
    if selection in ("trapezoid", "arc"):
        top, = [line for line in lines if line.dxf.start.x == 80.0 and line.dxf.end.x == 160.0]
        assert top.dxf.start.y == top.dxf.end.y > 11.0
        if selection == "trapezoid":
            assert {line.dxf.start.x for line in lines if line.dxf.start.x == line.dxf.end.x} == {80.0, 160.0}
    if selection == "minimal":
        assert {line.dxf.start.x for line in lines if line.dxf.start.x == line.dxf.end.x} == {60.0, 180.0}
    if selection in ("rdso_sheet", "transition-circular-arc", "circular-only"):
        point_counts = [len(entity) for entity in drawing.query("LWPOLYLINE")]
        assert point_counts == {
            "rdso_sheet": [17, 25, 17],
            "transition-circular-arc": [13, 21, 13],
            "circular-only": [29],
        }[selection]


@pytest.mark.parametrize(
    ("selection", "canonical", "diagonal", "step", "pvi"),
    [
        ("rdso-pvi-diamond", "rdso_slope", True, False, True),
        ("rdso_sheet", "rdso_pdf", True, False, True),
        ("diagonal", "diagonal", True, False, False),
        ("stepped", "stepped", False, True, False),
        ("flat", "flat_label", False, False, False),
    ],
)
def test_selected_gradient_style_renders_expected_geometry(
    selection: str, canonical: str, diagonal: bool, step: bool, pvi: bool,
) -> None:
    assert GeometryBandStyles(gradientStyle=selection).gradient_style == canonical
    template = LSectionSheetTemplate.model_validate({
        "id": "test-template", "name": "Test Template",
        "dataBands": [{"key": "vgeom", "label": "Vertical Geometry"}],
        "sidebar": {"lsectionDesignOptions": {"bandGradientStyle": selection}},
    })
    drawer = ESPDrawer({}, template=template)
    vips = pd.DataFrame({"chainage_m": [0.0, 1000.0], "elevation_m": [100.0, 105.0]})
    chainages = np.arange(0.0, 1001.0, 20.0)
    levels = np.full(len(chainages), 100.0)
    band, = drawer.resolve_active_bands(chainages, levels, levels, vip_df=vips)
    assert band["render_style"] == canonical
    drawing = ezdxf.new().modelspace()
    drawer._draw_vertical_geometry_row(drawing, vips, 0.0, 20.0, 200.0, style=band["render_style"])
    lines = list(drawing.query("LINE"))
    assert any(line.dxf.start.x != line.dxf.end.x and line.dxf.start.y != line.dxf.end.y for line in lines) == diagonal
    assert any(line.dxf.start.x == line.dxf.end.x == 100.0 for line in lines) == step
    assert bool(drawing.query("LWPOLYLINE")) == pvi
    assert any(text.dxf.rotation for text in drawing.query("TEXT") if text.dxf.text.startswith("LENGTH=")) == (
        selection == "rdso_sheet"
    )
    if selection in ("diagonal", "stepped", "flat"):
        dividers = {line.dxf.start.x for line in lines if line.dxf.color == drawer.COL_GREY}
        assert dividers == {0.0, 200.0}
        assert any(text.dxf.text == "CH 0 FL 100.000" and text.dxf.rotation == 90 for text in drawing.query("TEXT"))
    if selection == "diagonal":
        diagonal_line, = [line for line in lines if line.dxf.start.x != line.dxf.end.x]
        assert (diagonal_line.dxf.start.y, diagonal_line.dxf.end.y) == (3.5, 18.5)


def test_request_styles_without_template() -> None:
    drawer = ESPDrawer({"drawing": {"curveStyle": "full_circular", "gradientStyle": "stepped"}})
    levels = np.array([100.0, 101.0])
    bands = drawer.resolve_active_bands(np.array([0.0, 20.0]), levels, levels,
                                        ip_df=pd.DataFrame({"chainage_m": [10.0]}))
    styles = {band["id"]: band.get("render_style") for band in bands}
    assert styles["hgeom"] == "full_circular"
    assert styles["vgeom"] == "stepped"


def test_dxf_keeps_saved_gradient_boundaries_and_labels() -> None:
    drawer = ESPDrawer({"gradient_band_segments": [
        {"start_chainage_m": 0.0, "end_chainage_m": 100.0, "length_m": 100.0,
         "start_rl_m": 100.0, "end_rl_m": 101.0, "track_type": "PROPOSED"},
        {"start_chainage_m": 100.0, "end_chainage_m": 200.0, "length_m": 100.0,
         "start_rl_m": 101.0, "end_rl_m": 102.0, "track_type": "PROPOSED"},
    ]})
    drawing = ezdxf.new().modelspace()
    drawer._draw_vertical_geometry_row(
        drawing, None, 0.0, 20.0, 40.0,
        style=GeometryBandStyles(gradientStyle="diagonal").gradient_style,
    )
    boundaries = [line.dxf.start.x for line in drawing.query("LINE") if line.dxf.color == drawer.COL_GREY]
    assert boundaries == [0.0, 20.0, 40.0]
    labels = [entity.dxf.text for entity in drawing.query("TEXT")]
    assert labels.count("RISE 1 IN 100  L=100.00") == 2
    assert "CH 100 FL 101.000" in labels


def test_second_proposed_gradient_keeps_the_canvas_default() -> None:
    template = LSectionSheetTemplate.model_validate({
        "id": "test-template", "name": "Test Template",
        "sidebar": {"lsectionDesignOptions": {"bandGradientStyle": "diagonal"}},
        "dataBands": [
            {"key": "proposed_gradient", "label": "Proposed Gradient"},
            {"key": "proposed_gradient_2", "label": "Second Proposed Gradient"},
        ],
    })
    drawer = ESPDrawer({}, template=template)
    levels = np.array([100.0, 101.0])
    bands = drawer.resolve_active_bands(np.array([0.0, 20.0]), levels, levels)
    assert [band["render_style"] for band in bands] == ["diagonal", "rdso_slope"]


def _build_bundle(
    version_id: str,
    verification_status: str = "PASS",
    warnings: Optional[list[str]] = None,
) -> GreenfieldDBBundle:
    ls_id = str(uuid.uuid4())
    proj_id = str(uuid.uuid4())
    return GreenfieldDBBundle(
        project_meta=GreenfieldProjectMeta(
            project_id=proj_id,
            project_name="Kanti - Egra Greenfield BG",
            railway_zone="South Eastern Railway",
            division="Kharagpur",
            line_type="GREENFIELD",
            gauge="BG",
            lsection_id=ls_id,
            start_chainage_m=0.0,
            end_chainage_m=5000.0,
        ),
        version_meta=GreenfieldVersionMeta(
            version_id=version_id,
            lsection_id=ls_id,
            name="V1",
            status="DRAFT",
            band_headers=[
                {"id": "egl", "title": "Ground Level (M)", "source_column": "elevation_m", "height_mm": 18.0}
            ],
            alignment_kml_url="s3://demo-bucket/alignment.kml",
            topo_kml_url=None,
            dxf_url=None,
        ),
        band_points_df=pd.DataFrame([
            {"chainage_m": 0.0, "elevation_m": 16.4, "formation_level_m": 18.0, "proposed_rail_level_m": 18.762},
            {"chainage_m": 2500.0, "elevation_m": 15.8, "formation_level_m": 18.5, "proposed_rail_level_m": 19.262},
            {"chainage_m": 5000.0, "elevation_m": 17.0, "formation_level_m": 19.0, "proposed_rail_level_m": 19.762},
        ]),
        curves_df=pd.DataFrame([
            {
                "curve_no": "C-01",
                "track_type": "PROPOSED",
                "track_name": "Main Line",
                "ts_chainage_m": 1000.0,
                "sc_chainage_m": 1080.0,
                "cs_chainage_m": 1420.0,
                "st_chainage_m": 1500.0,
                "total_length_m": 500.0,
                "circular_length_m": 340.0,
                "transition_length_m": 80.0,
                "radius_m": 1750.0,
                "degree": 1.0,
                "deflection_deg": 12.5,
                "cant_mm": 75.0,
                "direction": "RIGHT",
            }
        ]),
        gradients_df=pd.DataFrame([
            {
                "seg_no": 1,
                "start_chainage_m": 0.0,
                "end_chainage_m": 5000.0,
                "length_m": 5000.0,
                "slope_ratio": 200.0,
                "direction": "RISING",
                "start_rl_m": 18.0,
                "end_rl_m": 43.0,
                "vpi_chainage_m": 5000.0,
                "vpi_elevation_m": 43.0,
                "vc_length_m": 100.0,
            }
        ]),
        stations_df=pd.DataFrame([
            {"name": "KANTI", "chainage_m": 500.0, "location_km": 0.5, "station_class": "B"}
        ]),
        bridges_df=pd.DataFrame([
            {
                "Bridge No": "BR-01",
                "Bridge Name": "Canal Bridge",
                "Chainage": 2200.0,
                "Bridge Type": "Minor Bridge",
                "Status": "PROPOSED",
                "Bed Level": 12.0,
                "HFL": 14.5,
                "Rail Level": 19.262,
                "Formation Level": 18.5,
            }
        ]),
        warnings=warnings or [],
        verification_status=verification_status,
    )


@pytest.mark.parametrize("route", ["brownfield", "greenfield"])
def test_preview_dxf_draws_all_saved_brownfield_tracks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route: str,
) -> None:
    version_id = str(uuid.uuid4())
    bundle = _build_bundle(version_id)
    bundle.project_meta.line_type = "BROWNFIELD"
    bundle.project_meta.end_chainage_m = 8000.0
    bundle.band_points_df["chainage_m"] = [0.0, 4000.0, 8000.0]
    bundle.band_points_df["pfl_4th_m"] = [18.4, 18.9, 19.4]
    repo = SimpleNamespace(load_version_bundle=lambda _version_id: bundle)
    preview_root = tmp_path / "previews"
    preview_root.mkdir()
    track_paths = []
    for idx, track_type in enumerate(("EXISTING", "EXISTING", "THIRD", "FOURTH")):
        path = tmp_path / f"track_{idx}.kml"
        latitude = 22.0 + idx * 0.00005
        path.write_text(
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark><LineString>'
            f'<coordinates>87.5,{latitude},0 87.59,{latitude},0</coordinates>'
            '</LineString></Placemark></Document></kml>',
            encoding="utf-8",
        )
        track_paths.append(path)
        bundle.version_meta.track_kmls.append({"trackType": track_type, "kmlUrl": str(path)})
    bundle.version_meta.alignment_kml_url = str(track_paths[2])

    monkeypatch.setattr(gf_router, "_create_repository", lambda _cfg: repo)
    monkeypatch.setattr(bf_router, "_create_repository", lambda _cfg: repo)
    monkeypatch.setattr(bf_router, "TemporaryDirectory", lambda **kwargs: TemporaryDirectory(dir=preview_root, **kwargs))
    monkeypatch.setattr(bf_router, "BASE_CONFIG", {
        **bf_router.BASE_CONFIG,
        "osm_postgis": {"enabled": False},
        "bridge_validation": {"enabled": False},
    })
    make_drawer = bf_router._create_composite_drawer
    sheet_counts = []

    def record_sheets(config: dict[str, Any], template: Any) -> Any:
        drawer = make_drawer(config, template=template)
        generate = drawer.generate_from_inputs

        def generate_preview(**kwargs: Any) -> dict[str, Any]:
            result = generate(**kwargs)
            sheet_counts.append(len(result["composite_result"].dxf_paths))
            return result

        return SimpleNamespace(generate_from_inputs=generate_preview)

    monkeypatch.setattr(bf_router, "_create_composite_drawer", record_sheets)
    app = FastAPI()
    app.include_router(bf_router.router)
    app.include_router(gf_router.router)
    with TestClient(app) as client:
        response = client.post(f"/api/v1/{route}/composite/preview-dxf", json={
            "version_id": version_id,
            "template": {"id": "test-template", "name": "Preview template", "corridorType": "brownfield"},
        })
        full_sheet = client.post(f"/api/v1/{route}/composite/preview-dxf", json={
            "version_id": version_id,
            "preview_sheet_index": 2,
            "template": {
                "id": "saved-brownfield", "name": "Saved template", "corridorType": "quadrupling",
                "sheetWidthMm": 841, "sheetHeightMm": 594,
                "planViewport": {"x": 20, "y": 20, "w": 630, "h": 200},
                "profileViewport": {"x": 20, "y": 225, "w": 630, "h": 180},
                "dataBands": [{"key": "chainage", "label": "Chainage", "heightMm": 8}],
                "sidebar": {
                    "bandsViewport": {"x": 20, "y": 420, "w": 630, "h": 35},
                    "boxes": [{"kind": "text", "x": 663, "y": 35, "w": 150, "h": 35, "text": "SAVED SIDEBAR"}],
                },
            },
        })

    assert response.status_code == 200, response.text
    assert response.json()["versionId"] == version_id
    drawing = ezdxf.read(io.StringIO(response.json()["dxfContent"], newline=None))
    layers = {entity.dxf.layer for entity in drawing.modelspace()}
    assert {"ALIGNMENT", "EXISTING_TRACK_UP", "EXISTING_TRACK_DN", "PROPOSED_4TH_TRACK", "PROFILE_4TH_TRACK"} <= layers
    assert full_sheet.status_code == 200, full_sheet.text
    sheet = full_sheet.json()["sheet"]
    assert (sheet["index"], sheet["count"], sheet["widthMm"], sheet["heightMm"]) == (2, 3, 841, 594)
    full_drawing = ezdxf.read(io.StringIO(full_sheet.json()["dxfContent"], newline=None))
    assert any(entity.dxf.text == "SAVED SIDEBAR" for entity in full_drawing.modelspace().query("TEXT"))
    assert sheet_counts == [1, 1]
    assert not list(preview_root.iterdir())


@dataclass
class _FakeCompositeResult:
    dxf_path: Path
    dxf_paths: list[Path] = field(default_factory=list)
    pdf_paths: list[Path] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class _FakeStorage:
    def download_file(self, source: str, dest_path: Path) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text("<kml/>", encoding="utf-8")
        return dest_path

    def upload_file(self, local_path: Path, bucket: str, key: str) -> str:
        return f"s3://{bucket}/{key}"


class _FakeDrawer:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def generate_from_inputs(self, output_prefix: str = "composite") -> dict[str, Any]:
        out_dir = Path(self.cfg["paths"]["composite_outputs_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        dxf_p = out_dir / f"{output_prefix}_sheet_1.dxf"
        dxf_p.write_text("0\nEOF\n", encoding="utf-8")
        return {
            "composite_result": _FakeCompositeResult(
                dxf_path=dxf_p,
                dxf_paths=[dxf_p],
                pdf_paths=[],
                metadata={
                    "sheets": [
                        {
                            "sheet_index": 1,
                            "start_ch": 0.0,
                            "end_ch": 5000.0,
                            "dxf_path": str(dxf_p),
                        }
                    ]
                },
            )
        }


def test_health_and_root_endpoints() -> None:
    with TestClient(gf_main.app) as client:
        assert client.get("/health").json() == {"status": "HEALTHY"}
        root_data = client.get("/").json()
        assert root_data["status"] == "ONLINE"
        endpoints_joined = "\n".join(root_data["endpoints"])
        assert "/api/v1/alignment-studio/detect" in endpoints_joined
        assert "/api/v1/greenfield/composite/generate" in endpoints_joined
        assert "/api/v1/greenfield/composite/jobs/{job_id}" in endpoints_joined


def test_preview_endpoint_exact_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    vid = str(uuid.uuid4())
    missing_vid = str(uuid.uuid4())
    bundle = _build_bundle(vid)

    class _FakeRepo:
        def load_version_bundle(self, version_id: str) -> GreenfieldDBBundle:
            if version_id == missing_vid:
                raise VersionNotFoundError("Not found")
            return bundle

    monkeypatch.setattr(gf_router, "_create_repository", lambda cfg: _FakeRepo())

    with TestClient(gf_main.app) as client:
        assert client.get("/api/v1/greenfield/composite/preview/bad").status_code == 400
        assert client.get(f"/api/v1/greenfield/composite/preview/{missing_vid}").status_code == 404

        resp = client.get(f"/api/v1/greenfield/composite/preview/{vid}")
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == {"version_id", "ready_to_generate", "verification_status", "warnings"}
        assert body["ready_to_generate"] is True


def test_generate_and_poll_standalone_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vid = str(uuid.uuid4())
    bundle = _build_bundle(vid)
    saved_records: list[SheetWriteRecord] = []

    class _FakeRepo:
        def load_version_bundle(self, version_id: str) -> GreenfieldDBBundle:
            return bundle

        def save_generated_sheets(
            self,
            version_id: str,
            sheets: list[SheetWriteRecord],
            master_dxf_url: Optional[str] = None,
            version_status: Optional[str] = None,
            updated_by: Optional[str] = None,
        ) -> list[str]:
            saved_records.extend(sheets)
            return [str(uuid.uuid4()) for _ in sheets]

    monkeypatch.setattr(gf_router, "_create_repository", lambda cfg: _FakeRepo())
    monkeypatch.setattr(gf_router, "_create_storage_manager", lambda cfg: _FakeStorage())
    monkeypatch.setattr(gf_router, "_create_composite_drawer", lambda cfg, template=None: _FakeDrawer(cfg))
    monkeypatch.setattr(gf_router, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(gf_router, "TEMP_UPLOADS_DIR", tmp_path / "temp")

    with TestClient(gf_main.app) as client:
        r_acc = client.post(
            "/api/v1/greenfield/composite/generate",
            json={"version_id": vid, "s3_output_bucket": "esp-out", "s3_output_prefix": "gf/run"},
        )
        assert r_acc.status_code == 202
        acc = r_acc.json()
        assert set(acc.keys()) == {"job_id", "version_id", "status", "status_url", "stream_url"}

        status_data: dict[str, Any] = {}
        for _ in range(50):
            status_data = client.get(acc["status_url"]).json()
            if status_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

    assert status_data["status"] == "completed", status_data.get("error")
    assert set(status_data.keys()) == {
        "job_id",
        "version_id",
        "status",
        "progress_percent",
        "verification_status",
        "warnings",
        "sheets",
        "error",
    }
    assert len(status_data["sheets"]) == 1
    assert status_data["sheets"][0]["datum_rl_m"] == pytest.approx(10.0)
    assert status_data["sheets"][0]["dxf_url"].startswith("s3://esp-out/gf/run/")
    assert len(saved_records) == 1
    assert list((tmp_path / "outputs").glob("gf_composite_*")) == []


@pytest.mark.parametrize("use_saved_editor_styles", [False, True])
def test_greenfield_generate_returns_downloadable_dxf_from_ui_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_saved_editor_styles: bool,
) -> None:
    version_id = str(uuid.uuid4())
    bundle = _build_bundle(version_id)
    bundle.version_meta.alignment_kml_url = None

    class _FakeRepo:
        def load_version_bundle(self, version_id: str) -> GreenfieldDBBundle:
            return bundle

        def save_generated_sheets(self, **kwargs: Any) -> list[str]:
            return [str(uuid.uuid4()) for _ in kwargs["sheets"]]

    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir()
    monkeypatch.setattr(gf_router, "OUTPUTS_DIR", outputs_dir)
    monkeypatch.setattr(gf_router, "TEMP_UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(gf_router, "BASE_CONFIG", {**gf_router.BASE_CONFIG, "s3": {}})
    monkeypatch.setattr(gf_router, "_create_repository", lambda cfg: _FakeRepo())

    app = FastAPI()
    app.include_router(gf_router.router)
    app.mount("/outputs", StaticFiles(directory=outputs_dir))

    payload: dict[str, Any] = {
        "versionId": version_id,
        "generate_complete_profile": False,
        "generate_sheet_drawings": False,
    }
    if use_saved_editor_styles:
        payload["activeTemplate"] = {
            "id": "editor-template", "name": "Editor template",
            "dataBands": [
                {"key": "hgeom", "label": "Horizontal Geometry"},
                {"key": "vgeom", "label": "Vertical Geometry"},
            ],
            "sidebar": {"lsectionDesignOptions": {"bandCurveStyle": "trapezoid", "bandGradientStyle": "stepped"}},
        }
    else:
        payload.update(activeTemplate={"id": "incomplete-inline-template"}, curveStyle="RDSO Sheet (PDF style)")

    with TestClient(app) as client:
        drawings = []
        if use_saved_editor_styles:
            preview = client.post("/api/v1/greenfield/composite/preview-dxf", json=payload)
            assert preview.status_code == 200, preview.text
            drawings.append(ezdxf.read(io.StringIO(preview.json()["dxfContent"], newline=None)))

        response = client.post("/api/v1/greenfield/composite/generate", json=payload)
        assert response.status_code == 202, response.text
        job = {}
        for _ in range(200):
            job = client.get(response.json()["status_url"]).json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert job["status"] == "completed", job.get("error")

        download = client.get(job["sheets"][0]["dxf_url"])
        assert download.status_code == 200
        drawings.append(ezdxf.read(io.StringIO(download.text, newline=None)))

    for drawing in drawings:
        hgeom, vgeom = (list(drawing.modelspace().query(f'*[layer=="{name}"]')) for name in ("HGEOM", "VGEOM"))
        if use_saved_editor_styles:
            assert all(entity.dxftype() in ("LINE", "TEXT") for entity in hgeom)
            assert any(entity.dxftype() == "TEXT" and "CL 340.0" in entity.dxf.text for entity in hgeom)
            assert any(entity.dxftype() == "TEXT" and "RISE 1 IN" in entity.dxf.text for entity in vgeom)
            assert any(entity.dxftype() == "LINE" and entity.dxf.start.x == entity.dxf.end.x for entity in vgeom)
        else:
            assert sum(entity.dxftype() == "LWPOLYLINE" for entity in hgeom) >= 3


def test_generate_blocks_when_engineering_gate_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vid = str(uuid.uuid4())
    bundle = _build_bundle(
        vid,
        verification_status="FAIL",
        warnings=["FAIL: Track buildup invariant violated."],
    )

    class _FakeRepo:
        def load_version_bundle(self, version_id: str) -> GreenfieldDBBundle:
            return bundle

        def save_generated_sheets(
            self,
            version_id: str,
            sheets: list[Any],
            master_dxf_url: Optional[str] = None,
            version_status: Optional[str] = None,
            updated_by: Optional[str] = None,
        ) -> list[str]:
            return [str(uuid.uuid4()) for _ in sheets]

    monkeypatch.setattr(gf_router, "_create_repository", lambda cfg: _FakeRepo())
    monkeypatch.setattr(gf_router, "_create_storage_manager", lambda cfg: _FakeStorage())
    monkeypatch.setattr(gf_router, "_create_composite_drawer", lambda cfg, template=None: _FakeDrawer(cfg))
    monkeypatch.setattr(gf_router, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(gf_router, "TEMP_UPLOADS_DIR", tmp_path / "temp")

    with TestClient(gf_main.app) as client:
        r_acc = client.post("/api/v1/greenfield/composite/generate", json={"version_id": vid})
        assert r_acc.status_code == 202
        status_url = r_acc.json()["status_url"]

        status_data: dict[str, Any] = {}
        for _ in range(50):
            status_data = client.get(status_url).json()
            if status_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

    assert status_data["status"] == "completed"
    assert status_data["verification_status"] == "FAIL"
    assert any("Track buildup invariant violated" in w for w in status_data.get("warnings", []))
    assert len(list((tmp_path / "outputs").glob("gf_composite_*"))) == 1


def test_sheet_deleted_immediately_after_s3_upload_even_if_db_save_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vid = str(uuid.uuid4())
    bundle = _build_bundle(vid)
    uploaded_keys: list[str] = []

    class _TrackingStorage(_FakeStorage):
        def upload_file(self, local_path: Path, bucket: str, key: str) -> str:
            assert local_path.exists()
            uploaded_keys.append(key)
            return super().upload_file(local_path, bucket, key)

    class _FailingSaveRepo:
        def load_version_bundle(self, version_id: str) -> GreenfieldDBBundle:
            return bundle

        def save_generated_sheets(self, *args: Any, **kwargs: Any) -> list[str]:
            raise RuntimeError("Simulated DB error after S3 upload")

    monkeypatch.setattr(gf_router, "_create_repository", lambda cfg: _FailingSaveRepo())
    monkeypatch.setattr(gf_router, "_create_storage_manager", lambda cfg: _TrackingStorage())
    monkeypatch.setattr(gf_router, "_create_composite_drawer", lambda cfg, template=None: _FakeDrawer(cfg))
    monkeypatch.setattr(gf_router, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(gf_router, "TEMP_UPLOADS_DIR", tmp_path / "temp")

    with TestClient(gf_main.app) as client:
        r_acc = client.post(
            "/api/v1/greenfield/composite/generate",
            json={"version_id": vid, "s3_output_bucket": "esp-out", "s3_output_prefix": "gf/run"},
        )
        assert r_acc.status_code == 202
        status_url = r_acc.json()["status_url"]

        status_data: dict[str, Any] = {}
        for _ in range(50):
            status_data = client.get(status_url).json()
            if status_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

    assert status_data["status"] == "failed"
    assert len(uploaded_keys) == 1
    assert list((tmp_path / "outputs").glob("gf_composite_*")) == []
    assert list((tmp_path / "outputs").rglob("*.dxf")) == []


