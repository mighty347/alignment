from copy import deepcopy
import json
from types import SimpleNamespace

import ezdxf
import numpy as np
import pandas as pd
import pytest

from brownfield.brownfield_router import BASE_CONFIG
from modules.composite_drawer import CompositeDrawer
from modules.esp_drawer import ESPDrawer
from modules.greenfield_db_repository import _build_curves_dataframe
from modules.plan_drawer import PlanDrawer
from modules.read_kml import KMLReader
from template_models import LSectionSheetTemplate


@pytest.fixture
def geometry_config():
    return {
        "project": {"mode": "brownfield"},
        "curve_band_segments": [
            {"track_type": "PROPOSED", "ts_chainage_m": 100.0, "st_chainage_m": 500.0,
             "radius_m": 700.0, "transition_length_m": 50.0},
            {"track_type": "EXISTING", "ts_chainage_m": 500.0, "st_chainage_m": 950.0,
             "radius_m": 950.0, "transition_length_m": 50.0},
        ],
        "gradient_band_segments": [
            {"track_type": "PROPOSED", "start_chainage_m": 0.0, "end_chainage_m": 500.0,
             "length_m": 500.0, "start_rl_m": 100.0, "end_rl_m": 105.0},
            {"track_type": "EXISTING", "start_chainage_m": 200.0, "end_chainage_m": 800.0,
             "length_m": 600.0, "start_rl_m": 105.0, "end_rl_m": 102.0},
        ],
    }


def test_renamed_bands_render_existing_and_proposed_geometry_in_separate_rows(geometry_config):
    template = LSectionSheetTemplate.model_validate({
        "id": "brownfield-template", "name": "Brownfield template", "corridorType": "doubling",
        "dataBands": [
            {"key": "diagram-a", "label": "Diagram A", "sourceType": "horizontal_alignment",
             "curveStyle": "trapezoid", "heightMm": 20.0},
            {"key": "diagram-b", "label": "Diagram B", "sourceType": "gradient",
             "gradientStyle": "stepped"},
        ],
    })
    drawer = ESPDrawer(geometry_config, template=template)
    chainages = np.arange(0.0, 1001.0, 20.0)
    levels = np.full_like(chainages, 100.0)

    bands = drawer.resolve_active_bands(chainages, levels, levels)
    assert [(b["id"], b["track_type"], b["render_style"]) for b in bands] == [
        ("hgeom", "PROPOSED", "trapezoid"),
        ("hgeom", "EXISTING", "trapezoid"),
        ("vgeom", "PROPOSED", "stepped"),
        ("exg_vgeom", "EXISTING", "stepped"),
    ]
    assert [band["height_mm"] for band in bands] == [20.0, 20.0, 18.0, 18.0]

    drawing = ezdxf.new().modelspace()
    drawer._draw_data_rows(drawing, chainages, levels, levels, 0.0, 100.0, 200.0, 45.0, 180.0)
    labels = [(entity.dxf.text, entity.dxf.color) for entity in drawing.query("TEXT")]
    for label, expected_color in (
        ("R 700  CL 300.0", drawer.COL_RED),
        ("R 950  CL 350.0", drawer.COL_BLACK),
        ("RISE 1 IN 100  L=500.00", drawer.COL_RED),
        ("FALL 1 IN 200  L=600.00", drawer.COL_BLACK),
    ):
        assert [color for text, color in labels if text == label] == [expected_color]


def test_explicit_existing_bands_keep_their_own_styles(geometry_config):
    template = LSectionSheetTemplate.model_validate({
        "id": "brownfield-template", "name": "Brownfield template", "corridorType": "doubling",
        "dataBands": [
            {"key": "hgeom", "label": "Horizontal geometry", "curveStyle": "trapezoid"},
            {"key": "gradient", "label": "Gradient", "gradientStyle": "stepped"},
            {"key": "track-curve", "label": "Track curve", "trackType": "EXISTING",
             "curveStyle": "full_circular"},
            {"key": "existing_gradient", "label": "Existing gradient", "gradientStyle": "diagonal"},
        ],
    })
    drawer = ESPDrawer(geometry_config, template=template)
    levels = np.array([100.0, 101.0])

    bands = drawer.resolve_active_bands(np.array([0.0, 1000.0]), levels, levels)

    assert [(b["label"], b["render_style"]) for b in bands] == [
        ("PROPOSED HORIZONTAL GEOMETRY", "trapezoid"),
        ("PROPOSED VERTICAL GEOMETRY", "stepped"),
        ("Track curve", "full_circular"),
        ("Existing gradient", "diagonal"),
    ]


def test_greenfield_keeps_generic_geometry_bands(geometry_config):
    geometry_config["project"]["mode"] = "greenfield"
    drawer = ESPDrawer(geometry_config)
    levels = np.array([100.0, 101.0])

    bands = drawer.resolve_active_bands(np.array([0.0, 1000.0]), levels, levels)

    assert [b["id"] for b in bands if b["is_geom"]] == ["vgeom", "hgeom"]


def test_track_centre_labels_follow_the_same_stations_as_proposed_rail():
    template = LSectionSheetTemplate.model_validate({
        "id": "track-centre", "name": "Track centre template", "corridorType": "doubling",
        "dataBands": [
            {"key": "track_center", "label": "Track Centre"},
            {"key": "prl", "label": "Proposed Rail Level"},
            {"key": "survey_note", "label": "Survey Note"},
        ],
    })
    drawer = ESPDrawer({"chainage": {"interval_m": 25.0}}, template=template)
    chainages = np.arange(0.0, 101.0, 20.0)
    levels = np.full_like(chainages, 100.0)
    profile = pd.DataFrame({
        "chainage_m": chainages,
        "trackCenter": ["5.300", "5.400", None, "5.600", "5.700", "5.800"],
        "survey_note": [f"NOTE {index}" for index in range(len(chainages))],
    })

    drawing = ezdxf.new().modelspace()
    drawer._draw_data_rows(
        drawing, chainages, levels, levels, 100.0, 100.0, 20.0, 45.0, 180.0, profile_df=profile,
    )

    custom_texts = list(drawing.query('TEXT[layer=="DATA_BLACK"]'))
    track_centres = [entity for entity in custom_texts if not entity.dxf.text.startswith("NOTE")]
    proposed_rail = list(drawing.query('TEXT[layer=="DATA_RED"]'))
    assert [entity.dxf.text for entity in track_centres] == ["5.300", "5.400", "5.500", "5.600", "5.700", "5.800"]
    assert [entity.dxf.align_point.x for entity in track_centres] == [
        entity.dxf.align_point.x for entity in proposed_rail
    ]
    assert [entity.dxf.text for entity in custom_texts if entity.dxf.text.startswith("NOTE")] == ["NOTE 0", "NOTE 5"]


def test_curve_callouts_use_imported_tangent_and_speed_when_available():
    curve = {
        "curveNo": "Curve #3", "trackType": "THIRD", "startChainage": "4318.560", "endChainage": "4476.310",
        "radiusM": 7500, "degree": 0.23, "deflectionDeg": 0.98, "lengthM": 157.75,
        "transitionLengthM": 30, "cantMm": 30, "speedKmph": "110.00",
    }
    notes = json.dumps({"excelCurveTangents": [{**curve, "tangentLengthM": 63.87654440627847}]})
    legacy = {**curve, "curveNo": "Curve #4", "startChainage": 4500, "endChainage": 4657.75, "speedKmph": None}
    curves = _build_curves_dataframe([curve, legacy], g_value_m=1750, version_notes=notes)
    ips = CompositeDrawer._hgeom_from_curve_band_segments(curves.to_dict("records"), None).ip_dataframe
    assert ips["tangent_length_m"].tolist() == [63.877, 79.142]

    reused_number = {**curve, "radiusM": 7600}
    assert pd.isna(_build_curves_dataframe([reused_number], 1750, notes).iloc[0]["tangent_length_m"])

    drawing = ezdxf.new().modelspace()
    drawer = PlanDrawer(BASE_CONFIG)
    drawer._draw_curve_callouts(drawing, ips, lambda ch: (ch, 0.0, 0.0), 4200, 4800, 1.0)
    labels = [entity.plain_text() for entity in drawing.query('MTEXT[layer=="CURVE_CALLOUT"]')]
    assert "CL = 157.750 m. TL = 63.877 m." in labels
    assert "Ca = 30.00 mm Vmax = 110 kmph" in labels
    assert "CL = 157.750 m. TL = 79.142 m." in labels
    assert "Ca = 30.00 mm Vmax = 130 kmph" in labels


@pytest.mark.parametrize(
    ("length", "template_size", "expected_size"),
    [
        (1000.0, None, (473.0, 915.0)),
        (1000.0, (1189.0, 841.0), (1189.0, 841.0)),
        (1000.0, (841.0, 594.0), (841.0, 594.0)),
        (5000.0, (1189.0, 841.0), (1295.0, 841.0)),
    ],
)
def test_brownfield_uses_template_sheet_sizing(geometry_config, tmp_path, length, template_size, expected_size):
    config = deepcopy(BASE_CONFIG)
    config.update(geometry_config)
    config["paths"] = {"outputs_dir": str(tmp_path)}
    config["drawing"].update(auto_scale_to_ground_meters=False, modelspace_scale_factor=1.0)
    kml_path = tmp_path / "proposed.kml"
    kml_path.write_text(
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Placemark><LineString>'
        '<coordinates>87.755,21.785,18 87.785,21.785,18 87.815,21.785,18</coordinates>'
        '</LineString></Placemark></kml>',
        encoding="utf-8",
    )
    alignment = KMLReader(config).read(kml_path)
    profile = pd.DataFrame({
        "chainage_m": np.arange(0.0, length + 1.0, 20.0), "elevation_m": 100.0, "formation_level_m": 101.0,
    })
    template = None
    if template_size:
        template = {
            "id": "brownfield-template", "name": "Saved template", "corridorType": "doubling",
            "sheetWidthMm": template_size[0], "sheetHeightMm": template_size[1],
            "planViewport": {"w": 620.0, "h": 200.0},
            "profileViewport": {"w": 620.0, "y": 280.0, "h": 130.0},
            "dataBands": [
                {"key": "hgeom", "label": "Curve", "trackType": "PROPOSED", "curveStyle": "trapezoid"},
                {"key": "vgeom", "label": "Proposed Gradient", "trackType": "PROPOSED", "gradientStyle": "flat"},
                {"key": "existing_gradient", "label": "Existing Gradient", "gradientStyle": "stepped"},
            ],
        }

    result = CompositeDrawer(config, template=template).draw_composite(
        alignment, None, SimpleNamespace(profile_dataframe=profile),
    )

    sheet_path, = result.dxf_paths
    drawing = ezdxf.readfile(sheet_path).modelspace()
    sheet_outline, plan_outline, *_ = drawing.query('LWPOLYLINE[layer=="SHEET_BORDER"]')
    sheet_x, sheet_y = zip(*sheet_outline.get_points("xy"))
    plan_x, plan_y = zip(*plan_outline.get_points("xy"))
    band_lines = drawing.query('LINE[layer=="DATA_BORDER"]')
    band_bottom = min(min(line.dxf.start.y, line.dxf.end.y) for line in band_lines)
    band_top = max(max(line.dxf.start.y, line.dxf.end.y) for line in band_lines)

    assert min(sheet_y) < band_bottom < band_top < min(plan_y) < max(plan_y) < max(sheet_y)
    assert max(plan_x) - min(plan_x) == pytest.approx(length / 5.0)
    assert (max(sheet_x) - min(sheet_x), max(sheet_y) - min(sheet_y)) == expected_size

    if template_size:
        curve_labels = [entity.dxf.text for entity in drawing.query('TEXT[layer=="HGEOM"]')]
        assert "R 700  CL 300.0" in curve_labels
