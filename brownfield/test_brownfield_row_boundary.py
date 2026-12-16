from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from brownfield.brownfield_models import BrownfieldCompositeGenerateRequest, BrownfieldScope
from brownfield.brownfield_router import BASE_CONFIG, _build_brownfield_session_config
from greenfield.greenfield_router import _stage_bundle_dataframes
from modules.composite_drawer import CompositeDrawer
from modules.earthwork import Earthwork


@pytest.mark.parametrize("project_end_m, station_divisor", [(200.0, 1.0), (6000.0, 1000.0)])
def test_composite_draws_saved_row_widths_with_earthwork_fallback_disabled(tmp_path, project_end_m, station_divisor):
    bundle = SimpleNamespace(
        project_meta=SimpleNamespace(
            start_chainage_m=0.0, end_chainage_m=project_end_m, gauge="BG", project_name="Test corridor",
            railway_zone=None, division=None, project_id="test-project",
        ),
        version_meta=SimpleNamespace(band_headers=[]),
        band_points_df=pd.DataFrame({
            "chainage_m": np.array([0.0, 80.0, 160.0, 200.0]) / station_divisor,
            "landRequirement": [8.0, 8.0, 8.0, 8.0],
            "existingLandRequirement": [10.0, 10.0, 10.0, 10.0],
            "proposedLandRequirement": [15.0, 24.0, 16.0, 16.0],
        }),
        curves_df=pd.DataFrame(), gradients_df=pd.DataFrame(),
        stations_df=pd.DataFrame(), bridges_df=pd.DataFrame(),
    )
    staged = _stage_bundle_dataframes(bundle, tmp_path / "staged", 130.0)
    config = _build_brownfield_session_config(
        base_cfg=BASE_CONFIG, bundle=bundle,
        payload=BrownfieldCompositeGenerateRequest(version_id="test-version"),
        scope=BrownfieldScope.DOUBLING, session_dir=tmp_path, staged_paths=staged,
        primary_kml_path=tmp_path / "proposed.kml", topo_path=None,
    )
    assert config["railway_boundary"]["allow_earthwork_fallback"] is False

    drawer = CompositeDrawer(config)
    _, msp = drawer._setup_composite_document()
    drawer.plan_drawer.draw_plan_onto_composite_sheet(
        msp=msp, reconstructed_line=LineString([(0.0, 0.0), (200.0, 0.0)]), ip_df=None,
        start_ch=0.0, end_ch=200.0, origin_x=90.0, plan_origin_y=115.0,
        plan_bot_y=10.0, plan_top_y=220.0, draw_len_mm=200.0, sheet_width=360.0, sheet_height=300.0,
        existing_row_line=LineString([(0.0, 5.0), (200.0, 5.0)]),
    )

    lower, upper, proposed_upper, proposed_lower = msp.query('LWPOLYLINE[layer=="RAILWAY_BOUNDARY"]')
    assert all(edge.dxf.linetype == "ROW_DASHDOT" for edge in (lower, upper, proposed_upper, proposed_lower))
    assert lower.dxf.color == upper.dxf.color == drawer.plan_drawer.COL_WHITE
    assert proposed_upper.dxf.color == proposed_lower.dxf.color == drawer.plan_drawer.COL_RED
    pattern_tags = msp.doc.linetypes.get("ROW_DASHDOT").pattern_tags.tags
    assert [tag.value for tag in pattern_tags if tag.code == 49] == [37.5, -6.25, 6.25, -6.25]
    np.testing.assert_allclose(lower.get_points("xy"), [(90.0, 110.0), (290.0, 110.0)])
    np.testing.assert_allclose(upper.get_points("xy"), [(90.0, 130.0), (290.0, 130.0)])
    np.testing.assert_allclose(proposed_upper.get_points("xy"), [
        (90, 145), (170, 145), (170, 154), (250, 154), (250, 146), (290, 146),
    ])
    np.testing.assert_allclose(proposed_lower.get_points("xy"), [
        (90, 95), (170, 95), (170, 86), (250, 86), (250, 94), (290, 94),
    ])
    labels = msp.query('TEXT[layer=="RAILWAY_BOUNDARY_TEXT"]')
    assert [e.dxf.text for e in labels] == ["25 m", "34 m", "26 m"]
    assert all(e.dxf.color == drawer.plan_drawer.COL_RED for e in labels)
    drawer._apply_modelspace_scaling(msp)
    assert proposed_upper.dxf.ltscale == proposed_lower.dxf.ltscale
    assert proposed_upper.dxf.ltscale == pytest.approx(drawer.config["drawing"]["modelspace_scale_factor"])


def test_proposed_width_changes_at_saved_chainages_and_labels_each_sum_once():
    # Both inputs change at 9440, but the sum stays 50 m.
    schedule = pd.DataFrame({
        "chainage": [9400, 9440, 9460, 9500, 9640, 9700, 9760, 9800],
        "desired_la": [25, 20, 20, 20, 18, 18, 18, 60],
        "proposed_la": [25, 30, 0, 20, 15, np.nan, 28, 70],
    })
    lower, upper, proposed, labels = Earthwork.trace_row_schedule(
        schedule, lambda ch: (ch, 0, 0), 9420, 9780, 1, proposed_on_both_sides=True,
    )
    assert [label.width_m for label in labels] == [50, 40, 33, 46]
    assert [(run[0], run[-1]) for run in proposed] == [
        ((9420, 50), (9460, 50)), ((9420, -50), (9460, -50)),
        ((9500, 40), (9700, 33)), ((9500, -40), (9700, -33)),
        ((9760, 46), (9780, 46)), ((9760, -46), (9780, -46)),
    ]
    assert (9640, -20) in lower and (9640, -18) in lower
    assert (9480, 20) in upper and (9730, 18) in upper
    lower, _, proposed, _ = Earthwork.trace_row_schedule(schedule, lambda ch: (ch, 0, 0), 9760, 9800, 1)
    assert lower[-1] == (9800, -18)
    assert proposed[-1][-1] == (9800, 46)


def test_zero_existing_and_fractional_proposed_on_a_rotated_track():
    schedule = pd.DataFrame({
        "chainage": [0, 20, 40, 60], "desired_la": [0, 0, 0, 0],
        "proposed_la": [0, 0.025, 0, 0],
    })
    lower, upper, proposed, labels = Earthwork.trace_row_schedule(schedule, lambda ch: (0, ch, np.pi / 2), 0, 60, 0.2)
    assert lower == upper
    assert [label.width_m for label in labels] == [0.025]
    np.testing.assert_allclose(proposed[0], [
        (-0.005, 20), (-0.005, 25), (-0.005, 30), (-0.005, 35), (-0.005, 40),
    ])
