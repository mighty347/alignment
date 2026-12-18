from copy import deepcopy
from io import StringIO
from types import SimpleNamespace

import ezdxf
from ezdxf import bbox
from ezdxf.lldxf.tagwriter import TagCollector
import numpy as np
import pandas as pd
import pytest

from brownfield.brownfield_router import BASE_CONFIG
from modules.composite_drawer import CompositeDrawer
from modules.esp_drawer import ESPDrawer
from modules.lsection_dxf_edits import SheetDrawingEdits
from modules.read_kml import KMLReader
from template_models import LSectionSheetTemplate, SheetDrawingEdit


def saved_template():
    graphics = ezdxf.new()
    graphics.modelspace().add_line((730, 200), (790, 200), dxfattribs={"color": 3})
    stream = StringIO()
    graphics.write(stream)
    return {
        "id": "template", "name": "Saved", "sheetWidthMm": 841, "sheetHeightMm": 594,
        "sidebarWidthMm": 160,
        "planViewport": {"x": 25, "y": 25, "w": 640, "h": 168, "scale": 5000},
        "profileViewport": {"x": 30, "y": 198, "w": 630, "h": 180, "hScale": 5000, "vScale": 500, "customDatumM": 90},
        "dataBands": [
            {"key": "egl", "label": "GROUND LINE", "heightMm": 7, "valueColor": "#2456aa"},
            {"key": "chainage", "label": "CHAINAGE", "heightMm": 5},
        ],
        "sidebar": {
            "bandsViewport": {"x": 40, "y": 410, "w": 621, "h": 35},
            "drawingDxf": stream.getvalue(),
        },
    }


def test_band_overflow_does_not_increase_saved_sheet_length():
    payload = saved_template()
    payload["dataBands"][0]["heightMm"] = 40
    with pytest.raises(ValueError, match="Data bands need 10.0 mm more space"):
        LSectionSheetTemplate.model_validate(payload)
    assert payload["sheetHeightMm"] == 594


@pytest.mark.parametrize(("mode", "width", "height"), [("greenfield", 1189, 841), ("brownfield", 841, 594)])
def test_saved_sheet_geometry_matches_preview_and_fits_short_rows(tmp_path, mode, width, height):
    config = deepcopy(BASE_CONFIG)
    config["project"]["mode"] = mode
    config["paths"] = {"outputs_dir": str(tmp_path)}
    config["drawing"].update(
        generate_sheet_drawings=True, generate_complete_profile=False,
        export_pdf=False, auto_scale_to_ground_meters=False, modelspace_scale_factor=1.0,
    )
    kml = tmp_path / "alignment.kml"
    kml.write_text(
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Placemark><LineString>'
        '<coordinates>87.755,21.785,18 87.785,21.785,18</coordinates></LineString></Placemark></kml>',
        encoding="utf-8",
    )
    alignment = KMLReader(config).read(kml)
    profile = SimpleNamespace(profile_dataframe=pd.DataFrame({
        "chainage_m": np.arange(0.0, 3201.0, 20.0), "elevation_m": 100.0, "formation_level_m": 101.0,
    }))
    template = saved_template()
    template.update(sheetWidthMm=width, sheetHeightMm=height)
    output = CompositeDrawer(deepcopy(config), template=template).draw_composite(
        alignment, None, profile, output_prefix="complete",
    )
    assert output.metadata["num_sheets"] == 2
    msp = ezdxf.readfile(output.dxf_paths[0]).modelspace()
    outer = msp.query('LWPOLYLINE[layer=="SHEET_BORDER"]').first
    assert max(x for x, y in outer.get_points("xy")) == width
    assert max(y for x, y in outer.get_points("xy")) == height
    assert msp.query('TEXT[layer=="DATA_BLACK"]').first.rgb == (36, 86, 170)
    assert any(tuple(line.dxf.start) == (730, 200, 0) for line in msp.query("LINE"))
    chainage = bbox.extents(msp.query('TEXT[layer=="CHAINAGE"]'))
    assert height - 422 <= chainage.extmin.y < chainage.extmax.y <= height - 417
    ground = bbox.extents(msp.query('TEXT[layer=="DATA_BLACK"]'))
    assert height - 417 <= ground.extmin.y < ground.extmax.y <= height - 410

    config["drawing"]["preview_sheet_index"] = 2
    preview = CompositeDrawer(config, template=template).draw_composite(
        alignment, None, profile, output_prefix="preview",
    )
    assert preview.metadata["num_sheets"] == 2
    assert preview.metadata["sheets"][0]["start_ch"] == output.metadata["sheets"][1]["start_ch"]
    assert preview.metadata["sheets"][0]["datum_elev"] == 90

    def drawing_tags(path):
        drawing = ezdxf.readfile(path)
        return [[(tag.code, tag.value) for tag in TagCollector.dxftags(entity) if tag.code not in (5, 330)]
                for entity in drawing.modelspace()]

    assert drawing_tags(preview.dxf_paths[0]) == drawing_tags(output.dxf_paths[1])

    band_layout = preview.metadata["sheets"][0]["data_bands"]
    assert band_layout["rows"] == [{"templateIndex": 0, "heightMm": 7}, {"templateIndex": 1, "heightMm": 5}]
    first, end = band_layout["entityRange"]
    preview_entities = list(ezdxf.readfile(preview.dxf_path).modelspace())
    assert any(entity.dxf.layer == "PROFILE_GRID" for entity in preview_entities[:first])
    assert any(entity.dxf.layer == "CHAINAGE" for entity in preview_entities[first:end])
    assert all(entity.dxf.layer != "PROFILE_GRID" for entity in preview_entities[first:end])

    adjusted = deepcopy(template)
    adjusted["dataBands"][0]["heightMm"] = 6
    adjusted["dataBands"][1]["heightMm"] = 6
    adjusted["sidebar"]["bandsViewport"]["x"] += 5
    adjusted["sidebar"]["bandsViewport"]["y"] += 5
    edited = CompositeDrawer(deepcopy(config), template=adjusted).draw_composite(
        alignment, None, profile, output_prefix="adjusted-bands",
    )
    edited_layout = edited.metadata["sheets"][0]["data_bands"]
    assert [row["heightMm"] for row in edited_layout["rows"]] == [6, 6]
    edited_first, edited_end = edited_layout["entityRange"]
    original_tags = drawing_tags(preview.dxf_path)
    edited_tags = drawing_tags(edited.dxf_path)
    assert original_tags[:first] == edited_tags[:edited_first]
    assert original_tags[end:] == edited_tags[edited_end:]

    template["sidebar"]["previewEdits"] = {
        "view:plan": {"hidden": True}, "view:elv": {"hidden": True}, "view:hydraulic": {"hidden": True},
    }
    hidden = CompositeDrawer(config, template=template).draw_composite(
        alignment, None, profile, output_prefix="hidden",
    )
    hidden_entities = ezdxf.readfile(hidden.dxf_path).modelspace()
    assert not hidden_entities.query('TEXT[layer=="CHAINAGE"]')
    assert not hidden_entities.query('LINE[layer=="PROFILE_GRID"]')
    assert not hidden_entities.query('LWPOLYLINE[layer=="ALIGNMENT"]')
    assert any(tuple(line.dxf.start) == (730, 200, 0) for line in hidden_entities.query("LINE"))


def test_generated_table_edits_move_and_edit_only_the_selected_table():
    doc = ezdxf.new()
    drawing = doc.modelspace()
    untouched = drawing.add_line((1, 2), (3, 4))
    edits = SheetDrawingEdits(0, 5000, {
        "0.000:5000.000:table:curves": SheetDrawingEdit(dxMm=10, dyMm=-5, text={"1": "Revised"}),
        "0.000:5000.000:table:bridges": SheetDrawingEdit(hidden=True),
    })
    table_line = drawing.add_line((50, 60), (70, 60))
    cell = drawing.add_text("Original")
    cell.set_placement((55, 65))
    edits.add(drawing, 1, "table:curves", "Curves", "table")
    bridge = drawing.add_text("Bridges")
    edits.add(drawing, 3, "table:bridges", "Bridges", "table")

    assert tuple(untouched.dxf.start) == (1, 2, 0)
    assert tuple(table_line.dxf.start) == (60, 55, 0)
    assert cell.dxf.text == "Revised"
    assert tuple(cell.dxf.insert) == (65, 60, 0)
    assert not bridge.is_alive
    manifest = edits.manifest(drawing)
    assert manifest[0]["indices"] == [1, 2]
    assert manifest[0]["cells"] == {2: "1"}
    assert manifest[1]["indices"] == []


def test_profile_callout_stays_under_profile_top_and_remains_attached_when_moved():
    def profile(edits):
        drawer = ESPDrawer({"drawing": {"profile_h_scale": 5000, "profile_v_scale": 500}})
        doc = ezdxf.new()
        drawer._setup_layers(doc)
        msp = doc.modelspace()
        drawer._draw_profile_view(
            msp, np.array([0.0, 5000.0]), np.array([90.0, 90.0]), np.array([100.0, 100.0]),
            53, 240, 40, 1000, 35, max_plot_y=418, drawing_edits=edits,
            ip_df=pd.DataFrame([{"ip_index": 1, "tptc_chainage_m": 800.0}]),
        )
        return msp

    initial = SheetDrawingEdits(0, 5000, {})
    msp = profile(initial)
    part, = initial.manifest(msp)
    assert part["boundsMm"][3] <= 416.0 + 1e-6

    moved = SheetDrawingEdits(0, 5000, {part["id"]: SheetDrawingEdit(dxMm=13, dyMm=-8)})
    target = profile(moved)
    result, = moved.manifest(target)
    assert result["anchorMm"] == part["anchorMm"]
    assert result["boundsMm"][0] == pytest.approx(part["boundsMm"][0] + 13)
    assert result["boundsMm"][3] == pytest.approx(part["boundsMm"][3] - 8)
    first_leader = list(target)[result["indices"][0]]
    assert tuple(first_leader.dxf.start) == (part["anchorMm"]["x"], part["anchorMm"]["y"], 0)


def test_table_grid_edits_resize_cells_and_preserve_editable_addresses():
    doc = ezdxf.new()
    msp = doc.modelspace()
    frame = msp.add_lwpolyline([(0, 0), (40, 0), (40, 24), (0, 24)], close=True)
    rule = msp.add_line((20, 0), (20, 20))
    msp.add_line((0, 8), (40, 8))
    msp.add_line((0, 20), (40, 20))
    cell = msp.add_text("Value").set_placement((30, 4))
    edits = SheetDrawingEdits(0, 5000, {
        "0.000:5000.000:table:gradients": SheetDrawingEdit(columnWidthsMm={0: 30}, rowHeightsMm={0: 12}),
    })
    edits.add(msp, 0, "table:gradients", "Gradients", "table")
    part, = edits.manifest(msp)
    assert part["grid"]["columnWidthsMm"] == [30, 20]
    assert part["grid"]["rowHeightsMm"] == [12, 12, 4]
    assert part["grid"]["cells"][part["cells"][4]] == {"column": 1, "row": 0}
    assert tuple(cell.dxf.insert) == (40, 6, 0)
    assert tuple(rule.dxf.end) == (30, 24, 0)
    assert bbox.extents([frame]).extmax == (50, 28, 0)
