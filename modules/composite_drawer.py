"""Composite Alignment Plan & L-Section (Profile) Drawing Module for Indian Railways ESP Generator.

Unified composite engine combining:
  - Top Half: 2D Horizontal Alignment Plan (Module 9B: PlanDrawer)
      * Track centreline with true AutoCAD circular arcs and transition spirals
      * 100m perpendicular station tick marks and chainage callouts
      * Slanted leader structure callouts (bridges, RUBs, level crossings)
      * RDSO Curve Parameter Summary Table & Boxes
      * Directional junction arrows and North arrow
  - Bottom Half: Longitudinal Surface Elevation Profile (Module 9C: LSectionDrawer)
      * Existing Ground Level (EGL) & Proposed Formation Level (PFL) polylines
      * Red Datum baseline with dynamic elevation datum text (e.g. DATUM = -15m)
      * 10m interval vertical blue earth fill lines from datum to EGL
      * Vertical curve tags (VC-01, VC-02) and horizontal curve drop flags (C NO -01)
      * 10-Row Indian Railways Data Band Matrix (Top 6 Red, Bottom 4 White)

Pure Composition Architecture:
  CompositeDrawer coordinates PlanDrawer (top) + LSectionDrawer (bottom) directly.

Standards: RDSO / Indian Railways BG
Author   : Railway ESP Generator
"""

from __future__ import annotations

import math
from io import StringIO
import os
import sys
import shutil
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Auto-configure GDAL_DATA and PROJ_LIB for Windows conda environments
if "GDAL_DATA" not in os.environ:
    gdal_cand = Path(sys.prefix) / "Library" / "share" / "gdal"
    if gdal_cand.exists():
        os.environ["GDAL_DATA"] = str(gdal_cand)

if "PROJ_LIB" not in os.environ:
    proj_cand = Path(sys.prefix) / "Library" / "share" / "proj"
    if proj_cand.exists():
        os.environ["PROJ_LIB"] = str(proj_cand)
        os.environ["PROJ_DATA"] = str(proj_cand)

import ezdxf
from ezdxf import units
from ezdxf.enums import TextEntityAlignment
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from modules.plan_drawer import PlanDrawer, PlanResult, ROW_DASHDOT
from modules.lsection_drawer import LSectionDrawer, LSectionResult
from modules.esp_drawer import ESPDrawer
from modules.lsection_dxf_edits import SheetDrawingEdits
from utils.logger import get_logger

try:
    from template_models import LSectionSheetTemplate
except ImportError:
    try:
        from alignment.template_models import LSectionSheetTemplate
    except ImportError:
        LSectionSheetTemplate = None

logger = get_logger("CompositeDrawer")


class CompositeDrawerError(Exception):
    """Custom exception raised for Composite Plan & Profile drafting errors."""


@dataclass
class CompositeResult:
    """Container for Composite Alignment Plan & L-Section outputs."""

    dxf_path: Path
    dxf_paths: list[Path] = field(default_factory=list)
    pdf_path: Optional[Path] = None
    pdf_paths: list[Path] = field(default_factory=list)
    plan_result: Optional[PlanResult] = None
    lsection_result: Optional[LSectionResult] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class CompositeDrawer:
    """Generates official Indian Railways unified Plan View + L-Section DXF drawings
    by directly coordinating PlanDrawer (Module 9B) and LSectionDrawer (Module 9C).
    """

    COL_RED = 1
    COL_YELLOW = 2
    COL_GREEN = 3
    COL_CYAN = 4
    COL_BLUE = 5
    COL_MAGENTA = 6
    COL_WHITE = 7
    COL_GREY = 8
    COL_BLACK = 7
    COL_PINK = 221

    def __init__(self, config: dict[str, Any], template: Optional[Any] = None) -> None:
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        self.logger.info("Initialized %s", self.__class__.__name__)

        # Resolve LSectionSheetTemplate
        self.template: Optional[Any] = None
        raw_tpl = template or config.get("template") or config.get("lsection_template")
        if raw_tpl is not None:
            if LSectionSheetTemplate is not None and isinstance(raw_tpl, LSectionSheetTemplate):
                self.template = raw_tpl
            elif LSectionSheetTemplate is not None and isinstance(raw_tpl, dict):
                try:
                    self.template = LSectionSheetTemplate.model_validate(
                        raw_tpl, context={"fit_bands_on_render": config.get("project", {}).get("mode") == "brownfield"},
                    )
                except Exception as tpl_err:
                    self.logger.warning("Failed to validate LSectionSheetTemplate: %s", tpl_err)
            else:
                self.template = raw_tpl

        paths_cfg = config.get("paths", {})
        self.outputs_dir = Path(paths_cfg.get("outputs_dir", "outputs"))
        self.comp_dir = Path(paths_cfg.get("composite_outputs_dir", str(self.outputs_dir / "composite")))
        self.comp_dir.mkdir(parents=True, exist_ok=True)

        drawing_cfg = config.get("drawing", {})
        self.generate_complete_profile: bool = bool(drawing_cfg.get("generate_complete_profile", True))
        self.generate_sheet_drawings: bool = bool(drawing_cfg.get("generate_sheet_drawings", True))
        self.export_pdf: bool = bool(drawing_cfg.get("export_pdf", True))
        self.preview_first_sheet = bool(drawing_cfg.get("preview_first_sheet", False))
        self.pdf_dpi: int = int(drawing_cfg.get("pdf_dpi", 150))

        if self.template:
            self.h_scale: float = float(self.template.profile_viewport.h_scale)
            self.v_scale: float = float(self.template.profile_viewport.v_scale)
            self.plan_scale: float = float(self.template.plan_viewport.scale)
            tpl_max_len = self.template.get_available_drawing_length_m()
            self.max_sheet_length_m: float = float(drawing_cfg.get("max_lsection_length_m", tpl_max_len))
            self.config["template"] = self.template
        else:
            self.h_scale: float = float(drawing_cfg.get("profile_h_scale", 5000.0))
            self.v_scale: float = float(drawing_cfg.get("profile_v_scale", 500.0))
            self.plan_scale: float = float(drawing_cfg.get("plan_scale", 5000.0))
            self.max_sheet_length_m: float = float(drawing_cfg.get("max_lsection_length_m", 5000.0))

        self.saved_bands = self.template.saved_bands_viewport if self.template else None
        self.saved_template_graphics = None
        if self.saved_bands is not None:
            label_width = self.template.sidebar.label_column_width_mm
            profile_width = min(self.saved_bands.w, self.template.profile_viewport.w) - label_width
            plan_width = self.template.plan_viewport.w - label_width
            if min(profile_width, plan_width) <= 0:
                raise ValueError("The plan and profile must be wider than the label column.")
            capacity_m = min(profile_width * self.h_scale, plan_width * self.plan_scale) / 1000.0
            self.max_sheet_length_m = min(self.max_sheet_length_m, capacity_m) if self.max_sheet_length_m > 0 else capacity_m
            if self.template.sidebar.drawing_dxf:
                self.saved_template_graphics = ezdxf.read(StringIO(self.template.sidebar.drawing_dxf))

        # Specialized sub-drawers
        self.plan_drawer = PlanDrawer(self.config)
        self.lsection_drawer = LSectionDrawer(self.config)
        self.esp_drawer = ESPDrawer(self.config, template=self.template)

    def _setup_composite_document(self) -> tuple[ezdxf.document.Drawing, Any]:
        """Create and initialize a standard AutoCAD DXF document with all required layers."""
        doc = ezdxf.new(dxfversion="R2018")
        doc.units = units.MM
        doc.header["$MEASUREMENT"] = 1
        doc.header["$LTSCALE"] = 1.0
        doc.header["$CELTSCALE"] = 1.0
        doc.header["$PSLTSCALE"] = 0
        doc.header["$PLINEGEN"] = 1
        msp = doc.modelspace()

        # Line types
        if "CENTER" not in doc.linetypes:
            doc.linetypes.add("CENTER", description="Center ________  _  ________", pattern=[16.0, 10.0, -2.0, 2.0, -2.0])
        if "DASHED" not in doc.linetypes:
            doc.linetypes.add("DASHED", description="Dashed __ __ __ __", pattern=[4.0, 2.0, -2.0])
        if "RAILWAY_ROW" not in doc.linetypes:
            doc.linetypes.add(
                name="RAILWAY_ROW",
                pattern=[20.0, 14.0, -3.0, 0.0, -3.0],
                description="Railway Boundary Line ____ . ____ . ____",
            )
        if "POWER_LINE" not in doc.linetypes:
            doc.linetypes.add(
                name="POWER_LINE",
                pattern=[20.0, 12.0, -2.0, 0.0, -2.0, 0.0, -2.0],
                description="Power Line (HT/LT) ____ . . ____ . . ____",
            )
        if "DASHDOTDOT" not in doc.linetypes:
            doc.linetypes.add(
                name="DASHDOTDOT",
                pattern=[20.0, 12.0, -2.0, 0.0, -2.0, 0.0, -2.0],
                description="Dash Dot Dot Line ____ . . ____ . . ____",
            )

        # Layers
        layers = [
            # Profile & Band Layers (LSectionDrawer)
            ("PROFILE_EGL",       self.COL_BLACK,  25),
            ("PROFILE_EFL",       self.COL_BLACK,  20),
            ("PROFILE_ERL",       self.COL_BLACK,  20),
            ("PROFILE_FL",        self.COL_RED,    35),
            ("PROFILE_HFL",       self.COL_BLUE,   25),
            ("PROFILE_BED_LEVEL", self.COL_WHITE,  25),
            ("PROFILE_GRID",      self.COL_GREY,   13),
            ("PROFILE_VIP",       self.COL_RED,    18),
            ("DATA_BORDER",       self.COL_RED,    25),
            ("DATA_RED",          self.COL_RED,    13),
            ("DATA_BLACK",        self.COL_BLACK,  13),
            ("CHAINAGE",          self.COL_BLACK,  13),
            ("HGEOM",             self.COL_RED,    18),
            ("HGEOM_CURVE",       self.COL_RED,    13),
            ("VGEOM",             self.COL_RED,    18),
            ("TITLE_BLOCK",       self.COL_RED,    25),
            # Plan Layers (PlanDrawer)
            ("ALIGNMENT",           self.COL_RED,      35),  # PROPOSED MAIN LINE
            ("EXISTING_TRACK",      self.COL_BLACK,    35),  # EXISTING MAIN LINE
            ("FUTURE_TRACK",        self.COL_MAGENTA,  35),  # FUTURE LINE
            ("ALIGNMENT_GAUGE",     self.COL_GREY,     13),
            ("FORMATION_EDGE",      self.COL_GREY,     18),
            ("RAILWAY_BOUNDARY",    self.COL_WHITE,    25),  # PROP. LAND BOUNDARY (White)
            ("EXISTING_ROW",        self.COL_BLACK,    25),  # EXISTING LAND BOUNDARY
            ("LAND_ACQUISITION",    self.COL_RED,      18),  # PROP. LAND ACQUISITION
            ("CHAINAGE_TEXT",       self.COL_RED,      18),
            ("CURVE_CALLOUT",       self.COL_CYAN,     25),
            ("CURVE_TABLE",         self.COL_CYAN,     25),
            ("STRUCTURES_PLAN",     self.COL_RED,      18),
            ("VGEOM_PLAN",          self.COL_RED,      18),
            ("NORTH_ARROW",         self.COL_BLACK,    25),
            ("SHEET_BORDER",        self.COL_BLACK,    25),
            ("GRID",                self.COL_GREY,     9),
            ("TOPO_BOUNDARY",       self.COL_GREY,     18),
            ("TOPO_WATER",          self.COL_BLUE,     25),  # RIVER / WATERBODY
            ("TOPO_DRAIN",          self.COL_BLUE,     25),  # DRAIN
            ("TOPO_ROAD",           self.COL_BLACK,    25),  # PUCCA ROAD
            ("TOPO_KUTCHA_ROAD",    self.COL_MAGENTA,  18),  # KUTCHA ROAD
            ("TOPO_POWER_LINE",     self.COL_PINK,     18),  # HT / LT LINE (Dash Dot Dot in Pink)
            ("TOPO_BUILDING",       self.COL_WHITE,    25),  # HOUSE/BLD/STRUCTURE (White)
            ("TOPO_SURVEY",         self.COL_BLACK,    18),  # TBM
            ("TOPO_UTILITY",        self.COL_BLACK,    18),  # ELECTRIC POLE
            ("TOPO_DISMANTLE",      self.COL_GREEN,    25),  # DISMANTLE EXISTING WORK
            ("TOPO_RETAINING_WALL", self.COL_CYAN,     25),  # RETAINING WALL
            ("TOPO_CONTOUR",        self.COL_GREY,     13),
            ("TOPO_OVERLAY",        self.COL_GREY,     13),
            ("TOPO_TEXT",           self.COL_WHITE,    18),
            ("KML_OVERLAY",         self.COL_RED,      25),  # KML survey overlay (Dash-Dot-Dot in Red)
            ("KML_BOUNDARY",        self.COL_RED,      25),  # KML boundary line (Dash-Dot-Dot in Red)
            ("KML_TEXT",            self.COL_RED,      18),
        ]

        for name, col, lw in layers:
            if name not in doc.layers:
                if name == "RAILWAY_BOUNDARY":
                    lt = "RAILWAY_ROW"
                elif name == "TOPO_POWER_LINE":
                    lt = "POWER_LINE"
                elif name in ["KML_OVERLAY", "KML_BOUNDARY"]:
                    lt = "DASHDOTDOT"
                elif name in ["PROFILE_EFL", "PROFILE_ERL", "EXISTING_ROW", "TOPO_DISMANTLE", "TOPO_KUTCHA_ROAD"]:
                    lt = "DASHED"
                else:
                    lt = "Continuous"
                doc.layers.add(name=name, color=col, lineweight=lw, linetype=lt)

        font_name = str(self.config.get("drawing", {}).get("font_name", "arial.ttf"))
        font_width = float(self.config.get("drawing", {}).get("font_width_factor", 1.0))

        if "Standard" in doc.styles:
            std = doc.styles.get("Standard")
            std.dxf.font = font_name
            std.dxf.width = font_width

        if "ESP_STYLE" not in doc.styles:
            st = doc.styles.add("ESP_STYLE", font=font_name)
            st.dxf.width = font_width
        else:
            st = doc.styles.get("ESP_STYLE")
            st.dxf.font = font_name
            st.dxf.width = font_width

        return doc, msp

    def _apply_modelspace_scaling(self, msp: Any) -> float:
        """Apply global modelspace post-scaling so that 1 CAD unit = 1.0 ground metre."""
        drawing_cfg = self.config.get("drawing", {})
        auto_scale = bool(drawing_cfg.get("auto_scale_to_ground_meters", False))
        manual_factor = float(drawing_cfg.get("modelspace_scale_factor", 1.0))

        if auto_scale:
            scale_factor = self.h_scale / 1000.0
        else:
            scale_factor = manual_factor

        if abs(scale_factor - 1.0) > 1e-6:
            self.logger.info("Applying global modelspace scale factor: %.4f (1 CAD unit = 1.0 metre)...", scale_factor)
            from ezdxf.math import Matrix44
            mat = Matrix44.scale(scale_factor, scale_factor, scale_factor)
            for entity in list(msp):
                try:
                    entity.transform(mat)
                    if entity.dxftype() == "LWPOLYLINE" and entity.dxf.linetype == ROW_DASHDOT:
                        entity.dxf.ltscale *= scale_factor
                except Exception as exc:
                    self.logger.debug("Skipping scaling for entity %s: %s", entity.dxftype(), exc)
        return scale_factor

    def _export_to_pdf(self, dxf_path: Path, pdf_path: Path) -> Optional[Path]:
        """Export DXF drawing to vector PDF format using ezdxf matplotlib backend."""
        if not self.export_pdf:
            return None
        try:
            import matplotlib
            matplotlib.use("Agg")
            matplotlib.rcParams["pdf.fonttype"] = 42
            matplotlib.rcParams["ps.fonttype"] = 42
            matplotlib.rcParams["pdf.compression"] = 6

            import matplotlib.pyplot as plt
            from ezdxf import bbox
            from ezdxf.addons.drawing import RenderContext, Frontend
            from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
            from ezdxf.addons.drawing.config import Configuration, BackgroundPolicy, ColorPolicy

            self.logger.info("Exporting vector PDF for %s...", dxf_path.name)
            doc = ezdxf.readfile(str(dxf_path))
            msp = doc.modelspace()

            bb = bbox.extents(msp)
            min_x, min_y = float(bb.extmin.x), float(bb.extmin.y)
            max_x, max_y = float(bb.extmax.x), float(bb.extmax.y)
            w = max_x - min_x
            h = max_y - min_y

            if w <= 0.0 or h <= 0.0:
                self.logger.warning("Invalid extents for %s, skipping PDF export.", dxf_path.name)
                return None

            # Paper dimensions in inches (standard large-format drawing capped to 72 inches)
            aspect = (w / h) if h > 0 else 1.0
            if aspect >= 1.0:
                fig_w = min(72.0, max(24.0, 36.0 * aspect))
                fig_h = max(12.0, fig_w / aspect)
            else:
                fig_h = min(72.0, max(24.0, 36.0 / aspect))
                fig_w = max(12.0, fig_h * aspect)

            fig = plt.figure(figsize=(fig_w, fig_h), dpi=self.pdf_dpi)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_axis_off()
            ax.set_xlim(min_x, max_x)
            ax.set_ylim(min_y, max_y)
            ax.set_aspect("equal", adjustable="box")

            draw_config = Configuration(
                background_policy=BackgroundPolicy.WHITE,
                color_policy=ColorPolicy.COLOR,
                min_lineweight=0.35,
            )

            ctx = RenderContext(doc)
            out = MatplotlibBackend(ax)
            try:
                Frontend(ctx, out, config=draw_config).draw_layout(msp, finalize=False)
            except Exception as e_draw:
                self.logger.warning("ezdxf layout draw notice for %s: %s", dxf_path.name, e_draw)

            ax.set_xlim(min_x, max_x)
            ax.set_ylim(min_y, max_y)

            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            saved_path: Optional[Path] = None
            for try_suffix in ["", "_updated", "_new", "_v2"]:
                try_p = pdf_path if not try_suffix else pdf_path.with_stem(pdf_path.stem + try_suffix)
                try:
                    fig.savefig(str(try_p), format="pdf", dpi=self.pdf_dpi)
                    saved_path = try_p
                    self.logger.info("Successfully exported vector PDF drawing to %s", try_p.name)
                    break
                except PermissionError:
                    self.logger.warning("PDF file '%s' is locked. Trying next suffix...", try_p.name)

            if saved_path is None:
                import time
                ts_p = pdf_path.with_stem(f"{pdf_path.stem}_{int(time.time())}")
                fig.savefig(str(ts_p), format="pdf", dpi=self.pdf_dpi)
                saved_path = ts_p
                self.logger.info("Successfully exported vector PDF drawing to %s", ts_p.name)

            plt.close(fig)
            return saved_path

        except Exception as exc:
            self.logger.warning("PDF export failed for %s: %s", dxf_path.name, exc)
            return None

    def _compute_smart_sheet_splits(
        self,
        total_length_m: float,
        ip_df: Optional[pd.DataFrame] = None,
        start_chainage_m: float = 0.0,
    ) -> list[tuple[float, float]]:
        """Compute sheet chainage ranges ensuring NO curve is split across two sheets."""
        max_len = self.max_sheet_length_m
        if max_len <= 0.0 or (total_length_m - start_chainage_m) <= max_len:
            return [(start_chainage_m, total_length_m)]

        chainage_step = float(self.config.get("alignment", {}).get("chainage_interval_m", 40.0))

        curve_intervals: list[tuple[float, float, int]] = []
        if ip_df is not None and not ip_df.empty:
            for idx, r in ip_df.iterrows():
                tptc = float(r.get("tptc_chainage_m", 0.0))
                ctpt = float(r.get("ctpt_chainage_m", 0.0))
                if tptc <= 0.0 and "chainage_m" in r and "tangent_length_m" in r:
                    ch = float(r["chainage_m"])
                    tl = float(r["tangent_length_m"])
                    tptc = max(start_chainage_m, ch - tl)
                    ctpt = ch + tl
                if ctpt > tptc and ctpt > start_chainage_m:
                    curve_intervals.append((tptc, ctpt, int(r.get("ip_index", idx + 1))))

        splits: list[float] = [start_chainage_m]
        curr_start = start_chainage_m
        if self.saved_bands is not None:
            # Keep each range within the fixed plotting width. Move the split before
            # a curve when doing so lets the next sheet contain the whole curve.
            while curr_start < total_length_m:
                end = min(curr_start + max_len, total_length_m)
                if end < total_length_m:
                    for tptc, ctpt, _ in sorted(curve_intervals):
                        if curr_start < tptc < end < ctpt and ctpt - tptc <= max_len:
                            end = tptc
                            break
                splits.append(end)
                curr_start = end
            return list(zip(splits, splits[1:]))

        while curr_start < total_length_m - 200.0:
            cand_end = curr_start + max_len
            if cand_end >= total_length_m - 200.0:
                splits.append(total_length_m)
                break

            conflict_curve = None
            for tptc, ctpt, c_idx in curve_intervals:
                if (tptc - chainage_step) < cand_end < (ctpt + chainage_step):
                    conflict_curve = (tptc, ctpt, c_idx)
                    break

            if conflict_curve is None:
                split_point = round(cand_end / chainage_step) * chainage_step
            else:
                tptc, ctpt, c_idx = conflict_curve
                # If extending to CTPT keeps sheet within 1.3x max_len (e.g. <= 6500m), include curve in current sheet
                if (ctpt + chainage_step - curr_start) <= max_len * 1.3:
                    split_point = math.ceil((ctpt + chainage_step) / chainage_step) * chainage_step
                    self.logger.info("Curve #%d (%.1f-%.1f m) overlaps sheet boundary: Extended sheet to Ch %.1f m to keep whole curve on sheet.", c_idx, tptc, ctpt, split_point)
                else:
                    split_point = math.floor((tptc - chainage_step) / chainage_step) * chainage_step
                    self.logger.info("Curve #%d (%.1f-%.1f m) overlaps sheet boundary: Split before curve at Ch %.1f m to keep whole curve on next sheet.", c_idx, tptc, ctpt, split_point)

            split_point = min(max(split_point, curr_start + 500.0), total_length_m)
            splits.append(split_point)
            curr_start = split_point

        if splits[-1] < total_length_m:
            if len(splits) == 1:
                splits.append(total_length_m)
            else:
                splits[-1] = total_length_m

        ranges: list[tuple[float, float]] = []
        for i in range(len(splits) - 1):
            ranges.append((splits[i], splits[i + 1]))
        return ranges

    def draw_composite(
        self,
        align_res: Any,
        hgeom_res: Any,
        valign_res: Any,
        topo_res: Optional[Any] = None,
        bridge_df: Optional[Any] = None,
        output_prefix: str = "composite_plan_profile",
        brownfield_tracks: Optional[Any] = None,
    ) -> CompositeResult:
        """Generate official Indian Railways Composite Plan & L-Section DXF drawings
        by coordinating PlanDrawer for top half and LSectionDrawer for bottom half.
        """
        self.logger.info("Starting Composite Plan & Profile DXF Generation...")

        try:
            # 1. Reconstruct mathematical curves using PlanDrawer
            raw_line = getattr(align_res, "alignment_line", None)
            ip_df_all = getattr(hgeom_res, "ip_dataframe", None) if hgeom_res is not None else None
            reconstructed_line = raw_line
            if raw_line is not None and ip_df_all is not None and not ip_df_all.empty:
                # reconstructed_line = self.plan_drawer.reconstruct_curved_alignment(raw_line, ip_df_all)
                align_res.alignment_line = reconstructed_line

            profile_df = None
            if valign_res is not None and hasattr(valign_res, "profile_dataframe"):
                profile_df = valign_res.profile_dataframe

            if profile_df is None or profile_df.empty or "chainage_m" not in profile_df.columns:
                raise CompositeDrawerError("Cannot generate Composite Plan: Profile DataFrame is missing or empty.")

            ch_all = profile_df["chainage_m"].values
            base_start_ch = (
                float(ch_all[0])
                if len(ch_all) > 0
                else float(self.config.get("alignment", {}).get("start_chainage", 0.0))
            )
            total_length_m = float(ch_all[-1]) if len(ch_all) > 0 else base_start_ch

            dxf_paths: list[Path] = []
            sheets_meta: list[dict[str, Any]] = []
            preview_sheet = self.config.get("drawing", {}).get("preview_sheet_index")
            brownfield = self.config.get("project", {}).get("mode") == "brownfield"
            existing_tracks = getattr(brownfield_tracks, "existing_tracks", ())
            existing_row_line = existing_tracks[0].alignment.alignment_line if existing_tracks else None

            def _render_composite_chunk(start_ch: float, end_ch: float, sheet_index: int, total_sheets: int, dxf_sheet_path: Path) -> dict[str, Any]:
                mask = (profile_df["chainage_m"] >= start_ch - 0.01) & (profile_df["chainage_m"] <= end_ch + 0.01)
                sheet_prof_df = profile_df[mask].copy()
                if len(sheet_prof_df) == 0:
                    sheet_prof_df = profile_df.copy()

                ch_c = sheet_prof_df["chainage_m"].values
                egl_c = pd.to_numeric(sheet_prof_df["elevation_m"], errors="coerce").to_numpy(dtype=float) if "elevation_m" in sheet_prof_df.columns else np.full(len(ch_c), np.nan)
                fl_c = sheet_prof_df["formation_level_m"].fillna(0).values if "formation_level_m" in sheet_prof_df.columns else np.nan_to_num(egl_c, nan=0.0)

                vip_c = pd.DataFrame()
                if valign_res is not None and hasattr(valign_res, "vip_dataframe") and valign_res.vip_dataframe is not None:
                    vip_c = valign_res.vip_dataframe.copy()

                ip_c = pd.DataFrame()
                if hgeom_res is not None and hasattr(hgeom_res, "ip_dataframe") and hgeom_res.ip_dataframe is not None:
                    ip_c = hgeom_res.ip_dataframe.copy()

                # Setup combined DXF document
                doc, msp = self._setup_composite_document()
                drawing_edits = (
                    SheetDrawingEdits(start_ch, end_ch, self.template.sidebar.preview_edits)
                    if self.saved_bands is not None else None
                )
                def visible(view: str) -> bool:
                    edit = drawing_edits.edits.get(f"view:{view}") if drawing_edits else None
                    return edit is None or not edit.hidden

                show_profile, show_plan, show_bands = visible("elv"), visible("plan"), visible("hydraulic")

                draw_length_m = max(1.0, float(ch_c[-1] - ch_c[0])) if len(ch_c) > 0 else 5000.0
                label_width = 80.0
                margin_sheet = 10.0
                sidebar_gap = 10.0
                margin_bot = 12.0
                margin_mid = float(self.config.get("drawing", {}).get("margin_mid_mm", 55.0))
                plan_gap = margin_mid if brownfield else max(margin_mid, 38.0)
                margin_top = 10.0

                active_bands = self.esp_drawer.resolve_active_bands(
                    chainages=ch_c,
                    egl=egl_c,
                    fl=fl_c,
                    vip_df=vip_c,
                    ip_df=ip_c,
                    profile_df=sheet_prof_df,
                )
                data_band_h = sum(float(band.get("height_mm", self.esp_drawer.row_height)) for band in active_bands)

                if self.saved_bands is not None:
                    tpl = self.template
                    pv, plv, bands = tpl.profile_viewport, tpl.plan_viewport, self.saved_bands
                    sheet_width, sheet_height = tpl.sheet_width_mm, tpl.sheet_height_mm
                    margin_sheet = margin_top = 15.0
                    label_width = tpl.sidebar.label_column_width_mm
                    sidebar_width = tpl.sidebar_width_mm
                    sidebar_x0 = sheet_width - sidebar_width
                    sidebar_x1 = sheet_width - margin_sheet
                    origin_x = pv.x + label_width
                    draw_len_mm = (end_ch - start_ch) * 1000.0 / self.h_scale
                    profile_origin_y = sheet_height - pv.y - pv.h
                    profile_top_y = sheet_height - pv.y
                    data_origin_y = sheet_height - bands.y
                    if show_bands and data_band_h > bands.h + 1e-3:
                        raise ValueError(f"Sheet {sheet_index}: data bands need {data_band_h - bands.h:.1f} mm more space.")
                    plan_bot_y = sheet_height - plv.y - plv.h
                    plan_top_y = sheet_height - plv.y
                    plan_origin_y = (plan_top_y + plan_bot_y) / 2.0
                    plan_area_h = plv.h

                    elevations = [float(v) for v in np.concatenate((egl_c, fl_c)) if np.isfinite(v) and v != 0]
                    for col in ("existing_rail_level_m", "existing_formation_level_m",
                                "proposed_rail_level_m", "erl_dn_m", "prl_4th_m", "pfl_4th_m"):
                        if col in sheet_prof_df:
                            levels = pd.to_numeric(sheet_prof_df[col], errors="coerce")
                            elevations.extend(float(v) for v in levels if np.isfinite(v) and v != 0)
                    lowest, highest = (min(elevations), max(elevations)) if elevations else (0.0, 0.0)
                    rl_span = pv.h * self.v_scale / 1000.0
                    minimum_datum = highest - rl_span
                    datum_elev = pv.custom_datum_m
                    if datum_elev is None:
                        datum_elev = max(tpl.calculate_datum_elevation(lowest), minimum_datum)
                    if show_profile and elevations and not minimum_datum - 1e-6 <= datum_elev <= lowest + 1e-6:
                        raise ValueError(
                            f"Sheet {sheet_index}: profile elevations do not fit the saved graph and datum. "
                            "Adjust the graph height, vertical scale or datum in the template."
                        )
                elif self.template:
                    sheet_width = float(self.template.sheet_width_mm)
                    sheet_height = float(self.template.sheet_height_mm)
                    sidebar_width = float(self.template.sidebar_width_mm)
                    pv = self.template.profile_viewport
                    plv = self.template.plan_viewport

                    true_len_mm = (draw_length_m / self.h_scale) * 1000.0 if (self.h_scale > 0 and draw_length_m > 0) else 1000.0
                    origin_x = max(float(pv.x), margin_sheet + label_width)
                    draw_len_mm = max(100.0, true_len_mm)
                    sidebar_x0 = max(sheet_width - sidebar_width - margin_sheet, origin_x + draw_len_mm + sidebar_gap)
                    sidebar_x1 = sidebar_x0 + sidebar_width
                    sheet_width = sidebar_x1 + margin_sheet

                    # Template viewports use top-down paper mm; convert to DXF bottom-up mm.
                    pv_bot_y = sheet_height - (float(pv.y) + float(pv.h))
                    plv_bot_y = sheet_height - (float(plv.y) + float(plv.h))
                    plv_top_y = sheet_height - float(plv.y)

                    data_origin_y = max(margin_bot + data_band_h, pv_bot_y)
                    profile_origin_y = data_origin_y

                    # Compute sheet-wide min/max elevations across EGL, PFL, and brownfield profiles
                    all_sheet_elevs: list[float] = [
                        float(e) for e in egl_c if not np.isnan(e) and e != 0.0
                    ] + [
                        float(f) for f in fl_c if not np.isnan(f) and f != 0.0
                    ]
                    if sheet_prof_df is not None and not sheet_prof_df.empty:
                        for col_n in (
                            "existing_rail_level_m", "existing_formation_level_m",
                            "proposed_rail_level_m", "erl_dn_m", "prl_4th_m", "pfl_4th_m",
                        ):
                            if col_n in sheet_prof_df.columns:
                                vals = pd.to_numeric(sheet_prof_df[col_n], errors="coerce").dropna()
                                all_sheet_elevs.extend(float(v) for v in vals if v != 0.0)

                    lowest_elev = float(min(all_sheet_elevs)) if all_sheet_elevs else 0.0
                    highest_elev = float(max(all_sheet_elevs)) if all_sheet_elevs else lowest_elev
                    datum_elev = self.template.calculate_datum_elevation(lowest_elev)
                    profile_max_h_cfg = float(self.config.get("drawing", {}).get("profile_max_height_m", 15.0))
                    grid_top_elev = max(
                        datum_elev + profile_max_h_cfg,
                        math.ceil((highest_elev + 2.0) / 5.0) * 5.0 if all_sheet_elevs else datum_elev + profile_max_h_cfg,
                    )
                    y_scale_mm_per_m = 1000.0 / self.v_scale if self.v_scale > 0 else 2.0
                    required_prof_h = (grid_top_elev - datum_elev) * y_scale_mm_per_m
                    profile_top_y = max(profile_origin_y + float(pv.h), profile_origin_y + required_prof_h)

                    plan_bot_y = profile_top_y + plan_gap
                    if brownfield:
                        plan_bot_y = max(plan_bot_y, plv_bot_y)
                    plan_top_y = min(sheet_height - margin_top, plv_top_y)
                    if plan_top_y <= plan_bot_y:
                        raise ValueError("The plan and profile do not fit the saved sheet length.")
                    plan_area_h = plan_top_y - plan_bot_y
                    plan_origin_y = (plan_bot_y + plan_top_y) / 2.0
                else:
                    sheet_height = float(self.config.get("drawing", {}).get("sheet_height_mm", 915.0))
                    sidebar_width = float(self.config.get("drawing", {}).get("sidebar_width_mm", 153.0))
                    origin_x = margin_sheet + label_width + 10.0  # 100.0 mm

                    if self.h_scale > 0 and draw_length_m > 0:
                        draw_len_mm = (draw_length_m / self.h_scale) * 1000.0
                    else:
                        draw_len_mm = 1000.0

                    sidebar_x0 = origin_x + draw_len_mm + sidebar_gap
                    sidebar_x1 = sidebar_x0 + sidebar_width
                    sheet_width = sidebar_x1 + margin_sheet
                    profile_area_h = float(self.config.get("drawing", {}).get("profile_area_height_mm", 120.0))

                    data_origin_y = margin_bot + data_band_h
                    profile_origin_y = data_origin_y
                    profile_top_y = profile_origin_y + profile_area_h
                    plan_bot_y = profile_top_y + plan_gap
                    if not brownfield:
                        min_plan_h = float(self.config.get("drawing", {}).get("min_plan_height_mm", 120.0))
                        sheet_height = max(sheet_height, plan_bot_y + min_plan_h + margin_top)
                    plan_top_y = sheet_height - margin_top
                    plan_area_h = plan_top_y - plan_bot_y
                    plan_origin_y = (plan_bot_y + plan_top_y) / 2.0

                doc.header["$LIMMIN"] = (0.0, 0.0)
                doc.header["$LIMMAX"] = (sheet_width, sheet_height)
                doc.header["$EXTMIN"] = (0.0, 0.0, 0.0)
                doc.header["$EXTMAX"] = (sheet_width, sheet_height, 0.0)

                # Outer Sheet Borders
                msp.add_lwpolyline(
                    [(0, 0), (sheet_width, 0), (sheet_width, sheet_height), (0, sheet_height), (0, 0)],
                    dxfattribs={"layer": "SHEET_BORDER", "color": self.COL_BLACK, "lineweight": 25},
                )
                msp.add_lwpolyline(
                    [(10, 10), (sheet_width - 10, 10), (sheet_width - 10, sheet_height - 10), (10, sheet_height - 10), (10, 10)],
                    dxfattribs={"layer": "BORDER", "color": self.COL_RED, "lineweight": 50},
                )

                # Datum Calculation (must use minimum elevation on sheet so profile never drops into data bands)
                if not self.template:
                    all_sheet_elevs_fb: list[float] = [
                        float(e) for e in egl_c if not np.isnan(e) and e != 0.0
                    ] + [
                        float(f) for f in fl_c if not np.isnan(f) and f != 0.0
                    ]
                    lowest_egl_fb = float(min(all_sheet_elevs_fb)) if all_sheet_elevs_fb else 0.0
                    datum_elev = math.floor((lowest_egl_fb - 10.0) / 5.0) * 5.0

                # ── 1. Render Bottom L-Section Profile & 10 Data Bands via LSectionDrawer ──
                band_entity_range = self.lsection_drawer.draw_profile_and_bands_onto_composite_sheet(
                    msp=msp,
                    chainages=ch_c,
                    egl=egl_c,
                    fl=fl_c,
                    origin_x=origin_x,
                    data_origin_y=data_origin_y,
                    profile_origin_y=profile_origin_y,
                    profile_top_y=profile_top_y,
                    draw_len_mm=draw_len_mm,
                    label_width=label_width,
                    datum_elev=datum_elev,
                    vip_df=vip_c,
                    ip_df=ip_c,
                    start_ch=start_ch,
                    profile_df=sheet_prof_df,
                    topo_res=topo_res,
                    bridge_df=bridge_df,
                    align_res=align_res,
                    template=self.template,
                    active_bands=active_bands,
                    bands_origin_x=self.saved_bands.x + label_width if self.saved_bands is not None else None,
                    bands_width=self.saved_bands.w - label_width if self.saved_bands is not None else None,
                    fixed_profile=self.saved_bands is not None,
                    drawing_edits=drawing_edits,
                    show_profile=show_profile,
                    show_bands=show_bands,
                    capture_band_entities=self.saved_bands is not None and preview_sheet is not None,
                )

                # Determine alignment EPSG CRS
                align_epsg = "EPSG:32643"
                if align_res is not None and hasattr(align_res, "utm_info") and align_res.utm_info:
                    align_epsg = getattr(align_res.utm_info, "epsg_str", getattr(align_res.utm_info, "epsg", "EPSG:32643"))
                    if isinstance(align_epsg, int):
                        align_epsg = f"EPSG:{align_epsg}"
                elif align_res is not None and hasattr(align_res, "epsg_code"):
                    align_epsg = f"EPSG:{align_res.epsg_code}"

                # ── Section Heading: L - SECTION (centered horizontally in middle of clear margin gap) ──
                center_x = origin_x + draw_len_mm / 2.0
                y_lsec_title = (profile_top_y + plan_bot_y) / 2.0 + 10.0
                ul_half_w = 20.0

                if self.saved_bands is None:
                    msp.add_text(
                        "L - SECTION",
                        dxfattribs={"height": 4.5, "layer": "BORDER", "style": "ESP_STYLE", "color": self.COL_BLACK},
                    ).set_placement((center_x, y_lsec_title), align=TextEntityAlignment.BOTTOM_CENTER)
                    msp.add_line(
                        (center_x - ul_half_w, y_lsec_title - 1.2),
                        (center_x + ul_half_w, y_lsec_title - 1.2),
                        dxfattribs={"layer": "BORDER", "color": self.COL_BLACK, "lineweight": 25},
                    )

                # ── 2. Render Top 2D Plan View with Multi-Layer Geometry via PlanDrawer ──
                plan_transform = self.plan_drawer.draw_plan_onto_composite_sheet(
                    msp=msp,
                    reconstructed_line=reconstructed_line,
                    ip_df=ip_c,
                    start_ch=start_ch,
                    end_ch=end_ch,
                    origin_x=plv.x + label_width if self.saved_bands is not None else origin_x,
                    plan_origin_y=plan_origin_y,
                    plan_bot_y=plan_bot_y,
                    plan_top_y=plan_top_y,
                    draw_len_mm=(end_ch - start_ch) * 1000.0 / self.plan_scale if self.saved_bands is not None else draw_len_mm,
                    sheet_width=sheet_width,
                    sheet_height=sheet_height,
                    margin_right=sidebar_width + margin_sheet + sidebar_gap,
                    margin_top=margin_top,
                    bridge_df=bridge_df,
                    vip_df=vip_c,
                    valign_res=valign_res,
                    topo_res=topo_res,
                    epsg_code=align_epsg,
                    align_res=align_res,
                    align_start_ch=base_start_ch,
                    existing_row_line=existing_row_line,
                    viewport=plv if self.saved_bands is not None else None,
                    drawing_edits=drawing_edits,
                ) if show_plan else None

                # ── 2b. Render Brownfield Multi-Track Plan & Profile Overlays ──
                if brownfield_tracks is not None or any(
                    col in sheet_prof_df.columns for col in ("erl_dn_m", "prl_4th_m", "pfl_4th_m")
                ):
                    self._draw_brownfield_overlays(
                        doc=doc,
                        msp=msp,
                        align_res=align_res,
                        brownfield_tracks=brownfield_tracks,
                        sheet_prof_df=sheet_prof_df,
                        start_ch=start_ch,
                        end_ch=end_ch,
                        origin_x=origin_x,
                        draw_len_mm=draw_len_mm,
                        profile_origin_y=profile_origin_y,
                        profile_top_y=profile_top_y,
                        datum_elev=datum_elev,
                        plan_origin_y=plan_origin_y,
                        plan_bot_y=plan_bot_y,
                        plan_top_y=plan_top_y,
                        plan_transform=plan_transform,
                        show_profile=show_profile,
                        show_plan=show_plan,
                    )

                # ── 3. Render Standard 153mm Right Sidebar Panel ──
                if self.saved_bands is not None:
                    if show_profile:
                        msp.add_lwpolyline(
                            [(pv.x, profile_origin_y), (pv.x + pv.w, profile_origin_y),
                             (pv.x + pv.w, profile_top_y), (pv.x, profile_top_y)],
                            close=True, dxfattribs={"layer": "BORDER", "color": self.COL_BLACK},
                        )
                    self._draw_saved_template_boxes(msp, sheet_height)
                elif not self.config.get("drawing", {}).get("preview_skip_sidebar", False):
                    self._draw_right_sidebar(
                        msp=msp,
                        x0=sidebar_x0,
                        x1=sidebar_x1,
                        y0=margin_sheet,
                        y1=sheet_height - margin_sheet,
                        sheet_index=sheet_index,
                        total_sheets=total_sheets,
                        start_ch=start_ch,
                        end_ch=end_ch,
                        ip_df=ip_c,
                        bridge_df=bridge_df,
                        epsg_code=align_epsg,
                        valign_res=valign_res,
                        align_res=align_res,
                        topo_res=topo_res,
                    )

                # ── 4. Post-Scale Modelspace to True Ground Metres (1 CAD unit = 1.0 m) ──
                units_per_mm = self._apply_modelspace_scaling(msp)
                if self.saved_bands is not None:
                    doc.header["$LIMMAX"] = (sheet_width * units_per_mm, sheet_height * units_per_mm)
                    doc.header["$EXTMAX"] = (*doc.header["$LIMMAX"], 0.0)

                saved = False
                final_path = dxf_sheet_path
                for try_suffix in ["", "_updated", "_new", "_v2", "_v3", "_v4"]:
                    try_path = dxf_sheet_path if not try_suffix else dxf_sheet_path.with_stem(dxf_sheet_path.stem + try_suffix)
                    try:
                        doc.saveas(str(try_path))
                        final_path = try_path
                        saved = True
                        break
                    except PermissionError:
                        self.logger.warning("File '%s' is open/locked. Trying next suffix...", try_path.name)
                if not saved:
                    import time
                    ts_path = dxf_sheet_path.with_stem(f"{dxf_sheet_path.stem}_{int(time.time())}")
                    doc.saveas(str(ts_path))
                    final_path = ts_path

                pdf_final_path: Optional[str] = None
                if self.export_pdf:
                    pdf_target = final_path.with_suffix(".pdf")
                    pdf_res = self._export_to_pdf(final_path, pdf_target)
                    if pdf_res and pdf_res.exists():
                        pdf_final_path = str(pdf_res)

                sheet_meta = {
                    "sheet_index": sheet_index,
                    "start_ch": start_ch,
                    "end_ch": end_ch,
                    "datum_elev": datum_elev,
                    "paper_width_mm": sheet_width,
                    "paper_height_mm": sheet_height,
                    "units_per_mm": units_per_mm,
                    "editable_parts": drawing_edits.manifest(msp) if drawing_edits else [],
                    "dxf_path": str(final_path),
                    "pdf_path": pdf_final_path,
                }
                if band_entity_range is not None:
                    sheet_meta["data_bands"] = {
                        "entityRange": band_entity_range,
                        "rows": [
                            {
                                "templateIndex": band.get("template_index"),
                                "heightMm": float(band.get("height_mm", self.esp_drawer.row_height)),
                            } for band in active_bands
                        ],
                    }
                return sheet_meta

            sheet_dxf_paths: list[Path] = []
            sheet_pdf_paths: list[Path] = []
            # ── 1. Complete Continuous Composite Drawing (Full Length DXF) ───
            complete_dxf_path = self.comp_dir / f"{output_prefix}.dxf"
            saved_complete_dxf: Optional[Path] = None
            should_gen_complete = preview_sheet is None and not self.preview_first_sheet and self.saved_bands is None and (
                self.generate_complete_profile or self.max_sheet_length_m <= 0.0
            )

            if should_gen_complete:
                self.logger.info(
                    "Generating complete continuous Composite Plan & Profile (%.1f m to %.1f m)...",
                    base_start_ch,
                    total_length_m,
                )
                complete_meta = _render_composite_chunk(
                    start_ch=base_start_ch,
                    end_ch=total_length_m,
                    sheet_index=1,
                    total_sheets=1,
                    dxf_sheet_path=complete_dxf_path,
                )
                sheets_meta.append(complete_meta)
                saved_complete_dxf = Path(complete_meta["dxf_path"])
                if complete_meta.get("pdf_path"):
                    sheet_pdf_paths.append(Path(complete_meta["pdf_path"]))
                self.logger.info("Saved Complete Composite DXF: %s", complete_meta["dxf_path"])

            # ── 2. Multi-Sheet Chunked Drawings (Smart Curve-Aware Sheet Splits) ─────────
            should_gen_sheets = self.preview_first_sheet or (
                (self.generate_sheet_drawings or self.saved_bands is not None or preview_sheet is not None)
                and self.max_sheet_length_m > 0.0
            )
            if should_gen_sheets:
                ip_df = getattr(hgeom_res, "ip_dataframe", None) if hgeom_res is not None else None
                sheet_ranges = self._compute_smart_sheet_splits(
                    total_length_m, ip_df=ip_df, start_chainage_m=base_start_ch
                )
                if self.preview_first_sheet and preview_sheet is None:
                    sheet_ranges = sheet_ranges[:1]
                num_sheets = len(sheet_ranges)
                if preview_sheet is not None and not 1 <= preview_sheet <= num_sheets:
                    raise ValueError(f"Sheet {preview_sheet} is outside the generated range of {num_sheets} sheets.")
                for i, (start_ch, end_ch) in enumerate(sheet_ranges):
                    if preview_sheet is not None and i + 1 != preview_sheet:
                        continue
                    sheet_name = f"{output_prefix}_sheet{i+1}_km{start_ch/1000.0:.1f}-{end_ch/1000.0:.1f}"
                    dxf_sheet_path = self.comp_dir / f"{sheet_name}.dxf"

                    sheet_meta = _render_composite_chunk(
                        start_ch=start_ch,
                        end_ch=end_ch,
                        sheet_index=i + 1,
                        total_sheets=num_sheets,
                        dxf_sheet_path=dxf_sheet_path,
                    )
                    sheet_dxf_paths.append(Path(sheet_meta["dxf_path"]))
                    if sheet_meta.get("pdf_path"):
                        sheet_pdf_paths.append(Path(sheet_meta["pdf_path"]))
                    sheets_meta.append(sheet_meta)
                    self.logger.info("Saved Composite DXF sheet %d/%d: %s", i + 1, num_sheets, sheet_meta["dxf_path"])

            dxf_paths = sheet_dxf_paths or ([saved_complete_dxf] if saved_complete_dxf is not None else [])
            if not dxf_paths:
                raise CompositeDrawerError("No DXF sheets were written for this alignment.")
            primary_pdf = sheet_pdf_paths[0] if sheet_pdf_paths else None

            return CompositeResult(
                dxf_path=dxf_paths[0],
                dxf_paths=dxf_paths,
                pdf_path=primary_pdf,
                pdf_paths=sheet_pdf_paths,
                metadata={
                    "num_sheets": num_sheets if should_gen_sheets else len(dxf_paths),
                    "total_length_m": total_length_m,
                    "sheets": sheets_meta,
                    "complete_dxf_path": str(saved_complete_dxf) if saved_complete_dxf is not None else None,
                    "pdf_paths": [str(p) for p in sheet_pdf_paths],
                },
            )

        except Exception as exc:
            self.logger.error("Composite Plan & Profile generation failed: %s", exc)
            raise CompositeDrawerError(f"Composite generation failed: {exc}") from exc

    def _draw_right_sidebar(
        self,
        msp: Any,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        sheet_index: int = 1,
        total_sheets: int = 1,
        start_ch: float = 0.0,
        end_ch: float = 0.0,
        ip_df: Optional[pd.DataFrame] = None,
        bridge_df: Optional[pd.DataFrame] = None,
        epsg_code: str = "EPSG:32645",
        valign_res: Optional[Any] = None,
        align_res: Optional[Any] = None,
        topo_res: Optional[Any] = None,
    ) -> None:
        """Render standard Indian Railways 153mm Right Sidebar Box, Authority of Works, and dynamic Notes."""
        color_name = str(self.config.get("drawing", {}).get("sidebar_color", "BLACK")).strip().upper()
        color_map = {
            "RED": self.COL_RED,         # 1
            "YELLOW": self.COL_YELLOW,   # 2
            "GREEN": self.COL_GREEN,     # 3
            "CYAN": self.COL_CYAN,       # 4
            "BLUE": self.COL_BLUE,       # 5
            "MAGENTA": self.COL_MAGENTA, # 6
            "BLACK": self.COL_BLACK,     # 7
            "WHITE": 7,
        }
        sb_color = color_map.get(color_name, self.COL_BLACK)
        sb_lineweight = int(self.config.get("drawing", {}).get("sidebar_lineweight", 35))

        # ── 1. Outer Sidebar Box Frame ───────────────────────────────────────
        msp.add_lwpolyline(
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
            dxfattribs={"layer": "BORDER", "color": sb_color, "lineweight": sb_lineweight},
        )

        # Render sidebar boxes from template_db when present; otherwise fall back to structured SidebarConfig fields
        custom_boxes = self._extract_sidebar_boxes()
        if custom_boxes:
            self._draw_sidebar_from_boxes(msp, custom_boxes, x0, x1, y0, y1, sb_color)
        elif self.template and getattr(self.template, "sidebar", None) is not None:
            self._draw_structured_sidebar(
                msp=msp,
                sidebar=self.template.sidebar,
                x0=x0,
                x1=x1,
                y0=y0,
                y1=y1,
                sb_color=sb_color,
                sheet_index=sheet_index,
                total_sheets=total_sheets,
                start_ch=start_ch,
                end_ch=end_ch,
                ip_df=ip_df,
                bridge_df=bridge_df,
            )

    def _draw_structured_sidebar(
        self,
        msp: Any,
        sidebar: Any,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        sb_color: int,
        sheet_index: int,
        total_sheets: int,
        start_ch: float,
        end_ch: float,
        ip_df: Optional[pd.DataFrame],
        bridge_df: Optional[pd.DataFrame],
    ) -> None:
        """Render typed SidebarConfig (title_block, notes.clauses, schedules) when sidebar.boxes is absent."""
        import textwrap

        pad = 4.0
        tx0, tx1 = x0 + pad, x1 - pad
        avail_w = max(20.0, tx1 - tx0)
        max_chars = max(18, int(avail_w / 1.8))

        # Reserve bottom compartment for Title Block
        tb_h = min(130.0, max(70.0, (y1 - y0) * 0.22))
        tb_top_y = y0 + tb_h
        msp.add_line((x0, tb_top_y), (x1, tb_top_y), dxfattribs={"layer": "BORDER", "color": sb_color, "lineweight": 25})
        self._draw_structured_title_block(
            msp, getattr(sidebar, "title_block", None), tx0, tx1, y0 + pad, tb_top_y - pad,
            sb_color, sheet_index, total_sheets, start_ch, end_ch, max_chars,
        )

        # Top-down cursor for Notes and optional Schedules above Title Block
        cursor_y = y1 - pad
        clauses = getattr(getattr(sidebar, "notes", None), "clauses", None) or []
        if clauses:
            msp.add_text(
                "GENERAL NOTES:",
                dxfattribs={"height": 3.2, "layer": "BORDER", "color": sb_color},
            ).set_placement((tx0, cursor_y), align=TextEntityAlignment.TOP_LEFT)
            cursor_y -= 6.0
            for idx, clause in enumerate(clauses, start=1):
                clean = self._strip_markup(clause).strip()
                if not clean:
                    continue
                for line in textwrap.wrap(f"{idx}. {clean}", width=max_chars):
                    if cursor_y - 3.5 <= tb_top_y + pad:
                        break
                    msp.add_text(
                        line,
                        dxfattribs={"height": 2.3, "layer": "BORDER", "color": sb_color},
                    ).set_placement((tx0, cursor_y), align=TextEntityAlignment.TOP_LEFT)
                    cursor_y -= 3.6
            cursor_y -= 3.0

        # Optional Curve & Bridge Schedules in remaining middle space
        curve_cfg = getattr(sidebar, "curve_schedule", None)
        if curve_cfg is not None and getattr(curve_cfg, "enabled", True) and ip_df is not None and not ip_df.empty:
            cursor_y = self._draw_structured_schedule(
                msp, "CURVE SCHEDULE", ip_df, ("chainage_m", "radius_m", "deflection_deg"),
                start_ch, end_ch, x0, x1, tx0, cursor_y, tb_top_y + pad, sb_color, max_chars,
            )

        bridge_cfg = getattr(sidebar, "bridge_schedule", None)
        if bridge_cfg is not None and getattr(bridge_cfg, "enabled", True) and bridge_df is not None and not bridge_df.empty:
            self._draw_structured_schedule(
                msp, "BRIDGE SCHEDULE", bridge_df, ("chainage_m", "bridge_no", "span_m"),
                start_ch, end_ch, x0, x1, tx0, cursor_y, tb_top_y + pad, sb_color, max_chars,
            )

    def _draw_structured_title_block(
        self,
        msp: Any,
        tb: Any,
        tx0: float,
        tx1: float,
        by0: float,
        by1: float,
        sb_color: int,
        sheet_index: int,
        total_sheets: int,
        start_ch: float,
        end_ch: float,
        max_chars: int,
    ) -> None:
        """Render TitleBlock metadata inside the bottom compartment of the right sidebar."""
        import textwrap

        cx = (tx0 + tx1) / 2.0
        y = by1
        entries = [
            (getattr(tb, "zonal_railway", "INDIAN RAILWAYS"), 3.8),
            (getattr(tb, "division", "HEADQUARTERS"), 2.8),
            (getattr(tb, "project_name", "NEW B.G. CORRIDOR"), 2.8),
            (getattr(tb, "drawing_title", "COMPOSITE PLAN AND LONGITUDINAL SECTION"), 2.6),
            (f"CH: {start_ch:.0f}m TO {end_ch:.0f}m", 2.5),
            (f"SHEET {sheet_index} OF {total_sheets}", 3.0),
        ]
        for text_val, text_h in entries:
            for line in textwrap.wrap(self._strip_markup(text_val), width=max_chars):
                if y - text_h < by0:
                    return
                msp.add_text(
                    line,
                    dxfattribs={"height": text_h, "layer": "BORDER", "color": sb_color},
                ).set_placement((cx, y), align=TextEntityAlignment.TOP_CENTER)
                y -= text_h + 2.2

    def _draw_structured_schedule(
        self,
        msp: Any,
        title: str,
        df: pd.DataFrame,
        cols: tuple[str, ...],
        start_ch: float,
        end_ch: float,
        x0: float,
        x1: float,
        tx0: float,
        cursor_y: float,
        min_y: float,
        sb_color: int,
        max_chars: int,
    ) -> float:
        """Render a compact schedule block for curves or bridges in the sidebar."""
        if cursor_y - 12.0 <= min_y:
            return cursor_y
        msp.add_line((x0, cursor_y + 1.5), (x1, cursor_y + 1.5), dxfattribs={"layer": "BORDER", "color": sb_color, "lineweight": 18})
        msp.add_text(
            title,
            dxfattribs={"height": 3.0, "layer": "BORDER", "color": sb_color},
        ).set_placement((tx0, cursor_y), align=TextEntityAlignment.TOP_LEFT)
        cursor_y -= 5.0

        sub_df = df
        if "chainage_m" in df.columns:
            sub_df = df[(df["chainage_m"] >= start_ch - 0.01) & (df["chainage_m"] <= end_ch + 0.01)]
        avail_cols = [c for c in cols if c in sub_df.columns]
        for _, row in sub_df.head(12).iterrows():
            if cursor_y - 3.5 <= min_y:
                break
            summary = " | ".join(f"{c.split('_')[0]}:{row[c]}" for c in avail_cols)[:max_chars]
            msp.add_text(
                summary,
                dxfattribs={"height": 2.2, "layer": "BORDER", "color": sb_color},
            ).set_placement((tx0, cursor_y), align=TextEntityAlignment.TOP_LEFT)
            cursor_y -= 3.5
        return cursor_y - 3.0

    @staticmethod
    def _strip_markup(raw_text: str) -> str:
        """Remove HTML/color markup tags used by the web template designer."""
        import re
        cleaned = re.sub(r"</?(?:u|b)>", "", str(raw_text or ""), flags=re.IGNORECASE)
        return re.sub(r"</?c(?:=#[0-9a-fA-F]{6})?>", "", cleaned, flags=re.IGNORECASE)

    def _draw_saved_template_boxes(self, msp: Any, sheet_height: float) -> None:
        if self.saved_template_graphics is not None:
            from ezdxf import xref

            loader = xref.Loader(self.saved_template_graphics, msp.doc, xref.ConflictPolicy.NUM_PREFIX)
            allowed = {"LINE", "LWPOLYLINE", "CIRCLE", "ARC", "TEXT", "MTEXT", "SOLID", "HATCH"}
            if any(entity.dxftype() not in allowed for entity in self.saved_template_graphics.modelspace()):
                raise ValueError("Saved template graphics contain an unsupported DXF entity.")
            loader.load_modelspace(msp)
            loader.execute()
            return

        for box in getattr(self.template.sidebar, "boxes", None) or []:
            if not isinstance(box, dict):
                continue
            kind = box.get("kind")
            if kind == "view" or box.get("sectionKey") == "hydraulic" or box.get("id") in ("box-bands", "box-wr-bands"):
                continue
            x, y, w, h = (float(box.get(key, 0) or 0) for key in ("x", "y", "w", "h"))
            if w <= 0 or h <= 0:
                continue
            top, bottom = sheet_height - y, sheet_height - y - h
            if box.get("previewElement") == "divider" or kind == "divider":
                color = self.esp_drawer._template_rgb(box.get("strokeColor"))
                lineweight = round(float(box.get("strokeWidthMm") or 0.18) * 100)
                lineweight = min(ezdxf.lldxf.const.VALID_DXF_LINEWEIGHTS, key=lambda v: abs(v - lineweight))
                if box.get("dividerDirection") == "vertical":
                    start, end = (x + w / 2, bottom), (x + w / 2, top)
                else:
                    start, end = (x, top - h / 2), (x + w, top - h / 2)
                entity = msp.add_line(start, end, dxfattribs={"layer": "BORDER", "lineweight": lineweight})
                if color is not None:
                    entity.rgb = color
            elif box.get("tableColumns") or box.get("tableRows"):
                self._draw_sidebar_table_box(msp, box, x, bottom, x + w, top, self.COL_BLACK)
            else:
                self._draw_sidebar_text_box(msp, box, x, bottom, x + w, top, self.COL_BLACK)

    def _extract_sidebar_boxes(self) -> list[dict[str, Any]]:
        """Filter template.sidebar.boxes to right-sidebar items only."""
        if not self.template or not getattr(self.template, "sidebar", None):
            return []
        raw_boxes = getattr(self.template.sidebar, "boxes", None)
        if not raw_boxes or not isinstance(raw_boxes, list):
            return []

        sheet_w = float(getattr(self.template, "sheet_width_mm", 1189.0) or 1189.0)
        excluded_keys = {
            "plan", "elv", "hydraulic",
            "divider-80-20", "divider-plan-profile", "divider-profile-bands",
        }
        excluded_prefixes = (
            "box-plan", "box-profile", "box-bands",
            "div-wr-vertical-partition", "div-wr-horiz-",
            "div-rdso-vertical-partition", "div-rdso-horiz-",
        )

        sidebar_boxes: list[dict[str, Any]] = []
        for box in raw_boxes:
            if not isinstance(box, dict):
                continue
            b_id = str(box.get("id", "")).lower()
            s_key = str(box.get("sectionKey", "")).lower()
            kind = str(box.get("kind", "")).lower()
            if kind == "view" or s_key in excluded_keys or b_id.startswith(excluded_prefixes):
                continue
            bx = float(box.get("x", 0.0) or 0.0)
            bw = float(box.get("w", 0.0) or 0.0)
            if (bx + bw * 0.5) < (sheet_w * 0.65):
                continue
            sidebar_boxes.append(box)
        return sidebar_boxes

    def _draw_sidebar_from_boxes(
        self,
        msp: Any,
        boxes: list[dict[str, Any]],
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        sb_color: int,
    ) -> None:
        """Map sidebar.boxes into the DXF right-sidebar bounds and render each box."""
        pad = 2.5
        tx0, tx1 = x0 + pad, x1 - pad
        ty0, ty1 = y0 + pad, y1 - pad
        target_w = max(10.0, tx1 - tx0)
        target_h = max(10.0, ty1 - ty0)

        src_x0 = min(float(b.get("x", 0.0) or 0.0) for b in boxes)
        src_y0 = min(float(b.get("y", 0.0) or 0.0) for b in boxes)
        src_x1 = max(float(b.get("x", 0.0) or 0.0) + float(b.get("w", 0.0) or 0.0) for b in boxes)
        src_y1 = max(float(b.get("y", 0.0) or 0.0) + float(b.get("h", 0.0) or 0.0) for b in boxes)
        src_w = max(1.0, src_x1 - src_x0)
        src_h = max(1.0, src_y1 - src_y0)

        sx = target_w / src_w
        sy = target_h / src_h

        for box in boxes:
            bx0 = tx0 + (float(box.get("x", 0.0) or 0.0) - src_x0) * sx
            bx1 = bx0 + float(box.get("w", 0.0) or 0.0) * sx
            by1 = ty1 - (float(box.get("y", 0.0) or 0.0) - src_y0) * sy
            by0 = by1 - float(box.get("h", 0.0) or 0.0) * sy

            if box.get("previewElement") == "divider" or box.get("kind") == "divider":
                ymid = (by0 + by1) / 2.0
                msp.add_line((bx0, ymid), (bx1, ymid), dxfattribs={"layer": "BORDER", "color": sb_color, "lineweight": 18})
            elif box.get("tableColumns") or box.get("tableRows"):
                self._draw_sidebar_table_box(msp, box, bx0, by0, bx1, by1, sb_color)
            else:
                self._draw_sidebar_text_box(msp, box, bx0, by0, bx1, by1, sb_color)

    def _draw_sidebar_table_box(
        self,
        msp: Any,
        box: dict[str, Any],
        bx0: float,
        by0: float,
        bx1: float,
        by1: float,
        sb_color: int,
    ) -> None:
        """Render a sidebar table box (title block, legend, speed params, TBM list, etc.)."""
        cols = [str(c) for c in (box.get("tableColumns") or [])]
        body_rows = [[str(cell) for cell in r] for r in (box.get("tableRows") or [])]
        all_rows = ([cols] if cols else []) + body_rows
        if not all_rows:
            return

        num_rows = len(all_rows)
        num_cols = max(len(r) for r in all_rows)
        if num_cols <= 0:
            return

        msp.add_lwpolyline(
            [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)],
            dxfattribs={"layer": "TITLE_BLOCK", "color": sb_color, "lineweight": 25},
        )

        col_w = (bx1 - bx0) / num_cols
        row_h = (by1 - by0) / num_rows
        text_h = min(2.2, max(1.2, row_h * 0.42))

        for r_idx in range(1, num_rows):
            ry = by1 - r_idx * row_h
            msp.add_line((bx0, ry), (bx1, ry), dxfattribs={"layer": "TITLE_BLOCK", "color": sb_color, "lineweight": 13})
        for c_idx in range(1, num_cols):
            cx = bx0 + c_idx * col_w
            msp.add_line((cx, by0), (cx, by1), dxfattribs={"layer": "TITLE_BLOCK", "color": sb_color, "lineweight": 13})

        max_chars = max(8, int((col_w - 2.0) / (text_h * 0.58)))
        for r_idx, row in enumerate(all_rows):
            row_top = by1 - r_idx * row_h
            row_mid = row_top - row_h / 2.0
            is_header = bool(cols) and r_idx == 0
            t_color = self.COL_RED if is_header else self.COL_BLACK
            for c_idx in range(num_cols):
                raw_cell = row[c_idx] if c_idx < len(row) else ""
                cell_text = self._strip_markup(raw_cell).strip()
                if not cell_text:
                    continue
                wrapped = textwrap.wrap(cell_text, width=max_chars)[:2]
                cx = bx0 + c_idx * col_w + 1.2
                if len(wrapped) == 1:
                    msp.add_text(
                        wrapped[0],
                        dxfattribs={"height": text_h, "layer": "TITLE_BLOCK", "style": "ESP_STYLE", "color": t_color},
                    ).set_placement((cx, row_mid), align=TextEntityAlignment.MIDDLE_LEFT)
                else:
                    line_gap = text_h * 1.25
                    for l_idx, line in enumerate(wrapped):
                        ly = row_mid + (0.5 - l_idx) * line_gap
                        msp.add_text(
                            line,
                            dxfattribs={"height": text_h * 0.9, "layer": "TITLE_BLOCK", "style": "ESP_STYLE", "color": t_color},
                        ).set_placement((cx, ly), align=TextEntityAlignment.MIDDLE_LEFT)

    def _draw_sidebar_text_box(
        self,
        msp: Any,
        box: dict[str, Any],
        bx0: float,
        by0: float,
        bx1: float,
        by1: float,
        sb_color: int,
    ) -> None:
        """Render a sidebar notes or text box with markup stripped."""
        msp.add_lwpolyline(
            [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)],
            dxfattribs={"layer": "BORDER", "color": sb_color, "lineweight": 20},
        )
        raw = box.get("text") or "\n".join(box.get("notesLines") or [])
        cleaned = self._strip_markup(str(raw or ""))
        if not cleaned.strip():
            return

        box_w = max(10.0, bx1 - bx0)
        text_h = min(2.4, max(1.5, float(box.get("fontSizeMm") or 2.2)))
        line_step = text_h * 1.55
        wrap_chars = max(18, int((box_w - 4.0) / (text_h * 0.58)))
        curr_y = by1 - 3.5

        for para in cleaned.split("\n"):
            p = para.strip()
            if not p:
                curr_y -= line_step * 0.6
                continue
            for line in textwrap.wrap(p, width=wrap_chars):
                if curr_y < by0 + 2.0:
                    return
                msp.add_text(
                    line,
                    dxfattribs={"height": text_h, "layer": "TITLE_BLOCK", "style": "ESP_STYLE", "color": self.COL_BLACK},
                ).set_placement((bx0 + 2.0, curr_y), align=TextEntityAlignment.TOP_LEFT)
                curr_y -= line_step

    def generate_from_inputs(
        self,
        output_prefix: str = "composite_plan_profile",
        brownfield_tracks: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Run the complete end-to-end Railway ESP pipeline to generate Composite DXF sheets."""
        from modules.read_kml import KMLReader
        from modules.generate_chainage import ChainageGenerator
        from modules.dem_reader import DEMReader
        from modules.elevation_sampler import ElevationSampler, EGLResult
        from modules.horizontal_geometry import HorizontalGeometry
        from modules.vertical_alignment import VerticalAlignment
        from modules.earthwork import Earthwork
        from modules.topo_analyzer import TopoAnalyzer
        from modules.alignment_validator import AlignmentValidator

        paths_cfg = self.config.get("paths", {})
        kml_p_str = paths_cfg.get("kml_path")
        if not kml_p_str:
            raise ValueError("Missing required 'paths.kml_path' in configuration.")
        kml_p = Path(kml_p_str)
        dem_p_str = paths_cfg.get("dem_path")
        dem_p = Path(dem_p_str) if dem_p_str else Path("")
        survey_p_str = paths_cfg.get("survey_csv_path", paths_cfg.get("survey_levels_path"))
        survey_p = Path(survey_p_str) if survey_p_str else None
        lsec_p_str = paths_cfg.get("lsection_excel_path")
        lsec_p = Path(lsec_p_str) if lsec_p_str else None
        bridge_p_str = paths_cfg.get("bridge_list_path")
        bridge_p = Path(bridge_p_str) if bridge_p_str else None
        curve_excel_p = Path(paths_cfg.get("curve_excel_path", "")) if paths_cfg.get("curve_excel_path") else None

        self.logger.info("Step 1: Reading alignment from %s...", kml_p.name)
        kml_result = KMLReader(self.config).read(kml_p)

        self.logger.info("Step 2: Generating chainage stations along alignment...")
        chainage_result = ChainageGenerator(self.config).generate(kml_result)

        egl_df = chainage_result.dataframe.copy()
        egl_df["elevation_m"] = np.nan
        egl_df["formation_level_m"] = np.nan
        egl_df["existing_formation_level_m"] = np.nan
        egl_df["existing_rail_level_m"] = np.nan
        egl_result = EGLResult(dataframe=egl_df, metadata={"source": "auto", "min_elevation": 0.0, "max_elevation": 0.0})

        if lsec_p and lsec_p.exists():
            self.logger.info("Step 3: Loading ground elevations & formation levels from master Excel %s (Direct Excel Mode)...", lsec_p.name)
            s_df = pd.read_excel(lsec_p) if lsec_p.suffix.lower() in [".xlsx", ".xls"] else pd.read_csv(lsec_p)
            s_cols = {str(c).strip().lower(): c for c in s_df.columns}
            ch_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["chainage", "ch", "station", "chainage (m)"])), None)
            gl_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["ground line", "ground level", "ground_level", "elevation_m", "ogl", "egl", "existing_ground_level"])), None)
            pfl_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["proposed formation level", "proposed_formation_level", "formation_level", "fl", "pfl"])), None)
            efl_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["existing formation level", "existing_formation_level", "efl", "ex_formation_level"])), None)
            erl_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["existing rail level", "existing_rail_level", "erl", "ex_rail_level"])), None)
            prl_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["proposed rail level", "proposed_rail_level", "prop rail level", "prl"])), None)
            cut_fill_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["bank/cutting", "bank cutting", "cut/fill", "cut_fill", "bank", "cutting"])), None)
            diff_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["dif. between", "diff between", "diff_rail", "difference"])), None)

            if ch_col is not None and len(s_df) >= 2:
                # Direct Excel Mode: Adopt exact Excel chainages as the master profile grid
                s_df = s_df.dropna(subset=[ch_col]).copy()
                s_df["_ch"] = pd.to_numeric(s_df[ch_col], errors="coerce")
                s_df = s_df.dropna(subset=["_ch"]).sort_values("_ch").reset_index(drop=True)

                master_df = pd.DataFrame()
                master_df["chainage_m"] = s_df["_ch"].astype(float)
                master_df["elevation_m"] = pd.to_numeric(s_df[gl_col], errors="coerce").astype(float) if gl_col else np.nan
                master_df["formation_level_m"] = pd.to_numeric(s_df[pfl_col], errors="coerce").astype(float) if pfl_col else np.nan
                master_df["proposed_rail_level_m"] = pd.to_numeric(s_df[prl_col], errors="coerce").astype(float) if prl_col else np.nan
                master_df["existing_formation_level_m"] = pd.to_numeric(s_df[efl_col], errors="coerce").astype(float) if efl_col else np.nan
                master_df["existing_rail_level_m"] = pd.to_numeric(s_df[erl_col], errors="coerce").astype(float) if erl_col else np.nan
                if cut_fill_col:
                    master_df["cut_fill_m"] = pd.to_numeric(s_df[cut_fill_col], errors="coerce").astype(float)
                if diff_col:
                    master_df["diff_rail_level_m"] = pd.to_numeric(s_df[diff_col], errors="coerce").astype(float)

                # Preserve all extra/custom bandValues columns (e.g. track_center, km_stone)
                mapped_source_cols = {
                    "_ch", ch_col, gl_col, pfl_col, efl_col, erl_col, prl_col, cut_fill_col, diff_col
                }
                for extra_col in s_df.columns:
                    if extra_col in mapped_source_cols or extra_col in master_df.columns:
                        continue
                    master_df[extra_col] = s_df[extra_col].values

                level_cols = [
                    "elevation_m",
                    "formation_level_m",
                    "proposed_rail_level_m",
                    "existing_formation_level_m",
                    "existing_rail_level_m",
                ]
                master_df = master_df.dropna(subset=level_cols, how="all").reset_index(drop=True)

                # Project spatial coordinates from KML chainage
                kml_df = chainage_result.dataframe
                if "easting_m" in kml_df.columns and "northing_m" in kml_df.columns:
                    kml_chs = kml_df["chainage_m"].values.astype(float)
                    master_df["easting_m"] = np.interp(master_df["chainage_m"].values, kml_chs, kml_df["easting_m"].values.astype(float))
                    master_df["northing_m"] = np.interp(master_df["chainage_m"].values, kml_chs, kml_df["northing_m"].values.astype(float))

                egl_result = EGLResult(dataframe=master_df, metadata={"source": "excel_direct", "file": lsec_p.name})
        elif dem_p and dem_p.exists():
            try:
                self.logger.info("Step 3: Sampling ground elevations from DEM %s...", dem_p.name)
                dem_result = DEMReader(self.config).read(dem_p, target_crs=kml_result.utm_info.epsg_str)
                egl_result = ElevationSampler(self.config).sample(chainage_result, dem_result)
                egl_result.dataframe["formation_level_m"] = np.nan
                egl_result.dataframe["existing_formation_level_m"] = np.nan
                egl_result.dataframe["existing_rail_level_m"] = np.nan
            except Exception as e_dem:
                self.logger.warning("Could not sample DEM (%s): %s", dem_p.name, e_dem)

        if survey_p and survey_p.exists() and (not lsec_p or not lsec_p.exists()):
            s_df = pd.read_excel(survey_p) if survey_p.suffix.lower() in [".xlsx", ".xls"] else pd.read_csv(survey_p)
            s_cols = {str(c).strip().lower(): c for c in s_df.columns}
            ch_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["chainage", "ch", "station", "chainage (m)"])), None)
            efl_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["existing formation level", "existing_formation_level", "efl", "ex_formation_level"])), None)
            erl_col = next((col_name for col_key, col_name in s_cols.items() if any(sub in col_key for sub in ["existing rail level", "existing_rail_level", "erl", "ex_rail_level"])), None)
            if ch_col is not None:
                for _, r in s_df.iterrows():
                    c_val = float(r[ch_col])
                    idx_m = egl_result.dataframe[abs(egl_result.dataframe["chainage_m"] - c_val) < 1.0].index
                    if not idx_m.empty:
                        if efl_col is not None and pd.notna(r[efl_col]):
                            egl_result.dataframe.loc[idx_m[0], "existing_formation_level_m"] = float(r[efl_col])
                        if erl_col is not None and pd.notna(r[erl_col]):
                            egl_result.dataframe.loc[idx_m[0], "existing_rail_level_m"] = float(r[erl_col])

        db_curves = self.config.get("curve_band_segments")
        if db_curves is not None:
            self.logger.info("Step 4: Using %d Backend DB curve records (skipping KML re-detection)...", len(db_curves))
            hgeom_result = self._hgeom_from_curve_band_segments(db_curves, kml_result)
        elif curve_excel_p and curve_excel_p.exists():
            self.logger.info("Step 4: Loading horizontal curve geometry from Excel schedule %s...", curve_excel_p.name)
            from modules.curve_excel_reader import CurveExcelReader
            hgeom_result = CurveExcelReader(self.config).read_curve_schedule(curve_excel_p, alignment_result=kml_result)
        else:
            self.logger.info("Step 4: Computing horizontal curve geometry from KML polyline...")
            hgeom_result = HorizontalGeometry(self.config).analyze(kml_result)

        self.logger.info("Step 5: Analyzing Topomap GIS layers for proposed bridges & RUBs...")
        topo_analyzer = TopoAnalyzer(self.config)
        topo_result = topo_analyzer.analyze(kml_result)
        export_csv_enabled = bool(self.config.get("paths", {}).get("export_csv", self.config.get("export_csv", False)))
        if export_csv_enabled:
            topo_analyzer.export_csv(topo_result, str(self.outputs_dir))

        bridge_df = None
        if bridge_p and bridge_p.exists():
            self.logger.info("Step 6b: Loading bridge list from %s...", bridge_p.name)
            bridge_df = pd.read_excel(bridge_p, sheet_name="Bridge List", header=0)
            bridge_df.columns = [str(c).strip() for c in bridge_df.columns]
            self.logger.info("Loaded %d raw bridge entries from %s", len(bridge_df), bridge_p.name)

        grad_p_str = paths_cfg.get("gradient_excel_path")
        grad_p = Path(grad_p_str) if grad_p_str else None
        self.logger.info("Step 6: Designing vertical profile (PFL & PRL)...")
        valign_result = VerticalAlignment(self.config).design(
            egl_result,
            hgeom_result,
            topo_result,
            survey_csv_path=survey_p if (survey_p is not None and survey_p.exists()) else None,
            bridge_df=bridge_df,
            gradient_excel_path=grad_p if (grad_p is not None and grad_p.exists()) else None,
        )

        self.logger.info("Step 7: Calculating cut/fill earthwork heights...")
        earthwork_result = Earthwork(self.config).calculate(valign_result)

        # Step 8: Validation skipped for now
        self.logger.info("Step 8: Validation skipped for now.")
        val_result = None
        val_csv_path = None

        if export_csv_enabled:
            VerticalAlignment(self.config).export_csv(valign_result, str(self.outputs_dir))
            HorizontalGeometry(self.config).export_csv(hgeom_result, str(self.outputs_dir / "horizontal_geometry.csv"))

        self.logger.info("Step 9: Drawing Composite Plan View & L-Section Profile CAD DXF...")
        comp_result = self.draw_composite(
            align_res=kml_result,
            hgeom_res=hgeom_result,
            valign_res=valign_result,
            topo_res=topo_result,
            bridge_df=bridge_df,
            output_prefix=output_prefix,
            brownfield_tracks=brownfield_tracks,
        )

        self.logger.info("========================================================")
        self.logger.info("  COMPOSITE PLAN & PROFILE GENERATION COMPLETE!         ")
        self.logger.info("========================================================")
        if len(comp_result.dxf_paths) > 1:
            self.logger.info("Generated %d Composite Sheets (max 5 km per sheet):", len(comp_result.dxf_paths))
            for idx, dxf_p in enumerate(comp_result.dxf_paths, 1):
                pdf_info = ""
                if idx - 1 < len(comp_result.pdf_paths):
                    pdf_info = f" | PDF: {comp_result.pdf_paths[idx - 1]}"
                self.logger.info("  - Sheet #%d DXF: %s%s", idx, dxf_p, pdf_info)
        else:
            self.logger.info("CAD DXF Drawing : %s", comp_result.dxf_path)
            if comp_result.pdf_path:
                self.logger.info("PDF Drawing     : %s", comp_result.pdf_path)

        if export_csv_enabled:
            self.logger.info("VIP Summary CSV : %s/vertical_ips.csv", self.outputs_dir)
            self.logger.info("Profile Data CSV : %s/chainage_formation_levels.csv", self.outputs_dir)
            if val_csv_path:
                self.logger.info("IRS/RDSO Validation : %s", val_csv_path)

        return {
            "composite_result": comp_result,
            "valign_result": valign_result,
            "hgeom_result": hgeom_result,
            "earthwork_result": earthwork_result,
            "topo_result": topo_result,
            "validation_result": val_result,
        }

    def _draw_brownfield_overlays(
        self,
        doc: Any,
        msp: Any,
        align_res: Any,
        brownfield_tracks: Optional[Any],
        sheet_prof_df: pd.DataFrame,
        start_ch: float,
        end_ch: float,
        origin_x: float,
        draw_len_mm: float,
        profile_origin_y: float,
        profile_top_y: float,
        datum_elev: float,
        plan_origin_y: float,
        plan_bot_y: float,
        plan_top_y: float,
        plan_transform: Optional[Any] = None,
        show_profile: bool = True,
        show_plan: bool = True,
    ) -> None:
        """Render multi-track Brownfield Plan lines and 4th-line / dual-existing profile curves."""
        bf_cfg = self.config.get("brownfield", {})
        styles_cfg = bf_cfg.get("track_styles", {})
        prof_styles = bf_cfg.get("profile_styles", {})

        # Ensure custom brownfield layers exist
        for style in styles_cfg.values():
            if not isinstance(style, dict):
                continue
            lname = str(style.get("layer", ""))
            if lname and lname not in doc.layers:
                doc.layers.add(
                    name=lname,
                    color=int(style.get("color", self.COL_WHITE)),
                    lineweight=int(style.get("lineweight", 25)),
                    linetype=str(style.get("linetype", "Continuous")),
                )

        # 1. Profile overlays (Existing DN, Proposed 4th Line PFL/PRL)
        if show_profile and not sheet_prof_df.empty and "chainage_m" in sheet_prof_df.columns and self.h_scale > 0 and self.v_scale > 0:
            ch_vals = sheet_prof_df["chainage_m"].to_numpy(dtype=float)
            x_scale = 1000.0 / float(self.h_scale)
            y_scale = 1000.0 / float(self.v_scale)
            # Give the preview separate layer names for the plan and the profile.
            fourth_profile_layer = "PROFILE_4TH_TRACK" if self.preview_first_sheet else "PROPOSED_4TH_TRACK"
            if self.preview_first_sheet and fourth_profile_layer not in doc.layers:
                doc.layers.add(name=fourth_profile_layer, color=int(prof_styles.get("prl_4th_color", 6)))
            extra_series = [
                ("erl_dn_m", "PROFILE_ERL", int(prof_styles.get("erl_color", 7)), 20),
                ("pfl_4th_m", fourth_profile_layer, int(prof_styles.get("pfl_4th_color", 6)), 30),
                ("prl_4th_m", fourth_profile_layer, int(prof_styles.get("prl_4th_color", 6)), 20),
            ]
            for col_name, layer_name, col_aci, lw in extra_series:
                if col_name not in sheet_prof_df.columns:
                    continue
                vals = pd.to_numeric(sheet_prof_df[col_name], errors="coerce").to_numpy(dtype=float)
                pts: list[tuple[float, float]] = []
                for ch_m, elev_m in zip(ch_vals, vals):
                    if not math.isfinite(elev_m):
                        if len(pts) >= 2:
                            msp.add_lwpolyline(pts, dxfattribs={"layer": layer_name, "color": col_aci, "lineweight": lw})
                        pts = []
                        continue
                    sx = origin_x + (ch_m - start_ch) * x_scale
                    sy = profile_origin_y + (elev_m - datum_elev) * y_scale
                    sy = min(max(sy, profile_origin_y), profile_top_y)
                    pts.append((sx, sy))
                if len(pts) >= 2:
                    msp.add_lwpolyline(pts, dxfattribs={"layer": layer_name, "color": col_aci, "lineweight": lw})

        # 2. Plan View multi-track overlays (Existing UP/DN + Proposed 4th line)
        if not show_plan or brownfield_tracks is None:
            return

        from modules.corridor_mode_config import PlanRenderingPolicy
        from shapely.geometry import LineString as ShapelyLineString, box as shapely_box

        render_policy = PlanRenderingPolicy.from_config(self.config, template=getattr(self, "template", None))

        if plan_transform is not None:
            _to_paper = plan_transform
        else:
            ref_line = getattr(align_res, "alignment_line", None) or getattr(align_res, "line_utm", None)
            if ref_line is None or ref_line.length <= 0.0:
                return

            p0 = ref_line.interpolate(max(0.0, float(start_ch)))
            p1 = ref_line.interpolate(min(ref_line.length, float(end_ch)))
            theta = math.atan2(p1.y - p0.y, p1.x - p0.x)
            cos_t, sin_t = math.cos(-theta), math.sin(-theta)
            plan_scale = float(self.config.get("drawing", {}).get("plan_scale", self.h_scale))
            scale_mm = 1000.0 / plan_scale if plan_scale > 0 else 0.2

            def _to_paper(gx: float, gy: float) -> tuple[float, float]:
                dx, dy = gx - p0.x, gy - p0.y
                rx = dx * cos_t - dy * sin_t
                ry = dx * sin_t + dy * cos_t
                return origin_x + rx * scale_mm, plan_origin_y + ry * scale_mm

        clip_box = shapely_box(origin_x + 1.0, plan_bot_y + 1.0, origin_x + draw_len_mm - 1.0, plan_top_y - 1.0)

        extra_tracks = list(getattr(brownfield_tracks, "existing_tracks", [])) + list(
            getattr(brownfield_tracks, "proposed_tracks", [])[1:]
        )
        for track in extra_tracks:
            t_line = getattr(track.alignment, "alignment_line", None) or getattr(track.alignment, "line_utm", None)
            if t_line is not None and t_line.length > 0.0:
                step_m = max(1.0, render_policy.overlay_sample_step_m)
                dists = list(np.arange(0.0, t_line.length, step_m)) + [t_line.length]
                coords = [(t_line.interpolate(float(d)).x, t_line.interpolate(float(d)).y) for d in dists]
            else:
                coords = list(getattr(track.alignment, "utm_coords", []))
            if len(coords) < 2:
                continue
            paper_pts = [_to_paper(float(pt[0]), float(pt[1])) for pt in coords]
            if render_policy.clip_overlays_to_plan_viewport:
                clipped_geom = ShapelyLineString(paper_pts).intersection(clip_box)
                if clipped_geom.is_empty:
                    continue
                parts = list(clipped_geom.geoms) if hasattr(clipped_geom, "geoms") else [clipped_geom]
            else:
                parts = [ShapelyLineString(paper_pts)]
            label_placed = False
            for part in parts:
                part_coords = list(getattr(part, "coords", []))
                if len(part_coords) < 2:
                    continue
                msp.add_lwpolyline(
                    part_coords,
                    dxfattribs={
                        "layer": track.layer,
                        "color": track.color,
                        "lineweight": track.lineweight,
                    },
                )
                if not label_placed:
                    mid_pt = part_coords[len(part_coords) // 2]
                    msp.add_text(
                        track.label,
                        dxfattribs={
                            "height": render_policy.overlay_label_height_mm,
                            "layer": track.layer,
                            "style": "ESP_STYLE",
                            "color": track.color,
                        },
                    ).set_placement(
                        (mid_pt[0], mid_pt[1] + render_policy.overlay_label_offset_mm),
                        align=TextEntityAlignment.BOTTOM_CENTER,
                    )
                    label_placed = True

    @staticmethod
    def _hgeom_from_curve_band_segments(segments: list[dict[str, Any]], kml_result: Any) -> Any:
        """Build HGeomResult directly from Backend DB curve_band_segments without KML re-detection."""
        from modules.horizontal_geometry import HGeomResult

        align_line = getattr(kml_result, "alignment_line", None) if kml_result is not None else None
        records: list[dict[str, Any]] = []
        for idx, row in enumerate(segments):
            radius = float(row.get("radius_m", 0.0) or 0.0)
            if radius <= 0.0:
                continue
            ls_val = max(0.0, float(row.get("transition_length_m", 0.0) or 0.0))
            lc_val = max(0.0, float(row.get("circular_length_m", row.get("circular_curve_length_m", 0.0)) or 0.0))
            total_len = float(row.get("total_length_m", row.get("curve_length_m", 0.0)) or 0.0)
            tptc = float(row.get("ts_chainage_m", row.get("tptc_chainage_m", 0.0)) or 0.0)
            ctpt = float(row.get("st_chainage_m", row.get("ctpt_chainage_m", tptc + total_len)) or 0.0)
            if total_len <= 0.0 and ctpt > tptc:
                total_len = ctpt - tptc
            tpcc = float(row.get("sc_chainage_m", row.get("tpcc_chainage_m", tptc + ls_val)) or 0.0)
            ctpc = float(row.get("cs_chainage_m", row.get("ctpc_chainage_m", ctpt - ls_val)) or 0.0)
            center_ch = float(row.get("chainage_m", (tptc + ctpt) / 2.0 if ctpt > tptc else tptc) or 0.0)
            delta = float(row.get("deflection_deg", row.get("deflection_angle_deg", 0.0)) or 0.0)
            degree = float(row.get("degree", row.get("degree_of_curve", 1750.0 / radius)) or (1750.0 / radius))
            cant_mm = float(row.get("cant_mm", 0.0) or 0.0)
            direction = str(row.get("direction", "RHS") or "RHS").strip().upper()
            curve_no = str(row.get("curve_no", f"C-{idx + 1}") or f"C-{idx + 1}")
            shift_val = float(row.get("shift_m", 0.0) or 0.0)
            if shift_val <= 0.0 and ls_val > 0.0:
                shift_val = (ls_val ** 2) / (24.0 * radius)
            tl_val = pd.to_numeric(row.get("tangent_length_m"), errors="coerce")
            if not math.isfinite(tl_val) or tl_val <= 0.0:
                tl_val = (ls_val / 2.0) + (radius + shift_val) * math.tan(math.radians(abs(delta)) / 2.0) if delta else 0.0
            speed = pd.to_numeric(row.get("speed_kmph"), errors="coerce")

            easting, northing = 0.0, 0.0
            if align_line is not None and not align_line.is_empty and align_line.length > 0:
                pt = align_line.interpolate(max(0.0, min(float(align_line.length), center_ch)))
                easting, northing = float(pt.x), float(pt.y)

            records.append({
                "ip_index": idx + 1,
                "curve_no": curve_no,
                "easting": easting,
                "northing": northing,
                "chainage_m": round(center_ch, 2),
                "deflection_deg": delta,
                "deflection_angle_deg": abs(delta),
                "direction": direction,
                "radius_m": radius,
                "degree_of_curve": degree,
                "transition_length_m": ls_val,
                "shift_m": round(shift_val, 4),
                "tangent_length_m": round(tl_val, 3),
                **({"permissible_speed_kmph": float(speed)} if math.isfinite(speed) and speed > 0.0 else {}),
                "circular_curve_length_m": lc_val,
                "curve_length_m": total_len,
                "tptc_chainage_m": round(tptc, 3),
                "tpcc_chainage_m": round(tpcc, 3),
                "ctpc_chainage_m": round(ctpc, 3),
                "ctpt_chainage_m": round(ctpt, 3),
                "cant_mm": cant_mm,
                "track_type": row.get("track_type", "PROPOSED"),
                "line_label": row.get("line_label", ""),
            })

        df_ips = pd.DataFrame(records)
        return HGeomResult(
            ip_dataframe=df_ips,
            metadata={"source": "Backend DB curve_band_segments", "total_ips": len(df_ips)},
        )


if __name__ == "__main__":
    import yaml

    cfg_path = Path("config/config.yaml")
    if not cfg_path.exists():
        cfg_path = _ROOT / "config" / "config.yaml"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    drawer = CompositeDrawer(cfg)
    drawer.generate_from_inputs(output_prefix="OP_2_update_composite")
