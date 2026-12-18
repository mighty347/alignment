"""
Pydantic Schemas and Enums for Railway L-Section Sheet Layout Templates.
Standards: RDSO / Indian Railways BG CAD Standards.
Supports 4 dynamic layout compartments:
  1. plan_viewport
  2. profile_viewport
  3. data_bands
  4. sidebar
"""
from __future__ import annotations

import math
import re
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import (
    AliasChoices, BaseModel, ConfigDict, Field, ValidationError, ValidationInfo,
    ValidatorFunctionWrapHandler, field_validator, model_validator,
)

from utils.logger import get_logger


logger = get_logger(__name__)


class _BandStyle(str, Enum):
    @classmethod
    def _missing_(cls, value: object):
        if isinstance(value, str):
            key = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
            return cls._value2member_map_.get(key) or cls._aliases().get(key)
        return None


class CurveBandStyle(_BandStyle):
    RDSO_TRANSITION = "rdso_transition"
    RDSO_PDF = "rdso_pdf"
    FULL_CIRCULAR = "full_circular"
    SLOPED_TRANSITION = "sloped_transition"
    TRAPEZOID = "trapezoid"
    BLOCK_ENVELOPE = "block_envelope"
    LEGACY_ARC = "arc"
    MINIMAL_LINE = "minimal_line"

    @classmethod
    def _aliases(cls):
        return {
            "rdso": cls.RDSO_TRANSITION,
            "transition_circular_arc": cls.RDSO_TRANSITION,
            "rdso_transition_circular_arc": cls.RDSO_TRANSITION,
            "rdso_sheet": cls.RDSO_PDF,
            "rdso_pdf_style": cls.RDSO_PDF,
            "rdso_sheet_pdf_style": cls.RDSO_PDF,
            "circular": cls.FULL_CIRCULAR,
            "circular_only": cls.FULL_CIRCULAR,
            "full_circular_arch": cls.FULL_CIRCULAR,
            "full_circular_arch_tptc1_tptc2": cls.FULL_CIRCULAR,
            "sloped": cls.SLOPED_TRANSITION,
            "sloped_transition_circular": cls.SLOPED_TRANSITION,
            "block": cls.BLOCK_ENVELOPE,
            "transition_block": cls.BLOCK_ENVELOPE,
            "minimal": cls.MINIMAL_LINE,
        }


class GradientBandStyle(_BandStyle):
    RDSO_SLOPE = "rdso_slope"
    RDSO_PDF = "rdso_pdf"
    DIAGONAL = "diagonal"
    STEPPED = "stepped"
    FLAT_LABEL = "flat_label"

    @classmethod
    def _aliases(cls):
        return {
            "rdso": cls.RDSO_SLOPE,
            "rdso_slope_pvi_diamonds": cls.RDSO_SLOPE,
            "rdso_pvi_diamond": cls.RDSO_SLOPE,
            "rdso_sheet": cls.RDSO_PDF,
            "rdso_pdf_style": cls.RDSO_PDF,
            "rdso_sheet_pdf_style": cls.RDSO_PDF,
            "diagonal_slope_simple": cls.DIAGONAL,
            "flat": cls.FLAT_LABEL,
        }


class GeometryBandStyles(BaseModel):
    """Optional display styles for the horizontal and vertical geometry bands."""

    curve_style: Optional[CurveBandStyle] = Field(
        None, alias="curveStyle",
        validation_alias=AliasChoices("curveStyle", "curve_style", "curveDiagramStyle"),
    )
    gradient_style: Optional[GradientBandStyle] = Field(
        None, alias="gradientStyle",
        validation_alias=AliasChoices("gradientStyle", "gradient_style", "gradientDiagramStyle"),
    )

    @field_validator("curve_style", "gradient_style", mode="wrap")
    @classmethod
    def validate_optional_style(
        cls, value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo,
    ) -> Optional[CurveBandStyle | GradientBandStyle]:
        if isinstance(value, str) and not value.strip():
            return None
        try:
            return handler(value)
        except ValidationError:
            logger.warning("Ignoring unsupported DXF %s", info.field_name)
            return None


class PlanViewportConfig(BaseModel):
    """Configuration for Top Region: 2D Track Alignment Plan Viewport."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    x: float = Field(25.0, description="X offset in paper mm from left sheet margin")
    y: float = Field(20.0, description="Y offset in paper mm from sheet margin")
    w: float = Field(964.0, description="Width of plan viewport in paper mm")
    h: float = Field(360.0, description="Height of plan viewport in paper mm")
    scale: float = Field(5000.0, description="Plan horizontal scale denominator (e.g. 5000 for 1:5000)")
    tick_interval_m: float = Field(100.0, alias="tickIntervalM", description="Stationing/chainage tick interval in ground meters")
    show_north_arrow: bool = Field(True, alias="showNorthArrow", description="Whether to render the North Arrow block")
    plan_rendering: Optional[Dict[str, Any]] = Field(
        default=None,
        alias="planRendering",
        description="Optional per-template overrides for PlanRenderingPolicy",
    )

    @field_validator("w", "h", "scale", "tick_interval_m")
    @classmethod
    def validate_positive_dimensions(cls, v: float, info) -> float:
        if v <= 0:
            raise ValueError(f"{info.field_name} must be strictly positive, got {v}")
        return float(v)


class ProfileViewportConfig(GeometryBandStyles):
    """Configuration for Bottom Region: Elevation Profile Viewport."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    x: float = Field(25.0, description="X offset in paper mm")
    y: float = Field(390.0, description="Y offset in paper mm")
    w: float = Field(964.0, description="Width of profile viewport in paper mm")
    h: float = Field(220.0, description="Height of profile viewport in paper mm")
    h_scale: float = Field(5000.0, alias="hScale", description="Profile horizontal scale (e.g. 5000 for 1:5000)")
    v_scale: float = Field(500.0, alias="vScale", description="Profile vertical scale (e.g. 500 for 1:500)")
    datum_round_step_m: float = Field(5.0, alias="datumRoundStepM", description="Datum level rounding step in meters (e.g. 5.0m)")
    datum_clearance_m: float = Field(20.0, alias="datumClearanceM", description="Buffer clearance below lowest EGL in meters")
    custom_datum_m: Optional[float] = Field(None, alias="customDatumM", allow_inf_nan=False)

    @field_validator("w", "h", "h_scale", "v_scale", "datum_round_step_m")
    @classmethod
    def validate_positive_values(cls, v: float, info) -> float:
        if v <= 0:
            raise ValueError(f"{info.field_name} must be strictly positive, got {v}")
        return float(v)

    @property
    def vertical_exaggeration(self) -> float:
        """Vertical exaggeration ratio = h_scale / v_scale (typically 10.0x for Indian Railways)."""
        return self.h_scale / self.v_scale


class BandRenderStyle(BaseModel):
    render_style: Optional[str] = Field(
        None, alias="renderStyle",
        validation_alias=AliasChoices(
            "renderStyle", "render_style", "curveStyle", "curve_style", "curveDiagramStyle",
            "gradientStyle", "gradient_style", "gradientDiagramStyle", "style",
        ),
    )

    @field_validator("render_style", mode="before")
    @classmethod
    def read_style_name(cls, value: object) -> Optional[str]:
        return (value.strip() or None) if isinstance(value, str) else None


class DataBandItem(BandRenderStyle):
    """Single strip in the ordered L-Section Profile Data Bands."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    key: str = Field(..., description="Unique technical identifier for band (e.g. proposed_rail_level, gradient)")
    label: str = Field(..., description="Human-readable title drawn in the left header label column")
    height_mm: float = Field(18.0, alias="heightMm", description="Row height in paper mm (standard 18mm or 24mm)")
    enabled: bool = Field(True, description="Whether this band is actively rendered on the sheet")
    source_type: Optional[str] = Field(None, alias="sourceType")
    track_type: Optional[str] = Field(None, alias="trackType")
    label_color: Optional[str] = Field(None, alias="labelColor")
    value_color: Optional[str] = Field(None, alias="valueColor")
    accent_color: Optional[str] = Field(None, alias="accentColor")
    bg_color: Optional[str] = Field(None, alias="bgColor")

    @field_validator("height_mm")
    @classmethod
    def validate_height(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Band height must be positive, got {v}")
        return float(v)


class SidebarNotes(BaseModel):
    """General Engineering Notes clauses (RDSO Clauses 1 to 11)."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    clauses: List[str] = Field(default_factory=list, description="Ordered list of numbered engineering clauses")


class SidebarRect(BaseModel):
    """Bounding box for schedules in the right sidebar (Curve Schedule, Bridge Schedule)."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    enabled: bool = Field(True, description="Toggle schedule visibility")
    x: float = Field(1004.0, description="X coordinate in paper mm")
    y: float = Field(350.0, description="Y coordinate in paper mm")
    w: float = Field(165.0, description="Width in paper mm")
    h: float = Field(160.0, description="Height in paper mm")


class SidebarTitleBlock(BaseModel):
    """Zonal Railway and Division title block metadata."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    zonal_railway: str = Field("INDIAN RAILWAYS", alias="zonalRailway")
    division: str = Field("HEADQUARTERS", alias="division")
    project_name: str = Field("NEW B.G. CORRIDOR", alias="projectName")
    drawing_title: str = Field("COMPOSITE PLAN AND LONGITUDINAL SECTION", alias="drawingTitle")


class SidebarConfig(BaseModel):
    """Configuration for the 185mm RDSO Right Sidebar."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    notes: SidebarNotes = Field(default_factory=SidebarNotes)
    curve_schedule: Optional[SidebarRect] = Field(default=None, alias="curveSchedule")
    bridge_schedule: Optional[SidebarRect] = Field(default=None, alias="bridgeSchedule")
    title_block: SidebarTitleBlock = Field(default_factory=SidebarTitleBlock, alias="titleBlock")
    bands_viewport: Optional[SidebarRect] = Field(None, alias="bandsViewport")
    label_column_width_mm: float = Field(35.0, alias="labelColumnWidthMm", gt=0, allow_inf_nan=False)
    drawing_dxf: Optional[str] = Field(None, alias="drawingDxf")
    preview_edits: Dict[str, "SheetDrawingEdit"] = Field(default_factory=dict, alias="previewEdits")


class SheetDrawingEdit(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    dx_mm: float = Field(0.0, alias="dxMm", allow_inf_nan=False)
    dy_mm: float = Field(0.0, alias="dyMm", allow_inf_nan=False)
    hidden: bool = False
    text: Dict[str, str] = Field(default_factory=dict)
    column_widths_mm: Dict[int, float] = Field(default_factory=dict, alias="columnWidthsMm")
    row_heights_mm: Dict[int, float] = Field(default_factory=dict, alias="rowHeightsMm")


class LSectionSheetTemplate(GeometryBandStyles):
    """Complete Model for RDSO L-Section Sheet Template.
    Enforces multi-tenancy attributes and the 4 dynamic layout compartments.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    id: str = Field(..., description="Unique template identifier (e.g. rdso-a0-greenfield-standard)")
    user_id: Optional[str] = Field(None, alias="userId")
    organization_id: str = Field("SYSTEM", alias="organizationId")
    name: str = Field(..., description="Template title")
    kind: str = Field("Organisation", description="'Starter' | 'Organisation' | 'Saved'")
    created_by: str = Field("Organisation member", alias="createdBy")
    description: str = Field("", description="Template description")
    corridor_type: str = Field("greenfield", alias="corridorType", description="'greenfield' | 'doubling' | 'quadrupling'")
    paper: str = Field("A0", description="'A0' | 'A1' | 'Roll-915'")

    # Physical sheet dimensions in mm
    sheet_width_mm: float = Field(1189.0, alias="sheetWidthMm", description="A0 standard = 1189 mm")
    sheet_height_mm: float = Field(841.0, alias="sheetHeightMm", description="A0 standard = 841 mm")
    sidebar_width_mm: float = Field(185.0, alias="sidebarWidthMm", description="RDSO standard right panel = 185 mm")

    # 4 Dynamic Layout Compartments
    plan_viewport: PlanViewportConfig = Field(default_factory=PlanViewportConfig, alias="planViewport")
    profile_viewport: ProfileViewportConfig = Field(default_factory=ProfileViewportConfig, alias="profileViewport")
    data_bands: List[DataBandItem] = Field(default_factory=list, alias="dataBands")
    sidebar: SidebarConfig = Field(default_factory=SidebarConfig)

    # Status & Flags
    is_public: bool = Field(False, alias="isPublic")
    is_default: bool = Field(False, alias="isDefault")

    @field_validator("sheet_width_mm", "sheet_height_mm", "sidebar_width_mm")
    @classmethod
    def validate_positive_sheet_dimensions(cls, v: float, info) -> float:
        if v <= 0:
            raise ValueError(f"{info.field_name} must be strictly positive, got {v}")
        return float(v)

    @model_validator(mode="after")
    def validate_layout_consistency(self, info: ValidationInfo) -> LSectionSheetTemplate:
        """Validate that viewports and sidebar fit within sheet dimensions."""
        if self.sidebar_width_mm >= self.sheet_width_mm:
            raise ValueError(
                f"sidebar_width_mm ({self.sidebar_width_mm}) must be strictly less than sheet_width_mm ({self.sheet_width_mm})"
            )

        # Plan viewport boundary check
        if self.plan_viewport.x + self.plan_viewport.w > self.sheet_width_mm:
            raise ValueError(
                f"plan_viewport horizontal boundary ({self.plan_viewport.x + self.plan_viewport.w} mm) "
                f"exceeds sheet width ({self.sheet_width_mm} mm)"
            )

        # Profile viewport boundary check
        if self.profile_viewport.x + self.profile_viewport.w > self.sheet_width_mm:
            raise ValueError(
                f"profile_viewport horizontal boundary ({self.profile_viewport.x + self.profile_viewport.w} mm) "
                f"exceeds sheet width ({self.sheet_width_mm} mm)"
            )

        # Vertical boundary & non-overlap checks (top-down coordinates)
        plan_bottom = self.plan_viewport.y + self.plan_viewport.h
        profile_bottom = self.profile_viewport.y + self.profile_viewport.h

        if plan_bottom > self.sheet_height_mm:
            raise ValueError(
                f"plan_viewport vertical boundary ({plan_bottom} mm) "
                f"exceeds sheet height ({self.sheet_height_mm} mm)"
            )

        if profile_bottom > self.sheet_height_mm:
            raise ValueError(
                f"profile_viewport vertical boundary ({profile_bottom} mm) "
                f"exceeds sheet height ({self.sheet_height_mm} mm)"
            )

        if plan_bottom > self.profile_viewport.y:
            raise ValueError(
                f"plan_viewport bottom ({plan_bottom} mm) overlaps "
                f"profile_viewport top ({self.profile_viewport.y} mm)"
            )

        bands = self.saved_bands_viewport
        total_bands_h = self.calculate_total_bands_height_mm()
        if bands is not None:
            if (
                bands.x < 0 or bands.y < profile_bottom - 1e-3
                or bands.w <= self.sidebar.label_column_width_mm or bands.h <= 0
                or bands.x + bands.w > self.sheet_width_mm + 1e-3
                or bands.y + bands.h > self.sheet_height_mm + 1e-3
            ):
                raise ValueError("The data bands rectangle must fit below the profile on the saved sheet.")
            bands_removed = self.sidebar.preview_edits.get("view:hydraulic")
            if total_bands_h > bands.h + 1e-3 and not (bands_removed and bands_removed.hidden):
                raise ValueError(f"Data bands need {total_bands_h - bands.h:.1f} mm more space on the fixed sheet.")
            return self

        required_height_mm = profile_bottom + total_bands_h
        if (
            total_bands_h > 0
            and required_height_mm > self.sheet_height_mm
            and not (info.context or {}).get("fit_bands_on_render")
        ):
            raise ValueError(
                f"profile_viewport + enabled data_bands ({required_height_mm} mm) "
                f"exceeds sheet height ({self.sheet_height_mm} mm)"
            )

        return self

    @property
    def saved_bands_viewport(self) -> Optional[SidebarRect]:
        if self.sidebar.bands_viewport is not None:
            return self.sidebar.bands_viewport
        for box in getattr(self.sidebar, "boxes", None) or []:
            if isinstance(box, dict) and (
                box.get("id") in ("box-bands", "box-wr-bands")
                or box.get("sectionKey") == "hydraulic" and box.get("kind") == "table"
            ):
                return SidebarRect.model_validate(box)
        return None

    def get_enabled_bands(self) -> List[DataBandItem]:
        """Return only actively enabled data bands."""
        return [band for band in self.data_bands if band.enabled]

    def calculate_total_bands_height_mm(self) -> float:
        """Calculate total vertical height occupied by enabled data bands in mm."""
        return sum(band.height_mm for band in self.get_enabled_bands())

    def calculate_datum_elevation(self, lowest_egl: float) -> float:
        """Calculate RDSO datum elevation in meters based on configured clearance and rounding step.
        Formula: floor((lowest_egl - datum_clearance_m) / datum_round_step_m) * datum_round_step_m
        """
        step = self.profile_viewport.datum_round_step_m
        clearance = self.profile_viewport.datum_clearance_m
        return math.floor((lowest_egl - clearance) / step) * step

    def get_available_drawing_length_m(self) -> float:
        """Returns maximum ground length in meters that can be plotted on one sheet
        at the configured horizontal scale.
        """
        # Drawing area width in mm * (h_scale / 1000) = ground meters
        return (self.profile_viewport.w * self.profile_viewport.h_scale) / 1000.0

