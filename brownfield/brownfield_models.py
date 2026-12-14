"""
Module: brownfield/brownfield_models.py
Purpose: Pydantic request/response schemas and job state models for Brownfield
         Composite Plan & L-Section generation (Doubling, Tripling, Quadrupling).
Standards: RDSO GE:G-1 / IRPWM / Indian Railways SOD (BG)
"""
from __future__ import annotations

import asyncio
import time
from enum import Enum
from typing import Any, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from template_models import GeometryBandStyles


class BrownfieldScope(str, Enum):
    """Supported Brownfield corridor scopes."""

    DOUBLING = "doubling"
    TRIPLING = "tripling"
    THIRD_LINE = "third_line"
    QUADRUPLING = "quadrupling"
    FOURTH_LINE = "fourth_line"

    @classmethod
    def normalize(cls, raw: Optional[str]) -> BrownfieldScope:
        """Normalize scope strings from DB/UI/API into canonical BrownfieldScope."""
        val = (raw or "doubling").strip().lower().replace("-", "_").replace(" ", "_")
        mapping = {
            "doubling": cls.DOUBLING,
            "2nd_line": cls.DOUBLING,
            "second_line": cls.DOUBLING,
            "tripling": cls.TRIPLING,
            "3rd_line": cls.THIRD_LINE,
            "third_line": cls.THIRD_LINE,
            "quadrupling": cls.QUADRUPLING,
            "3rd_4th_line": cls.QUADRUPLING,
            "3rd_and_4th_line": cls.QUADRUPLING,
            "4th_line": cls.FOURTH_LINE,
            "fourth_line": cls.FOURTH_LINE,
        }
        return mapping.get(val, cls.DOUBLING)


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TrackKmlInput(BaseModel):
    """Explicit track KML/KMZ URL entry for multi-track brownfield corridors."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    track_type: str = Field(
        ...,
        validation_alias=AliasChoices("track_type", "trackType"),
        description="Track role: EXISTING | EXISTING_UP | EXISTING_DN | PROPOSED | PROPOSED_2ND | PROPOSED_3RD | PROPOSED_4TH",
    )
    track_name: Optional[str] = Field(
        None,
        validation_alias=AliasChoices("track_name", "trackName"),
        description="Display label for the track",
    )
    kml_url: str = Field(
        ...,
        validation_alias=AliasChoices("kml_url", "kmlUrl"),
        description="S3/HTTPS/local path to KML/KMZ file",
    )


class BrownfieldCompositeGenerateRequest(GeometryBandStyles):
    """Request payload to generate Brownfield Composite Plan & L-Section sheets from DB."""

    model_config = ConfigDict(extra="ignore")

    version_id: str = Field(..., description="UUID of lsection_versions row to generate")
    brownfield_scope: Optional[BrownfieldScope] = Field(
        None,
        description="doubling | tripling | third_line | quadrupling | fourth_line; auto-detected from template if omitted",
    )
    user_id: Optional[str] = Field(None, description="Optional UUID of requesting user for audit columns")
    output_prefix: Optional[str] = Field(None, description="Optional filename prefix for generated DXF/PDF sheets")
    existing_kml_urls: list[str] = Field(
        default_factory=list,
        description="Ordered existing track KMLs: [Existing] for doubling, [UP, DN] for tripling/quadrupling",
    )
    proposed_kml_urls: list[str] = Field(
        default_factory=list,
        description="Ordered proposed track KMLs: [2nd/3rd] for doubling/tripling, [3rd, 4th] for quadrupling",
    )
    track_kmls: list[TrackKmlInput] = Field(
        default_factory=list,
        description="Alternative typed track KML list (merged with existing_kml_urls / proposed_kml_urls)",
    )
    chainage_interval_m: Optional[float] = Field(None, ge=5.0, le=100.0)
    start_chainage_m: Optional[float] = Field(None)
    end_chainage_m: Optional[float] = Field(None)
    generate_complete_profile: bool = Field(False)
    generate_sheet_drawings: bool = Field(True)
    export_pdf: bool = Field(False)
    s3_output_bucket: Optional[str] = Field(None)
    s3_output_prefix: Optional[str] = Field(None)
    custom_bands: Optional[list[dict[str, Any]]] = Field(
        None, validation_alias=AliasChoices("custom_bands", "customBands"),
    )
    template_id: Optional[str] = Field(None, validation_alias=AliasChoices("template_id", "templateId"))
    template: Optional[Any] = Field(None, validation_alias=AliasChoices("template", "activeTemplate"))


class BrownfieldPreviewResponse(BaseModel):
    """Pre-flight readiness & KML requirement validation response."""

    version_id: str
    brownfield_scope: str
    ready_to_generate: bool
    required_existing_kmls: int
    required_proposed_kmls: int
    found_existing_kmls: int
    found_proposed_kmls: int
    verification_status: str
    warnings: list[str] = Field(default_factory=list)


class BrownfieldGenerateAcceptedResponse(BaseModel):
    """Immediate 202 Accepted response for async Brownfield generation job."""

    job_id: str
    version_id: str
    brownfield_scope: str
    status: str
    status_url: str
    stream_url: str


class BrownfieldSheetItem(BaseModel):
    """Generated composite sheet metadata aligned 1-to-1 with public.lsection_sheets."""

    sheet_id: Optional[str] = None
    sheet_number: int
    title: str
    start_chainage_m: float
    end_chainage_m: float
    datum_rl_m: float
    dxf_url: Optional[str] = None
    pdf_url: Optional[str] = None


class BrownfieldJobStatusResponse(BaseModel):
    """Job status and sheet manifest for Brownfield composite generation."""

    job_id: str
    version_id: str
    brownfield_scope: Optional[str] = None
    status: str
    progress_percent: int
    verification_status: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    sheets: list[BrownfieldSheetItem] = Field(default_factory=list)
    error: Optional[str] = None


class BrownfieldJobRecord:
    """In-memory runtime state for an async Brownfield generation job."""

    def __init__(self, job_id: str, version_id: str, brownfield_scope: str = "doubling") -> None:
        self.job_id = job_id
        self.version_id = version_id
        self.brownfield_scope = brownfield_scope
        self.status = JobStatus.QUEUED
        self.progress_percent = 0
        self.verification_status: Optional[str] = None
        self.warnings: list[str] = []
        self.sheets: list[BrownfieldSheetItem] = []
        self.error: Optional[str] = None
        self.created_at = time.time()
        self.updated_at = time.time()
        self.subscribers: list[asyncio.Queue[dict[str, Any]]] = []
