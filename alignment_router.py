"""
Module: service/alignment/alignment_router.py
Purpose: FastAPI APIRouter for Railway Alignment Detection, Fast DTM Surface Sampling,
         and Survey Centerline Extraction.
Standards: RDSO / Indian Railways BG
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
from typing import Any, List, Optional, Tuple
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge
import yaml

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

try:
    from alignment.config import __file__ as _cfg_file
    CONFIG_PATH = Path(_cfg_file).resolve().parent / "alignment_config.yaml"
except Exception:
    CONFIG_PATH = Path(__file__).resolve().parent / "config/alignment_config.yaml"

if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).resolve().parents[2] / "future_alignment_studio/config/alignment_config.yaml"

with CONFIG_PATH.open(encoding="utf-8") as _f:
    CONFIG = yaml.safe_load(_f)

try:
    from alignment.utils.logger import get_logger
    from alignment.alignment_models import DetectCurvesResponse, DetectedCurveItem, PlanProfileResponse
    from alignment.geospatial.kml_ingestor import KMLAlignmentIngestor
    from alignment.horizontal.pi_detector import detect_pis
    from alignment.horizontal.curve_solver import CurveDirection, HorizontalCurveSolver
    from alignment.horizontal.alignment_curve_calculator import AlignmentCurveCalculator, CalculatedAlignment
    from alignment.horizontal.reverse_curve import solve_reverse_curve_between_tangents
except ImportError:
    from utils.logger import get_logger
    from alignment_models import DetectCurvesResponse, DetectedCurveItem, PlanProfileResponse
    from geospatial.kml_ingestor import KMLAlignmentIngestor
    from horizontal.pi_detector import detect_pis
    from horizontal.curve_solver import CurveDirection, HorizontalCurveSolver
    from horizontal.alignment_curve_calculator import AlignmentCurveCalculator, CalculatedAlignment
    from horizontal.reverse_curve import solve_reverse_curve_between_tangents

logger = get_logger("AlignmentServiceRouter")

router = APIRouter(tags=["Railway Alignment Detection Service"])

MIB = 1024 * 1024
MAX_UPLOAD_BYTES = int(os.environ.get("ESP_ALIGNMENT_MAX_UPLOAD_MIB", "100")) * MIB
MAX_KML_BYTES = int(os.environ.get("ESP_ALIGNMENT_MAX_KML_MIB", "100")) * MIB


# ------------------------------------------------------------------------------
# Helpers: KML Corridor Stitching & Geometry Serialization
# ------------------------------------------------------------------------------
def _remove_collinear_foldbacks(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Strip ~180-degree backtracking coordinate glitches (e.g., overlapping KML stitch artifacts)."""
    if len(coords) < 3:
        return list(coords)
    avg_lat = sum(p[1] for p in coords) / len(coords)
    lon_scale = max(0.1, math.cos(math.radians(avg_lat)))
    stack: list[tuple[float, float]] = [coords[0], coords[1]]
    for pt in coords[2:]:
        while len(stack) >= 2:
            a, b = stack[-2], stack[-1]
            dx1, dy1 = (b[0] - a[0]) * lon_scale, b[1] - a[1]
            dx2, dy2 = (pt[0] - b[0]) * lon_scale, pt[1] - b[1]
            l1_sq = dx1 * dx1 + dy1 * dy1
            l2_sq = dx2 * dx2 + dy2 * dy2
            if l1_sq <= 1e-18:
                stack.pop()
                continue
            if l2_sq <= 1e-18:
                break
            dot = dx1 * dx2 + dy1 * dy2
            if dot < 0.0 and (dot * dot) >= (0.998001 * l1_sq * l2_sq):  # cos <= -0.999 (>= ~177.4 deg)
                stack.pop()
                continue
            break
        if stack[-1] != pt:
            stack.append(pt)
    return stack if len(stack) >= 2 else list(coords)


def _extract_and_stitch_corridors(data: bytes, is_kmz: bool) -> tuple[list[tuple[str, list[tuple[float, float]]]], list[dict[str, Any]]]:
    """Extract and stitch fragmented LineString coordinates from KML/KMZ into continuous paths."""
    if is_kmz:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = [
                item for item in archive.infolist()
                if item.filename.lower().endswith(".kml") and not item.is_dir()
            ]
            if not entries:
                raise ValueError("KMZ archive contains no .kml document")
            kml_entry = next((e for e in entries if e.filename.lower().endswith("doc.kml")), entries[0])
            if kml_entry.file_size > MAX_KML_BYTES:
                raise ValueError(f"KML inside KMZ exceeds {MAX_KML_BYTES // MIB} MiB limit")
            data = archive.read(kml_entry)

    root = ET.fromstring(data)
    raw_lines: list[tuple[str, str]] = []
    stack = [(root, "")]
    while stack:
        node, parent_name = stack.pop()
        tag = node.tag.rsplit("}", 1)[-1]
        name = parent_name
        if tag in ("Placemark", "Folder", "Document"):
            name = next(
                ((c.text or "").strip() for c in node if c.tag.rsplit("}", 1)[-1] == "name" and (c.text or "").strip()),
                parent_name,
            )
        if tag == "LineString":
            coord_nodes = [c for c in node if c.tag.rsplit("}", 1)[-1] == "coordinates"]
            if len(coord_nodes) == 1 and coord_nodes[0].text and coord_nodes[0].text.strip():
                raw_lines.append((name, coord_nodes[0].text.strip()))
        stack.extend((child, name) for child in reversed(list(node)))

    if not raw_lines:
        raise ValueError("No LineString corridor found in KML file")

    parsed_lines: list[tuple[str, list[tuple[float, float]]]] = []
    for idx, (name, text) in enumerate(raw_lines):
        pts: list[tuple[float, float]] = []
        for chunk in text.split():
            parts = chunk.split(",")
            if len(parts) >= 2:
                try:
                    lon, lat = float(parts[0]), float(parts[1])
                    if math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90:
                        if not pts or (pts[-1][0] != lon or pts[-1][1] != lat):
                            pts.append((lon, lat))
                except ValueError:
                    continue
        if len(pts) >= 2:
            parsed_lines.append((name or f"Line {idx + 1}", _remove_collinear_foldbacks(pts)))

    if not parsed_lines:
        raise ValueError("No valid coordinates found in LineString elements")

    if len(parsed_lines) == 1:
        return [parsed_lines[0]], []

    shapely_geoms = [LineString(pts) for _, pts in parsed_lines]
    try:
        merged = linemerge(shapely_geoms)
        if merged.geom_type == "LineString":
            merged_parts = [merged]
        elif merged.geom_type == "MultiLineString":
            merged_parts = list(merged.geoms)
        else:
            merged_parts = shapely_geoms
    except Exception:
        merged_parts = shapely_geoms

    sorted_parts = sorted(merged_parts, key=lambda g: g.length, reverse=True)
    corridors: list[list[tuple[float, float]]] = []
    while sorted_parts:
        cur = list(sorted_parts.pop(0).coords)
        changed = True
        while changed and sorted_parts:
            changed = False
            best_idx = -1
            best_d = float("inf")
            conn_start = False
            rev = False
            for i, p in enumerate(sorted_parts):
                pc = list(p.coords)
                d1 = (pc[-1][0] - cur[0][0]) ** 2 + (pc[-1][1] - cur[0][1]) ** 2
                if d1 < best_d:
                    best_d = d1; best_idx = i; conn_start = True; rev = False
                d2 = (pc[0][0] - cur[0][0]) ** 2 + (pc[0][1] - cur[0][1]) ** 2
                if d2 < best_d:
                    best_d = d2; best_idx = i; conn_start = True; rev = True
                d3 = (pc[0][0] - cur[-1][0]) ** 2 + (pc[0][1] - cur[-1][1]) ** 2
                if d3 < best_d:
                    best_d = d3; best_idx = i; conn_start = False; rev = False
                d4 = (pc[-1][0] - cur[-1][0]) ** 2 + (pc[-1][1] - cur[-1][1]) ** 2
                if d4 < best_d:
                    best_d = d4; best_idx = i; conn_start = False; rev = True
            if best_d < (0.0005) ** 2:
                matched = sorted_parts.pop(best_idx)
                add_c = list(matched.coords)
                if rev:
                    add_c.reverse()
                if conn_start:
                    cur = add_c[:-1] + cur
                else:
                    cur = cur + add_c[1:]
                changed = True
        corridors.append(cur)

    final_corridors: list[tuple[str, list[tuple[float, float]]]] = []
    options: list[dict[str, Any]] = []
    for idx, c in enumerate(corridors):
        clean_c = _remove_collinear_foldbacks(c)
        name = f"Corridor {idx + 1}"
        final_corridors.append((name, clean_c))
        if len(corridors) > 1:
            l_deg = sum(math.hypot(clean_c[i+1][0] - clean_c[i][0], clean_c[i+1][1] - clean_c[i][1]) for i in range(len(clean_c)-1))
            options.append({
                "index": idx,
                "name": name,
                "point_count": len(clean_c),
                "length_km": round((l_deg * 111000.0) / 1000.0, 2),
                "start": f"{clean_c[0][0]},{clean_c[0][1]}",
                "end": f"{clean_c[-1][0]},{clean_c[-1][1]}",
            })

    return final_corridors, options


def _serialize_calculated_alignment(calculated: CalculatedAlignment, start_chainage_m: float = 0.0) -> dict[str, Any]:
    """Serialize CalculatedAlignment geometry elements into JSON."""
    geom_elements = []
    for elem in calculated.elements:
        el_dict: dict[str, Any] = {
            "element_id": elem.element_id,
            "element_type": elem.element_type.value,
            "start_chainage_m": elem.start_chainage_m,
            "end_chainage_m": elem.end_chainage_m,
            "length_m": elem.length_m,
            "points": [{"x": pt[0], "y": pt[1]} for pt in elem.points],
            "curve_id": elem.curve_id,
        }
        if elem.arc_geom is not None:
            el_dict["arc_geom"] = {
                "center_x": elem.arc_geom.center_easting_m,
                "center_y": elem.arc_geom.center_northing_m,
                "radius_m": elem.arc_geom.radius_m,
                "start_angle_deg": elem.arc_geom.start_angle_deg,
                "end_angle_deg": elem.arc_geom.end_angle_deg,
                "sweep_angle_deg": elem.arc_geom.sweep_angle_deg,
                "direction": elem.arc_geom.direction.value,
                "start_point": {"x": elem.arc_geom.start_point[0], "y": elem.arc_geom.start_point[1]},
                "end_point": {"x": elem.arc_geom.end_point[0], "y": elem.arc_geom.end_point[1]},
            }
        geom_elements.append(el_dict)

    return {
        "total_length_m": calculated.total_length_m,
        "start_chainage_m": float(start_chainage_m),
        "elements": geom_elements,
        "curves": [asdict(c) for c in calculated.curves],
        "tangent_points": [asdict(tp) for tp in calculated.tangent_points],
        "critical_stations": calculated.critical_stations,
        "warnings": list(calculated.summary.get("warnings", [])),
    }


def _detect(
    data: bytes,
    is_kmz: bool,
    tolerance: float,
    angle: float,
    line_index: Optional[int] = None,
    start_chainage_m: float = 0.0,
    design_speed_kmh: Optional[float] = None,
) -> DetectCurvesResponse:
    """Core calculation worker for horizontal alignment PI & curve detection."""
    corridors, _options = _extract_and_stitch_corridors(data, is_kmz)
    if not corridors:
        raise ValueError("No LineString corridor found in KML/KMZ file")

    idx = 0 if line_index is None or line_index >= len(corridors) else line_index
    _name, coords = corridors[idx]

    if len(coords) < 2:
        raise ValueError("Selected corridor requires at least two coordinates")

    ingestor = KMLAlignmentIngestor(CONFIG["railway_standards"]["chainage_interval_m"])
    epsg = ingestor.detect_utm_epsg(sum(p[0] for p in coords) / len(coords), sum(p[1] for p in coords) / len(coords))
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    projected = [transformer.transform(*pt) for pt in coords]

    stations, epsg = ingestor.process_and_resample(
        coords,
        target_epsg=epsg,
        start_chainage_m=start_chainage_m,
    )

    curve_std = CONFIG.get("curve_standards", {})
    candidates = detect_pis(
        stations,
        simplification_tolerance_m=tolerance,
        minimum_deflection_deg=angle,
        merge_continuous_curves=curve_std.get("merge_continuous_curves", True),
        max_group_gap_m=curve_std.get("max_curve_cluster_gap_m", 350.0),
        straight_tangent_min_segments=curve_std.get("straight_tangent_min_segments", 4),
        straight_tangent_angle_tol_deg=curve_std.get("straight_tangent_angle_tol_deg", 0.02),
        radius_round_interval_m=curve_std.get("radius_round_interval_m", 25.0),
    )

    curve_items: List[DetectedCurveItem] = []
    try:
        effective_speed_kmh = (
            float(design_speed_kmh)
            if design_speed_kmh is not None and design_speed_kmh > 0
            else float(CONFIG.get("railway_standards", {}).get("default_design_speed_kmh", 160.0))
        )
        calc = AlignmentCurveCalculator()
        ctrl_pts = [(projected[0][0], projected[0][1])]
        specs = {}
        for c_idx, c in enumerate(candidates):
            ctrl_pts.append((c.easting_m, c.northing_m))
            spec_entry: dict[str, Any] = {
                "speed_kmh": effective_speed_kmh,
                "is_estimated": True,
            }
            if c.estimated_radius_m and c.estimated_radius_m > 0:
                spec_entry["radius_m"] = c.estimated_radius_m
            specs[c_idx + 1] = spec_entry
        ctrl_pts.append((projected[-1][0], projected[-1][1]))
        if len(ctrl_pts) >= 2:
            calc_res = calc.calculate_alignment(
                ctrl_pts,
                curve_specs=specs if specs else None,
                start_chainage_m=start_chainage_m,
            )
            for idx_crv, crv in enumerate(calc_res.curves, start=1):
                curve_items.append(
                    DetectedCurveItem(
                        sr_no=idx_crv,
                        delta=round(float(crv.deflection_angle_deg), 4),
                        radius=round(float(crv.radius_m), 3),
                        degree=round(float(crv.degree_of_curve), 4),
                        tptc_1=round(float(crv.chainage_ts), 3),
                        tpcc_1=round(float(crv.chainage_sc), 3),
                        tpcc_2=round(float(crv.chainage_cs), 3),
                        tptc_2=round(float(crv.chainage_st), 3),
                        transition_length_m=round(float(crv.transition_length_m), 3),
                        circular_curve_length_m=round(float(crv.circular_length_m), 3),
                        total_circular_length_m=round(float(crv.total_curve_length_m), 3),
                        tangent_length_m=round(float(crv.tangent_length_m), 3),
                        cant_ca_mm=round(float(crv.cant_actual_mm), 2),
                        speed_potential_kmph=(
                            round(float(crv.max_permissible_speed_kmh), 2)
                            if crv.max_permissible_speed_kmh is not None
                            else None
                        ),
                    )
                )
    except Exception as exc:
        logger.warning("Could not compute full alignment curve geometry: %s", exc)

    return DetectCurvesResponse(curves=curve_items)


# ------------------------------------------------------------------------------
# Endpoint: /detect (Horizontal Alignment PI & Curve Detection)
# ------------------------------------------------------------------------------
@router.post("/api/v1/alignment-studio/detect", response_model=DetectCurvesResponse, status_code=status.HTTP_200_OK)
async def detect_alignment(
    file: UploadFile = File(...),
    simplification_tolerance_m: float = Form(5.0),
    minimum_deflection_deg: float = Form(1.0),
    start_chainage_m: float = Form(0.0),
    line_index: Optional[int] = Form(None),
    design_speed_kmh: Optional[float] = Form(None),
):
    """Detect horizontal alignment PIs and curve geometry synchronously from an uploaded KML/KMZ file."""
    name = (file.filename or "").lower()
    if not name.endswith((".kml", ".kmz")):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Please upload a valid .kml or .kmz file")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File exceeds {MAX_UPLOAD_BYTES // MIB} MiB upload limit")

    try:
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            None,
            _detect,
            data,
            name.endswith(".kmz"),
            simplification_tolerance_m,
            minimum_deflection_deg,
            line_index,
            start_chainage_m,
            design_speed_kmh,
        )
        return res
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))
    except Exception as exc:
        logger.exception("Error processing alignment detection: %s", exc)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Alignment detection failed: {exc}")


# ------------------------------------------------------------------------------
# Endpoint: /topo/upload (Topographic Survey / DEM / KML Upload)
# ------------------------------------------------------------------------------
@router.post("/api/v1/alignment-studio/topo/upload", status_code=status.HTTP_200_OK)
async def upload_topo_file(
    file: UploadFile = File(...),
    project_id: Optional[str] = Form(None),
    target_epsg: Optional[int] = Form(None),
):
    """
    Upload and stage a topographic survey map or DEM raster (KML, KMZ, GeoTIFF, DEM, ZIP).
    Uploads file to cloud S3 storage, optionally ingests DEM rasters into DTM surface registry,
    and returns accessible URL.
    """
    clean_name = Path(file.filename or "topo_upload").name
    ext = Path(clean_name).suffix.lower()

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()

    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File exceeds {MAX_UPLOAD_BYTES // MIB} MiB upload limit",
        )

    import uuid
    save_id = project_id or f"proj_{uuid.uuid4().hex[:8]}"

    # Save to local staging outputs
    temp_dir = Path(__file__).resolve().parent / "outputs" / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    local_path = temp_dir / f"{uuid.uuid4().hex[:8]}_{clean_name}"
    local_path.write_bytes(data)

    # Attempt S3 upload
    s3_url = None
    try:
        from utils.s3_storage import S3StorageManager
        s3_mgr = S3StorageManager()
        bucket = os.environ.get("AWS_BUCKET_NAME") or "coredatarepo"
        s3_key = f"topo/{save_id}/{local_path.name}"
        s3_url = s3_mgr.upload_file(local_path, bucket=bucket, key=s3_key)
    except Exception as s3_err:
        logger.warning("Could not upload topo file to S3: %s", s3_err)

    public_url = s3_url or f"/outputs/temp_uploads/{local_path.name}"

    # If it is a GeoTIFF / DEM / ESRI ASCII Grid raster, ingest into DTMManager
    dtm_record = None
    if ext in (".tif", ".tiff", ".dem", ".asc"):
        try:
            from modules.dtm_manager import DTMManager
            dtm_mgr = DTMManager()
            dtm_record = dtm_mgr.upload_and_ingest(
                project_id=save_id,
                filename=clean_name,
                file_bytes=data,
                target_epsg=target_epsg,
            )
        except Exception as dtm_err:
            logger.warning("Could not ingest raster into DTMManager: %s", dtm_err)

    return {
        "status": "SUCCESS",
        "message": "Topo file uploaded successfully",
        "filename": clean_name,
        "url": public_url,
        "s3Url": public_url,
        "topoUrl": public_url,
        "topoKmlUrl": public_url,
        "projectId": save_id,
        "dtmRecord": dtm_record,
    }


# ------------------------------------------------------------------------------
# Endpoint: /calculate-geometry (Horizontal Curve & Transition Recalculation)
# ------------------------------------------------------------------------------
class CalculateGeometryRequest(BaseModel):
    """Request payload for recalculating horizontal alignment geometry."""

    control_points: List[Tuple[float, float]] = Field(min_length=2)
    curve_specs: Optional[dict[str, dict[str, Any]]] = None
    start_chainage_m: float = 0.0
    auto_clamp_to_headroom: bool = True
    validate_reverse_curve_gap: bool = True


class SolveReverseCurveRequest(BaseModel):
    """Request payload for fitting an S-curve (reverse curve) between two tangents."""

    t1_start: Tuple[float, float]
    t1_end: Tuple[float, float]
    t2_start: Tuple[float, float]
    t2_end: Tuple[float, float]
    radius1_m: Optional[float] = None
    degree1: Optional[float] = None
    use_transition1: bool = True
    transition_length1_m: Optional[float] = None
    radius2_m: Optional[float] = None
    degree2: Optional[float] = None
    use_transition2: bool = True
    transition_length2_m: Optional[float] = None
    speed_kmh: Optional[float] = None
    min_straight_m: Optional[float] = None
    start_chainage_m: float = 0.0


CalculateGeometryRequest.model_rebuild()
SolveReverseCurveRequest.model_rebuild()


@router.post("/api/v1/alignment-studio/calculate-geometry", status_code=status.HTTP_200_OK)
def calculate_geometry(request: CalculateGeometryRequest) -> dict[str, Any]:
    """Compute tangents, transition spirals (TS->SC, CS->ST), and circular arcs."""
    calc = AlignmentCurveCalculator()
    specs = {int(k): v for k, v in request.curve_specs.items()} if request.curve_specs else None
    try:
        calculated = calc.calculate_alignment(
            request.control_points,
            curve_specs=specs,
            start_chainage_m=request.start_chainage_m,
            auto_clamp_to_headroom=request.auto_clamp_to_headroom,
            validate_reverse_curve_gap=request.validate_reverse_curve_gap,
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    return _serialize_calculated_alignment(calculated, start_chainage_m=request.start_chainage_m)


@router.post("/api/v1/alignment-studio/solve-reverse-curve", status_code=status.HTTP_200_OK)
def solve_reverse_curve(request: SolveReverseCurveRequest) -> dict[str, Any]:
    """Solve an opposite-direction reverse curve pair between two tangents with >= 50m straight gap."""
    calc = AlignmentCurveCalculator()
    try:
        solved = solve_reverse_curve_between_tangents(
            calc,
            request.t1_start,
            request.t1_end,
            request.t2_start,
            request.t2_end,
            radius1_m=request.radius1_m,
            degree1=request.degree1,
            use_transition1=request.use_transition1,
            transition_length1_m=request.transition_length1_m,
            radius2_m=request.radius2_m,
            degree2=request.degree2,
            use_transition2=request.use_transition2,
            transition_length2_m=request.transition_length2_m,
            speed_kmh=request.speed_kmh,
            min_straight_m=request.min_straight_m,
            start_chainage_m=request.start_chainage_m,
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    payload = _serialize_calculated_alignment(solved["calculated"], start_chainage_m=request.start_chainage_m)
    payload["control_points"] = solved["control_points"]
    payload["pi1"] = solved["pi1"]
    payload["pi2"] = solved["pi2"]
    payload["straight_gap_m"] = solved["straight_gap_m"]
    payload["min_required_gap_m"] = solved["min_required_gap_m"]
    return payload


