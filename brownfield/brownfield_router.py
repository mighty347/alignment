"""
Module: brownfield/brownfield_router.py
Purpose: FastAPI APIRouter for DB-driven Brownfield Composite Plan & L-Section
         generation (Doubling / 2nd Line, Tripling / 3rd Line, Quadrupling / 3rd & 4th Line).

Endpoints:
    GET  /api/v1/brownfield/composite/preview/{version_id}
    POST /api/v1/brownfield/composite/preview-dxf
    POST /api/v1/brownfield/composite/generate
    GET  /api/v1/brownfield/composite/jobs/{job_id}
    GET  /api/v1/brownfield/composite/jobs/{job_id}/stream

Standards: RDSO GE:G-1 / IRPWM / Indian Railways SOD (BG)
"""
from __future__ import annotations

import asyncio
import copy
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional

import yaml
from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse

from .brownfield_models import (
    BrownfieldCompositeGenerateRequest,
    BrownfieldGenerateAcceptedResponse,
    BrownfieldJobStatusResponse,
    BrownfieldPreviewResponse,
    BrownfieldScope,
    BrownfieldSheetItem,
    JobStatus,
)
from .job_manager import brownfield_job_manager
from greenfield.greenfield_router import (
    _collect_sheet_records,
    _composite_preview_response,
    _format_local_url,
    _stage_bundle_dataframes,
)
from modules.brownfield_track_loader import (
    BrownfieldTracksBundle,
    extract_kmls_from_version_notes,
    load_brownfield_tracks,
    resolve_scope_requirements,
    validate_brownfield_kml_counts,
)
from modules.composite_drawer import CompositeDrawer, CompositeDrawerError
from modules.greenfield_db_repository import (
    GreenfieldDBBundle,
    GreenfieldDBError,
    GreenfieldDBRepository,
    VersionNotFoundError,
    _validate_uuid,
)
from utils.logger import get_logger
from utils.s3_storage import S3StorageManager

logger = get_logger("BrownfieldRouter")

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "config_brownfield.yaml"
OUTPUTS_DIR = BASE_DIR / "outputs"
TEMP_UPLOADS_DIR = OUTPUTS_DIR / "temp_uploads"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

with CONFIG_PATH.open("r", encoding="utf-8") as _cfg_fh:
    BASE_CONFIG: dict[str, Any] = yaml.safe_load(_cfg_fh)

router = APIRouter(
    prefix="/api/v1/brownfield/composite",
    tags=["Brownfield Composite Plan & Profile (Doubling / Tripling / Quadrupling)"],
)
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _create_repository(cfg: dict[str, Any]) -> GreenfieldDBRepository:
    return GreenfieldDBRepository(cfg)


def _create_storage_manager(cfg: dict[str, Any]) -> S3StorageManager:
    s3_cfg = cfg.get("s3", {})
    return S3StorageManager(
        region_name=s3_cfg.get("region_name"),
        download_timeout_s=int(s3_cfg.get("download_timeout_s", 300)),
    )


def _create_composite_drawer(cfg: dict[str, Any], template: Optional[Any] = None) -> CompositeDrawer:
    return CompositeDrawer(cfg, template=template)


def _append_classified_kml(
    existing: list[str],
    proposed: list[str],
    track_type: str,
    kml_url: str,
) -> None:
    """Append a non-empty KML URL to existing or proposed list without duplicates."""
    url = kml_url.strip()
    if not url:
        return
    if "EX" in track_type.strip().upper():
        if url not in existing:
            existing.append(url)
    else:
        if url not in proposed:
            proposed.append(url)


def _collect_bundle_track_kmls(bundle: GreenfieldDBBundle) -> tuple[list[str], list[str]]:
    """Extract ordered existing and proposed KML URLs from DB version metadata."""
    existing: list[str] = []
    proposed: list[str] = []

    for tk in bundle.version_meta.track_kmls:
        if not isinstance(tk, dict):
            continue
        url = str(tk.get("kmlUrl") or tk.get("kml_url") or "")
        ttype = str(tk.get("trackType") or tk.get("track_type") or "")
        _append_classified_kml(existing, proposed, ttype, url)

    notes_ex, notes_prop = extract_kmls_from_version_notes(bundle.version_meta.notes)
    for url in notes_ex:
        if url not in existing:
            existing.append(url)
    for url in notes_prop:
        if url not in proposed:
            proposed.append(url)

    if not proposed and bundle.version_meta.alignment_kml_url:
        proposed.append(bundle.version_meta.alignment_kml_url.strip())

    return existing, proposed


def _merge_track_kmls(
    _payload: BrownfieldCompositeGenerateRequest,
    bundle: GreenfieldDBBundle,
) -> tuple[list[str], list[str]]:
    """Collect ordered existing and proposed KML URLs from DB metadata."""
    return _collect_bundle_track_kmls(bundle)


def _resolve_scope(
    payload_scope: Optional[BrownfieldScope],
    template: Optional[Any],
) -> BrownfieldScope:
    if payload_scope is not None:
        return payload_scope
    tpl_corridor = getattr(template, "corridor_type", None) or getattr(template, "corridorType", None)
    if tpl_corridor and str(tpl_corridor).lower() != "greenfield":
        return BrownfieldScope.normalize(str(tpl_corridor))
    return BrownfieldScope.DOUBLING


def _default_brownfield_bands(cfg: dict[str, Any], scope: BrownfieldScope) -> list[dict[str, Any]]:
    bf_cfg = cfg.get("brownfield", {})
    if scope in (BrownfieldScope.QUADRUPLING, BrownfieldScope.FOURTH_LINE):
        return list(bf_cfg.get("default_bands_quadrupling", []))
    return list(bf_cfg.get("default_bands_doubling", []))


def _build_brownfield_session_config(
    base_cfg: dict[str, Any],
    bundle: GreenfieldDBBundle,
    payload: BrownfieldCompositeGenerateRequest,
    scope: BrownfieldScope,
    session_dir: Path,
    staged_paths: dict[str, Optional[str]],
    primary_kml_path: Path,
    topo_path: Optional[Path],
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    drawing_cfg = cfg.setdefault("drawing", {})
    align_cfg = cfg.setdefault("alignment", {})
    rail_cfg = cfg.setdefault("railway", {})
    paths_cfg = cfg.setdefault("paths", {})
    project_cfg = cfg.setdefault("project", {})
    pm = bundle.project_meta

    start_ch = payload.start_chainage_m if payload.start_chainage_m is not None else pm.start_chainage_m
    end_ch = payload.end_chainage_m if payload.end_chainage_m is not None else (
        pm.end_chainage_m if pm.end_chainage_m > start_ch else None
    )

    paths_cfg["kml_path"] = str(primary_kml_path.resolve())
    paths_cfg["topomap_kml_path"] = str(topo_path.resolve()) if topo_path else str(primary_kml_path.resolve())
    paths_cfg["outputs_dir"] = str(session_dir.resolve())
    paths_cfg["composite_outputs_dir"] = str((session_dir / "composite").resolve())
    paths_cfg["alignment_plan_outputs_dir"] = str((session_dir / "alignment_plan").resolve())
    paths_cfg["lsection_excel_path"] = staged_paths["lsection_excel_path"]
    paths_cfg["curve_excel_path"] = staged_paths["curve_excel_path"]
    paths_cfg["gradient_excel_path"] = staged_paths["gradient_excel_path"]
    paths_cfg["existing_gradient_excel_path"] = staged_paths.get("existing_gradient_excel_path")
    paths_cfg["station_excel_path"] = staged_paths["station_excel_path"]
    paths_cfg["bridge_list_path"] = staged_paths["bridge_excel_path"]
    paths_cfg["row_excel_path"] = staged_paths.get("row_excel_path")

    if staged_paths.get("row_excel_path"):
        bound_cfg = cfg.setdefault("railway_boundary", {})
        bound_cfg["enabled"] = True
        bound_cfg["use_row_excel"] = True
        bound_cfg["use_kml_boundary"] = False

    rail_cfg["gauge"] = pm.gauge or str(rail_cfg.get("gauge", "BG"))
    rail_cfg["track_type"] = scope.value

    interval_m = float(payload.chainage_interval_m or align_cfg.get("chainage_interval", 25.0))
    align_cfg["start_chainage"] = float(start_ch)
    align_cfg["chainage_interval"] = interval_m
    cfg.setdefault("chainage", {})["interval_m"] = interval_m
    if end_ch is not None:
        align_cfg["end_chainage"] = float(end_ch)
        cfg.setdefault("horizontal", {})["end_chainage_m"] = float(end_ch)
        drawing_cfg["end_chainage_m"] = float(end_ch)

    drawing_cfg["generate_complete_profile"] = payload.generate_complete_profile
    drawing_cfg["generate_sheet_drawings"] = payload.generate_sheet_drawings
    drawing_cfg["export_pdf"] = payload.export_pdf
    drawing_cfg.update(payload.model_dump(include={"curve_style", "gradient_style"}, exclude_none=True))
    cfg["gradient_band_segments"] = bundle.gradients_df.to_dict("records")
    cfg["curve_band_segments"] = bundle.curves_df.to_dict("records")

    project_cfg["name"] = pm.project_name
    project_cfg["mode"] = "brownfield"
    project_cfg["brownfield_scope"] = scope.value
    project_cfg["railway_zone"] = pm.railway_zone or "Indian Railways"
    project_cfg["zone"] = pm.railway_zone or "Indian Railways"
    project_cfg["division"] = pm.division or "Engineering Division"
    project_cfg["project_id"] = pm.project_id

    active_bands = (
        payload.custom_bands
        if payload.custom_bands
        else (bundle.version_meta.band_headers or _default_brownfield_bands(cfg, scope))
    )
    if active_bands:
        cfg["custom_bands"] = active_bands
        cfg["custom_bands_explicit"] = bool(payload.custom_bands)

    return cfg


def _fetch_template(repo: GreenfieldDBRepository, template_id: Optional[str]) -> Optional[Any]:
    from template_models import LSectionSheetTemplate

    try:
        with repo._get_connection() as conn:
            with conn.cursor() as cur:
                if template_id:
                    cur.execute(
                        """
                        SELECT id, name, corridor_type, paper, sheet_width_mm, sheet_height_mm,
                               sidebar_width_mm, plan_viewport, profile_viewport, data_bands, sidebar, is_public, is_default
                        FROM public.lsection_sheet_templates
                        WHERE id = %s
                        LIMIT 1;
                        """,
                        (template_id,),
                    )
                else:
                    cur.execute(
                        """
                        SELECT id, name, corridor_type, paper, sheet_width_mm, sheet_height_mm,
                               sidebar_width_mm, plan_viewport, profile_viewport, data_bands, sidebar, is_public, is_default
                        FROM public.lsection_sheet_templates
                        WHERE LOWER(corridor_type) IN ('doubling', 'quadrupling', 'tripling', 'brownfield')
                           OR is_default = TRUE
                        ORDER BY (LOWER(corridor_type) != 'greenfield') DESC, is_default DESC, updated_at DESC
                        LIMIT 1;
                        """
                    )
                row = cur.fetchone()
                if not row:
                    return None
                return LSectionSheetTemplate.model_validate({
                    "id": row[0],
                    "name": row[1],
                    "corridorType": row[2],
                    "paper": row[3],
                    "sheetWidthMm": row[4],
                    "sheetHeightMm": row[5],
                    "sidebarWidthMm": row[6],
                    "planViewport": row[7],
                    "profileViewport": row[8],
                    "dataBands": row[9],
                    "sidebar": row[10],
                    "isPublic": bool(row[11]),
                    "isDefault": bool(row[12]),
                }, context={"fit_bands_on_render": True})
    except Exception as exc:
        if template_id:
            raise ValueError(f"Could not load saved sheet template {template_id}: {exc}") from exc
        logger.warning("Failed to fetch brownfield template '%s': %s", template_id, exc)
        return None


def _resolve_brownfield_template(
    repo: GreenfieldDBRepository, payload: BrownfieldCompositeGenerateRequest,
) -> Optional[Any]:
    active_template = payload.template
    if isinstance(active_template, dict) and active_template:
        from template_models import LSectionSheetTemplate

        return LSectionSheetTemplate.model_validate(
            active_template, context={"fit_bands_on_render": True},
        )
    template = active_template or _fetch_template(repo, payload.template_id)
    if payload.template_id and template is None:
        raise ValueError(f"Saved sheet template {payload.template_id} was not found.")
    return template


def _stage_brownfield_drawing(
    payload: BrownfieldCompositeGenerateRequest,
    bundle: GreenfieldDBBundle,
    scope: BrownfieldScope,
    storage_mgr: S3StorageManager,
    existing_urls: list[str],
    proposed_urls: list[str],
    temp_dir: Path,
    session_dir: Path,
) -> tuple[dict[str, Any], BrownfieldTracksBundle]:
    existing_paths: list[Path] = []
    for idx, url in enumerate(existing_urls, start=1):
        suffix = Path(url.split("?")[0]).suffix or ".kml"
        existing_paths.append(storage_mgr.download_file(url, temp_dir / f"existing_{idx}{suffix}"))

    proposed_paths: list[Path] = []
    for idx, url in enumerate(proposed_urls, start=1):
        suffix = Path(url.split("?")[0]).suffix or ".kml"
        proposed_paths.append(storage_mgr.download_file(url, temp_dir / f"proposed_{idx}{suffix}"))

    topo_local: Optional[Path] = None
    if bundle.version_meta.topo_kml_url:
        url = bundle.version_meta.topo_kml_url
        suffix = Path(url.split("?")[0]).suffix or ".kml"
        topo_local = storage_mgr.download_file(url, temp_dir / f"topomap{suffix}")

    tracks = load_brownfield_tracks(
        config=BASE_CONFIG,
        scope=scope.value,
        existing_kml_paths=existing_paths,
        proposed_kml_paths=proposed_paths,
    )
    default_speed = float(BASE_CONFIG.get("railway", {}).get("design_speed", 130.0))
    staged_paths = _stage_bundle_dataframes(bundle, temp_dir / "staged", default_speed)
    session_cfg = _build_brownfield_session_config(
        base_cfg=BASE_CONFIG,
        bundle=bundle,
        payload=payload,
        scope=scope,
        session_dir=session_dir,
        staged_paths=staged_paths,
        primary_kml_path=proposed_paths[0],
        topo_path=topo_local,
    )
    return session_cfg, tracks


def _execute_brownfield_composite_job(
    payload: BrownfieldCompositeGenerateRequest,
    job_id: str,
    request: Optional[Request],
) -> list[BrownfieldSheetItem]:
    """Execute DB-driven Brownfield Composite Plan & L-Section generation."""
    repo = _create_repository(BASE_CONFIG)
    storage_mgr = _create_storage_manager(BASE_CONFIG)
    temp_dir = TEMP_UPLOADS_DIR / job_id
    session_dir = OUTPUTS_DIR / f"session_{job_id}"
    cleanup_session_dir = False

    try:
        temp_dir.mkdir(parents=True, exist_ok=True)
        session_dir.mkdir(parents=True, exist_ok=True)

        brownfield_job_manager.emit_event(job_id, "status", {"status": "processing", "progress_percent": 10})
        bundle = repo.load_version_bundle(payload.version_id)

        active_template = _resolve_brownfield_template(repo, payload)
        scope = _resolve_scope(None, active_template)
        existing_urls, proposed_urls = _merge_track_kmls(payload, bundle)
        validate_brownfield_kml_counts(BASE_CONFIG, scope.value, existing_urls, proposed_urls)

        brownfield_job_manager.emit_event(job_id, "status", {"progress_percent": 25})
        session_cfg, tracks_bundle = _stage_brownfield_drawing(
            payload, bundle, scope, storage_mgr, existing_urls, proposed_urls, temp_dir, session_dir,
        )

        brownfield_job_manager.emit_event(job_id, "status", {"progress_percent": 55})
        drawer = _create_composite_drawer(session_cfg, template=active_template)
        output_prefix = payload.output_prefix or f"brownfield_{scope.value}_{payload.version_id[:8]}"
        res_dict = drawer.generate_from_inputs(output_prefix=output_prefix, brownfield_tracks=tracks_bundle)
        comp_res = res_dict.get("composite_result")
        if comp_res is None:
            raise RuntimeError("CompositeDrawer did not produce a composite_result.")

        brownfield_job_manager.emit_event(job_id, "status", {"progress_percent": 80})
        s3_cfg = BASE_CONFIG.get("s3", {})
        s3_bucket = payload.s3_output_bucket or (
            s3_cfg.get("default_bucket") if s3_cfg.get("upload_outputs_to_s3") else None
        )
        s3_prefix = payload.s3_output_prefix or f"brownfield/{scope.value}/{bundle.project_meta.project_id}/{payload.version_id}/{job_id}"

        db_records, raw_sheet_items, version_dxf_url = _collect_sheet_records(
            comp_res=comp_res,
            bundle=bundle,
            cfg=session_cfg,
            storage_mgr=storage_mgr,
            s3_bucket=s3_bucket,
            s3_prefix=s3_prefix,
            request=request,
            job_id=job_id,
        )
        cleanup_session_dir = bool(s3_bucket)

        saved_sheet_ids = repo.save_generated_sheets(
            version_id=payload.version_id,
            sheets=db_records,
            master_dxf_url=version_dxf_url,
            updated_by=payload.user_id,
        )
        sheet_items: list[BrownfieldSheetItem] = []
        for idx, item in enumerate(raw_sheet_items):
            sid = saved_sheet_ids[idx] if idx < len(saved_sheet_ids) else None
            sheet_items.append(
                BrownfieldSheetItem(
                    sheet_id=sid,
                    sheet_number=item.sheet_number,
                    title=item.title,
                    start_chainage_m=item.start_chainage_m,
                    end_chainage_m=item.end_chainage_m,
                    datum_rl_m=item.datum_rl_m,
                    dxf_url=item.dxf_url,
                    pdf_url=item.pdf_url,
                )
            )

        return sheet_items
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        if cleanup_session_dir and session_dir.exists():
            shutil.rmtree(session_dir, ignore_errors=True)


def _render_brownfield_dxf_preview(
    payload: BrownfieldCompositeGenerateRequest,
    bundle: Optional[GreenfieldDBBundle] = None,
) -> dict[str, Any]:
    try:
        repo = _create_repository(BASE_CONFIG)
        bundle = bundle if bundle is not None else repo.load_version_bundle(payload.version_id)
        template = _resolve_brownfield_template(repo, payload)
        existing_urls, proposed_urls = _collect_bundle_track_kmls(bundle)
        scope = _resolve_scope(None, template)
        if scope == BrownfieldScope.DOUBLING:
            if len(proposed_urls) >= 2:
                scope = BrownfieldScope.QUADRUPLING
            elif len(existing_urls) >= 2:
                scope = BrownfieldScope.TRIPLING
        validate_brownfield_kml_counts(BASE_CONFIG, scope.value, existing_urls, proposed_urls)
        storage = _create_storage_manager(BASE_CONFIG)

        with TemporaryDirectory(prefix="brownfield-dxf-preview-") as preview_folder:
            preview_dir = Path(preview_folder)
            session_cfg, tracks = _stage_brownfield_drawing(
                payload, bundle, scope, storage, existing_urls, proposed_urls,
                preview_dir / "inputs", preview_dir / "drawing",
            )
            session_cfg["drawing"].update(
                generate_complete_profile=False,
                generate_sheet_drawings=True,
                export_pdf=False,
                preview_skip_sidebar=payload.preview_sheet_index is None,
                preview_first_sheet=payload.preview_sheet_index is None,
                preview_sheet_index=payload.preview_sheet_index,
            )
            drawer = _create_composite_drawer(session_cfg, template=template)
            result = drawer.generate_from_inputs(output_prefix="preview", brownfield_tracks=tracks)
            composite = result.get("composite_result")
            if composite is None:
                raise RuntimeError("CompositeDrawer did not produce a preview sheet.")
            return _composite_preview_response(
                payload, composite, Path(composite.dxf_path).read_text(encoding="utf-8", errors="replace"),
            )
    except VersionNotFoundError as err:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(err)) from err
    except GreenfieldDBError as err:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(err)) from err
    except (ValueError, CompositeDrawerError) as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    except Exception as err:
        logger.exception("Brownfield DXF preview failed for version %s", payload.version_id)
        raise HTTPException(status_code=500, detail="Brownfield DXF preview generation failed.") from err


@router.post("/preview-dxf")
async def preview_brownfield_composite_dxf(payload: BrownfieldCompositeGenerateRequest) -> dict[str, Any]:
    """Render one Brownfield DXF sheet from the saved corridor version."""
    try:
        payload.version_id = _validate_uuid(payload.version_id, "version_id")
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err

    return await asyncio.to_thread(_render_brownfield_dxf_preview, payload)


@router.get("/preview/{version_id}", response_model=BrownfieldPreviewResponse)
async def preview_brownfield_composite(
    version_id: str,
    brownfield_scope: Optional[BrownfieldScope] = Query(None),
) -> BrownfieldPreviewResponse:
    """Pre-flight validation checking DB corridor data and required KML counts."""
    try:
        clean_id = _validate_uuid(version_id, "version_id")
        repo = _create_repository(BASE_CONFIG)
        bundle = await asyncio.to_thread(repo.load_version_bundle, clean_id)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err
    except VersionNotFoundError as err:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(err)) from err
    except GreenfieldDBError as err:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(err)) from err

    scope = brownfield_scope or BrownfieldScope.DOUBLING
    req_ex, req_prop = resolve_scope_requirements(BASE_CONFIG, scope.value)
    found_ex_urls, found_prop_urls = _collect_bundle_track_kmls(bundle)
    found_ex = len(found_ex_urls)
    found_prop = len(found_prop_urls)

    warnings = list(bundle.warnings)
    ready = True
    try:
        validate_brownfield_kml_counts(BASE_CONFIG, scope.value, found_ex_urls, found_prop_urls)
    except ValueError as kml_err:
        ready = False
        warnings.append(str(kml_err))

    return BrownfieldPreviewResponse(
        version_id=clean_id,
        brownfield_scope=scope.value,
        ready_to_generate=ready,
        required_existing_kmls=req_ex,
        required_proposed_kmls=req_prop,
        found_existing_kmls=found_ex,
        found_proposed_kmls=found_prop,
        verification_status=bundle.verification_status,
        warnings=warnings,
    )


async def _run_brownfield_background_job(
    job_id: str,
    payload: BrownfieldCompositeGenerateRequest,
    request: Request,
) -> None:
    async with brownfield_job_manager.semaphore:
        try:
            sheets = await asyncio.to_thread(_execute_brownfield_composite_job, payload, job_id, request)
            for s in sheets:
                brownfield_job_manager.add_sheet(job_id, s)
            brownfield_job_manager.emit_event(
                job_id,
                "completed",
                {"status": "completed", "progress_percent": 100, "sheet_count": len(sheets)},
            )
        except Exception as err:
            logger.exception("Brownfield job %s failed: %s", job_id, err)
            brownfield_job_manager.emit_event(
                job_id,
                "failed",
                {"status": "failed", "error": str(err)},
            )


@router.post(
    "/generate",
    response_model=BrownfieldGenerateAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def generate_brownfield_composite(
    payload: BrownfieldCompositeGenerateRequest,
    request: Request,
) -> BrownfieldGenerateAcceptedResponse:
    """Queue asynchronous Brownfield Composite Plan & L-Section DXF generation."""
    try:
        clean_id = _validate_uuid(payload.version_id, "version_id")
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err

    payload.version_id = clean_id
    scope = BrownfieldScope.DOUBLING
    job = brownfield_job_manager.create_job(clean_id, brownfield_scope=scope.value)
    task = asyncio.create_task(_run_brownfield_background_job(job.job_id, payload, request))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)

    return BrownfieldGenerateAcceptedResponse(
        job_id=job.job_id,
        version_id=clean_id,
        brownfield_scope=scope.value,
        status=job.status.value,
        status_url=_format_local_url(f"api/v1/brownfield/composite/jobs/{job.job_id}", request=request),
        stream_url=_format_local_url(f"api/v1/brownfield/composite/jobs/{job.job_id}/stream", request=request),
    )


@router.get("/jobs/{job_id}", response_model=BrownfieldJobStatusResponse)
async def get_brownfield_job_status(job_id: str) -> BrownfieldJobStatusResponse:
    job = brownfield_job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.")
    return BrownfieldJobStatusResponse(
        job_id=job.job_id,
        version_id=job.version_id,
        brownfield_scope=job.brownfield_scope,
        status=job.status.value,
        progress_percent=job.progress_percent,
        verification_status=job.verification_status,
        warnings=job.warnings,
        sheets=job.sheets,
        error=job.error,
    )


@router.get("/jobs/{job_id}/stream")
async def stream_brownfield_job(job_id: str) -> StreamingResponse:
    job = brownfield_job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.")

    async def event_generator():
        queue = brownfield_job_manager.subscribe(job_id)
        try:
            yield f"data: {json.dumps({'event': 'status', 'job_id': job_id, 'status': job.status.value, 'progress_percent': job.progress_percent})}\n\n"
            while job.status in (JobStatus.QUEUED, JobStatus.PROCESSING):
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                    if ev.get("event") in ("completed", "failed"):
                        break
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            brownfield_job_manager.unsubscribe(job_id, queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
