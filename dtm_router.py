"""
Module: alignment/dtm_router.py
Purpose: FastAPI APIRouter for fast DEM surface elevation querying
         against PostgreSQL/PostGIS (dtm_records + dtm_rasters).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

try:
    from alignment.alignment_models import DTMQueryRequest
    from alignment.modules.dtm_manager import DTMManager
    from alignment.utils.logger import get_logger
except ImportError:
    from alignment_models import DTMQueryRequest
    from modules.dtm_manager import DTMManager
    from utils.logger import get_logger

logger = get_logger("DTMRouter")

router = APIRouter(prefix="/api/v1/alignment-studio/dtm", tags=["DTM Surface Query"])

_dtm_manager: DTMManager | None = None


def get_dtm_manager() -> DTMManager:
    """Lazy-initialize shared DTMManager instance."""
    global _dtm_manager
    if _dtm_manager is None:
        _dtm_manager = DTMManager()
    return _dtm_manager


@router.get("/list", status_code=status.HTTP_200_OK)
def list_dtm_datasets() -> list[dict[str, Any]]:
    """List all available ingested DTM surface datasets."""
    try:
        return get_dtm_manager().list_all_dtm_records()
    except Exception as exc:
        logger.exception("Failed to list DTM records: %s", exc)
        return []


@router.post("/upload", status_code=status.HTTP_200_OK)
async def upload_dtm_file(
    file: UploadFile = File(...),
    project_id: Optional[str] = Form(None),
    target_epsg: Optional[int] = Form(None),
) -> dict[str, Any]:
    """Direct upload and ingestion of a DEM / GeoTIFF surface raster into DTM registry."""
    clean_name = Path(file.filename or "dem_upload.tif").name
    data = await file.read()
    await file.close()

    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty")

    import uuid
    proj_id = project_id or f"proj_{uuid.uuid4().hex[:8]}"

    try:
        record = get_dtm_manager().upload_and_ingest(
            project_id=proj_id,
            filename=clean_name,
            file_bytes=data,
            target_epsg=target_epsg,
        )
        return {
            "status": "SUCCESS",
            "message": "DEM raster ingested successfully",
            "project_id": proj_id,
            "record": record,
        }
    except Exception as exc:
        logger.exception("Failed to ingest DEM raster: %s", exc)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"DEM ingestion failed: {exc}") from exc


@router.post("/query", status_code=status.HTTP_200_OK)
def query_dtm_surface(request: DTMQueryRequest) -> dict[str, Any]:
    """Query sub-pixel bilinear EGL surface elevations from PostgreSQL dtm_rasters."""
    try:
        raw_stations = [s.model_dump() for s in request.stations] if request.stations else None
        return get_dtm_manager().sample_surface_query(
            project_id=request.project_id,
            stations=raw_stations,
            coordinates=request.coordinates,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:
        logger.exception("DTM surface query failed for '%s': %s", request.project_id, exc)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"DTM query failed: {exc}") from exc
