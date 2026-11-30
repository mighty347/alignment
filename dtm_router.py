"""
Module: alignment/dtm_router.py
Purpose: FastAPI APIRouter for fast DEM surface elevation querying
         against PostgreSQL/PostGIS (dtm_records + dtm_rasters).
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status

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
