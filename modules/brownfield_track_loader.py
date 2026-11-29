"""
Module: modules/brownfield_track_loader.py
Purpose: Multi-track KML validation, loading, and direction alignment for
         Brownfield railway corridors (Doubling, Tripling, Quadrupling).
Standards: RDSO GE:G-1 / IRPWM / Indian Railways SOD (BG)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from modules.read_kml import AlignmentResult, KMLReader
from utils.logger import get_logger

logger = get_logger("BrownfieldTrackLoader")


@dataclass
class LoadedBrownfieldTrack:
    """Single loaded and direction-aligned track centerline."""

    role: str
    label: str
    layer: str
    color: int
    lineweight: int
    linetype: str
    alignment: AlignmentResult
    was_flipped: bool = False


@dataclass
class BrownfieldTracksBundle:
    """Validated collection of existing and proposed tracks for a brownfield corridor."""

    scope: str
    existing_tracks: list[LoadedBrownfieldTrack] = field(default_factory=list)
    proposed_tracks: list[LoadedBrownfieldTrack] = field(default_factory=list)

    @property
    def primary_proposed(self) -> AlignmentResult:
        """Primary proposed track used as master 5 km sheet-slicing reference."""
        return self.proposed_tracks[0].alignment

    @property
    def secondary_proposed(self) -> Optional[AlignmentResult]:
        """Optional 4th line proposed track (for quadrupling)."""
        return self.proposed_tracks[1].alignment if len(self.proposed_tracks) > 1 else None


def resolve_scope_requirements(
    config: dict[str, Any],
    scope: str,
) -> tuple[int, int]:
    """Return (required_existing_kmls, required_proposed_kmls) from config."""
    scopes_cfg = config.get("brownfield", {}).get("scopes", {})
    norm = scope.strip().lower().replace("-", "_").replace(" ", "_")
    entry = scopes_cfg.get(norm) or scopes_cfg.get("doubling") or {}
    req_ex = int(entry.get("required_existing_kmls", 1))
    req_prop = int(entry.get("required_proposed_kmls", 1))
    return req_ex, req_prop


def extract_kmls_from_version_notes(notes: Optional[str]) -> tuple[list[str], list[str]]:
    """Extract optional existing/proposed KML lists from JSON stored in version.notes."""
    if not notes or not isinstance(notes, str):
        return [], []
    text = notes.strip()
    if not text.startswith("{"):
        return [], []
    try:
        data = json.loads(text)
    except Exception:
        return [], []
    if not isinstance(data, dict):
        return [], []

    existing: list[str] = []
    proposed: list[str] = []
    for key in ("existing_kml_urls", "existingKmlUrls"):
        val = data.get(key)
        if isinstance(val, list):
            existing.extend(str(x).strip() for x in val if x)
    for key in ("proposed_kml_urls", "proposedKmlUrls"):
        val = data.get(key)
        if isinstance(val, list):
            proposed.extend(str(x).strip() for x in val if x)
    track_kmls = data.get("track_kmls") or data.get("trackKmls") or []
    if isinstance(track_kmls, list):
        for item in track_kmls:
            if not isinstance(item, dict):
                continue
            url = str(item.get("kmlUrl") or item.get("kml_url") or "").strip()
            ttype = str(item.get("trackType") or item.get("track_type") or "").strip().upper()
            if not url:
                continue
            if "EX" in ttype:
                existing.append(url)
            else:
                proposed.append(url)
    return existing, proposed


def validate_brownfield_kml_counts(
    config: dict[str, Any],
    scope: str,
    existing_kmls: Sequence[Any],
    proposed_kmls: Sequence[Any],
) -> None:
    """Strictly validate that required existing and proposed KMLs are provided."""
    req_ex, req_prop = resolve_scope_requirements(config, scope)
    found_ex = len([k for k in existing_kmls if k])
    found_prop = len([k for k in proposed_kmls if k])

    missing_parts: list[str] = []
    if found_ex < req_ex:
        missing_parts.append(
            f"requires {req_ex} existing track KML(s), got {found_ex}"
        )
    if found_prop < req_prop:
        missing_parts.append(
            f"requires {req_prop} proposed track KML(s), got {found_prop}"
        )
    if missing_parts:
        raise ValueError(
            f"Brownfield '{scope}' validation failed: {'; '.join(missing_parts)}. "
            "Upload all required existing and proposed KMLs."
        )


def _is_opposite_direction(ref: AlignmentResult, candidate: AlignmentResult) -> bool:
    """Return True if candidate Start->End vector opposes ref Start->End vector."""
    ref_coords = list(ref.alignment_line.coords)
    cand_coords = list(candidate.alignment_line.coords)
    if len(ref_coords) < 2 or len(cand_coords) < 2:
        return False
    v_ref = np.array(ref_coords[-1][:2], dtype=float) - np.array(ref_coords[0][:2], dtype=float)
    v_cand = np.array(cand_coords[-1][:2], dtype=float) - np.array(cand_coords[0][:2], dtype=float)
    return float(np.dot(v_ref, v_cand)) < 0.0


def _flip_alignment_result(res: AlignmentResult) -> AlignmentResult:
    """Reverse vertex order and recompute cumulative chainages for a flipped KML."""
    from shapely.geometry import LineString

    flipped_utm = list(reversed(list(res.alignment_line.coords)))
    line = LineString(flipped_utm)
    flipped_gdf = res.gdf.iloc[::-1].copy().reset_index(drop=True)
    flipped_gdf["point_id"] = range(len(flipped_gdf))

    cum = [0.0]
    for idx in range(1, len(flipped_utm)):
        dx = flipped_utm[idx][0] - flipped_utm[idx - 1][0]
        dy = flipped_utm[idx][1] - flipped_utm[idx - 1][1]
        cum.append(cum[-1] + float(np.hypot(dx, dy)))
    flipped_gdf["chainage"] = cum

    return AlignmentResult(
        gdf=flipped_gdf,
        alignment_line=line,
        utm_info=res.utm_info,
        metadata={**res.metadata, "auto_flipped": True},
    )


def load_brownfield_tracks(
    config: dict[str, Any],
    scope: str,
    existing_kml_paths: Sequence[Path],
    proposed_kml_paths: Sequence[Path],
) -> BrownfieldTracksBundle:
    """Load, validate, and direction-align all existing and proposed KML tracks."""
    validate_brownfield_kml_counts(config, scope, existing_kml_paths, proposed_kml_paths)

    styles_cfg = config.get("brownfield", {}).get("track_styles", {})
    reader = KMLReader(config)

    # Primary proposed track is the sheet-slicing and direction reference
    primary_raw = reader.read(proposed_kml_paths[0])

    norm_scope = scope.strip().lower()
    is_doubling = norm_scope in ("doubling", "2nd_line", "second_line")

    prop_roles = ["proposed_2nd"] if is_doubling else ["proposed_3rd", "proposed_4th"]
    ex_roles = ["existing_single"] if is_doubling else ["existing_up", "existing_dn"]

    proposed_tracks: list[LoadedBrownfieldTrack] = []
    for idx, kpath in enumerate(proposed_kml_paths):
        role_key = prop_roles[idx] if idx < len(prop_roles) else f"proposed_{idx + 1}"
        style = styles_cfg.get(role_key, {})
        aln = primary_raw if idx == 0 else reader.read(kpath)
        flipped = False
        if idx > 0 and _is_opposite_direction(primary_raw, aln):
            aln = _flip_alignment_result(aln)
            flipped = True
            logger.info("Auto-flipped reversed proposed track '%s' (%s).", role_key, kpath.name)
        proposed_tracks.append(
            LoadedBrownfieldTrack(
                role=role_key,
                label=str(style.get("label", role_key.upper())),
                layer=str(style.get("layer", "ALIGNMENT")),
                color=int(style.get("color", 1 if idx == 0 else 6)),
                lineweight=int(style.get("lineweight", 35)),
                linetype=str(style.get("linetype", "Continuous")),
                alignment=aln,
                was_flipped=flipped,
            )
        )

    existing_tracks: list[LoadedBrownfieldTrack] = []
    for idx, kpath in enumerate(existing_kml_paths):
        role_key = ex_roles[idx] if idx < len(ex_roles) else f"existing_{idx + 1}"
        style = styles_cfg.get(role_key, {})
        aln = reader.read(kpath)
        flipped = False
        if _is_opposite_direction(primary_raw, aln):
            aln = _flip_alignment_result(aln)
            flipped = True
            logger.info("Auto-flipped reversed existing track '%s' (%s).", role_key, kpath.name)
        existing_tracks.append(
            LoadedBrownfieldTrack(
                role=role_key,
                label=str(style.get("label", role_key.upper())),
                layer=str(style.get("layer", "EXISTING_TRACK")),
                color=int(style.get("color", 7)),
                lineweight=int(style.get("lineweight", 30)),
                linetype=str(style.get("linetype", "Continuous")),
                alignment=aln,
                was_flipped=flipped,
            )
        )

    return BrownfieldTracksBundle(
        scope=norm_scope,
        existing_tracks=existing_tracks,
        proposed_tracks=proposed_tracks,
    )
