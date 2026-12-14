"""
Module: modules/corridor_mode_config.py
Purpose: Shared, YAML-driven configuration resolvers for all corridor modes
         (Greenfield, Brownfield Doubling, 3rd Line / Tripling, 3rd & 4th Line / Quadrupling)
         and Plan/Composite CAD rendering policies.
Standards: RDSO GE:G-1 / IRPWM / Indian Railways SOD (BG)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class PlanRenderingPolicy:
    """CAD rendering and layout guardrails loaded from ``drawing.plan_rendering``."""

    chord_deviation_tol_mm: float = 0.25
    chord_check_step_m: float = 25.0
    chainage_label_height_mm: float = 3.0
    flip_out_of_bounds_labels: bool = True
    clip_overlays_to_plan_viewport: bool = True
    overlay_sample_step_m: float = 25.0
    overlay_label_height_mm: float = 2.2
    overlay_label_offset_mm: float = 2.5
    bridge_table_max_height_ratio: float = 0.38
    bridge_table_min_row_height_mm: float = 3.0

    @classmethod
    def from_config(
        cls,
        config: Optional[dict[str, Any]],
        template: Optional[Any] = None,
    ) -> "PlanRenderingPolicy":
        """Build a ``PlanRenderingPolicy`` from YAML config plus optional DB template overrides."""
        drawing_cfg = (config or {}).get("drawing", {}) if isinstance(config, dict) else {}
        raw = dict(drawing_cfg.get("plan_rendering", {}) or {}) if isinstance(drawing_cfg, dict) else {}

        pv = getattr(template, "plan_viewport", None) or getattr(template, "planViewport", None)
        tpl_overrides = getattr(pv, "plan_rendering", None) or getattr(pv, "planRendering", None)
        if isinstance(tpl_overrides, dict):
            raw.update({k: v for k, v in tpl_overrides.items() if v is not None})

        return cls(
            chord_deviation_tol_mm=float(raw.get("chord_deviation_tol_mm", cls.chord_deviation_tol_mm)),
            chord_check_step_m=float(raw.get("chord_check_step_m", cls.chord_check_step_m)),
            chainage_label_height_mm=float(raw.get("chainage_label_height_mm", cls.chainage_label_height_mm)),
            flip_out_of_bounds_labels=bool(raw.get("flip_out_of_bounds_labels", cls.flip_out_of_bounds_labels)),
            clip_overlays_to_plan_viewport=bool(
                raw.get("clip_overlays_to_plan_viewport", cls.clip_overlays_to_plan_viewport)
            ),
            overlay_sample_step_m=float(raw.get("overlay_sample_step_m", cls.overlay_sample_step_m)),
            overlay_label_height_mm=float(raw.get("overlay_label_height_mm", cls.overlay_label_height_mm)),
            overlay_label_offset_mm=float(raw.get("overlay_label_offset_mm", cls.overlay_label_offset_mm)),
            bridge_table_max_height_ratio=float(
                raw.get("bridge_table_max_height_ratio", cls.bridge_table_max_height_ratio)
            ),
            bridge_table_min_row_height_mm=float(
                raw.get("bridge_table_min_row_height_mm", cls.bridge_table_min_row_height_mm)
            ),
        )


@dataclass(frozen=True)
class CorridorModeProfile:
    """Normalized corridor mode descriptor for Greenfield and Brownfield scopes."""

    mode: str
    is_brownfield: bool
    label: str
    required_existing_kmls: int
    required_proposed_kmls: int
    default_track_spacing_m: float
    rendering_policy: PlanRenderingPolicy


_SCOPE_ALIASES: dict[str, str] = {
    "greenfield": "greenfield",
    "doubling": "doubling",
    "2nd_line": "doubling",
    "tripling": "tripling",
    "3rd_line": "third_line",
    "third_line": "third_line",
    "quadrupling": "quadrupling",
    "3rd_4th_line": "quadrupling",
    "3rd_and_4th_line": "quadrupling",
    "4th_line": "fourth_line",
    "fourth_line": "fourth_line",
}


def resolve_corridor_mode(
    config: dict[str, Any],
    line_type: Optional[str] = None,
    scope: Optional[str] = None,
) -> CorridorModeProfile:
    """Resolve a unified ``CorridorModeProfile`` for Greenfield, Doubling, 3rd Line, or 3rd & 4th Line."""
    policy = PlanRenderingPolicy.from_config(config)
    lt_norm = str(line_type or "").strip().upper()
    raw_scope = str(scope or "").strip().lower()

    if lt_norm not in ("BROWNFIELD", "GAUGE_CONVERSION") and raw_scope in ("", "greenfield"):
        return CorridorModeProfile(
            mode="greenfield",
            is_brownfield=False,
            label="Greenfield New Line",
            required_existing_kmls=0,
            required_proposed_kmls=1,
            default_track_spacing_m=0.0,
            rendering_policy=policy,
        )

    norm_scope = _SCOPE_ALIASES.get(raw_scope, "doubling")
    if norm_scope == "greenfield":
        norm_scope = "doubling"

    scopes_cfg = (config or {}).get("brownfield", {}).get("scopes", {})
    scope_cfg = scopes_cfg.get(norm_scope, {}) if isinstance(scopes_cfg, dict) else {}
    return CorridorModeProfile(
        mode=norm_scope,
        is_brownfield=True,
        label=str(scope_cfg.get("label", norm_scope)),
        required_existing_kmls=int(scope_cfg.get("required_existing_kmls", 1)),
        required_proposed_kmls=int(scope_cfg.get("required_proposed_kmls", 1)),
        default_track_spacing_m=float(scope_cfg.get("default_track_spacing_m", 5.30)),
        rendering_policy=policy,
    )
