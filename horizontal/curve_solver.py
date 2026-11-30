"""
Module: future_alignment_studio/horizontal/curve_solver.py
Purpose: Pure Railway Horizontal Curve Geometric Engine.

Strictly RDSO / IRPWM Compliant:
- User inputs Degree of Curve (D) OR Radius (R).
- Automatic Cant, Cant Deficiency, and Transition Spiral Length (Lt).
- Curve Shift (S), Tangent Length (T), and Critical Tangent Stations (TS, SC, CS, ST).
- RDSO Cubic Parabola transition geometry: y = x^3 / (6 * R * Lt).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
import math
from pathlib import Path
from typing import Any, List, Mapping, Optional, Tuple

import yaml

try:
    from alignment.utils.logger import get_logger
except ImportError:
    try:
        from utils.logger import get_logger
    except ImportError:
        from future_alignment_studio.utils.logger import get_logger

logger = get_logger("CurveSolver")
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config/alignment_config.yaml"


class CurveDirection(str, Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    STRAIGHT = "STRAIGHT"


@dataclass
class RDSOHorizontalCurve:
    """Holds complete geometric solution for a railway horizontal curve."""
    curve_id: str
    direction: CurveDirection
    radius_m: float
    degree_of_curve: float
    deflection_angle_deg: float      # Total turn angle Δ
    cant_actual_mm: float            # Ca
    cant_deficiency_mm: float        # Cd
    transition_length_m: float       # Lt
    shift_m: float                   # S = Lt^2 / (24*R)
    tangent_length_m: float         # T = (R+S)*tan(Δ/2) + Lt/2
    circular_length_m: float        # Lc
    total_curve_length_m: float     # 2*Lt + Lc
    chainage_pi: float              # Chainage at Point of Intersection
    chainage_ts: float              # Tangent to Spiral (Start of Transition 1)
    chainage_sc: float              # Spiral to Curve (Start of Circular Arc)
    chainage_cs: float              # Curve to Spiral (End of Circular Arc)
    chainage_st: float              # Spiral to Tangent (End of Transition 2)
    spiral_angle_deg: float         # θs = Lt / (2*R) in degrees
    apex_distance_m: float          # Distance from PI to curve apex
    max_permissible_speed_kmh: Optional[float] = None  # Vmax = 0.27 * sqrt(R * (Ca + Cd)) per IR Sheet
    cant_excess_mm: Optional[float] = None             # Ce for goods trains (65 km/h) per IR Sheet
    warnings: List[str] = field(default_factory=list)


@lru_cache(maxsize=4)
def _read_solver_yaml(config_path: Path, mtime_ns: int) -> dict[str, Any]:
    """Read solver sections from YAML; keyed by mtime so edits reload automatically."""
    del mtime_ns
    with config_path.open(encoding="utf-8") as handle:
        return dict(yaml.safe_load(handle) or {})


class HorizontalCurveSolver:
    """
    Solves railway horizontal curves given user-specified Radius or Degree.
    """

    def __init__(
        self,
        dynamic_gauge_mm: Optional[float] = None,
        default_speed_kmh: Optional[float] = None,
        max_cant_mm: Optional[float] = None,
        max_cant_deficiency_mm: Optional[float] = None,
        min_transition_deflection_deg: Optional[float] = None,
        max_transition_spiral_ratio: Optional[float] = None,
        max_cant_excess_mm: Optional[float] = None,
        config: Optional[Mapping[str, Any]] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        raw_cfg: dict[str, Any] = {}
        resolved = (config_path or _DEFAULT_CONFIG_PATH).resolve()
        if resolved.exists():
            raw_cfg = _read_solver_yaml(resolved, resolved.stat().st_mtime_ns)

        railway_std: dict[str, Any] = dict(raw_cfg.get("railway_standards", {}))
        curve_std: dict[str, Any] = dict(raw_cfg.get("curve_standards", {}))
        tp_std: dict[str, Any] = dict(raw_cfg.get("tangent_point_standards", {}))
        if config is not None:
            if isinstance(config.get("railway_standards"), Mapping):
                railway_std.update(config["railway_standards"])
            if isinstance(config.get("curve_standards"), Mapping):
                curve_std.update(config["curve_standards"])
            if isinstance(config.get("tangent_point_standards"), Mapping):
                tp_std.update(config["tangent_point_standards"])

        self.dynamic_gauge_mm = float(
            railway_std["dynamic_gauge_mm"] if dynamic_gauge_mm is None else dynamic_gauge_mm
        )
        self.default_speed_kmh = float(
            railway_std["default_design_speed_kmh"] if default_speed_kmh is None else default_speed_kmh
        )
        self.max_cant_mm = float(curve_std["max_cant_actual_mm"] if max_cant_mm is None else max_cant_mm)
        self.max_cant_deficiency_mm = float(
            curve_std["max_cant_deficiency_mm"] if max_cant_deficiency_mm is None else max_cant_deficiency_mm
        )
        self.max_cant_excess_mm = float(
            curve_std["max_cant_excess_mm"] if max_cant_excess_mm is None else max_cant_excess_mm
        )
        self.min_transition_deflection_deg = float(
            curve_std["min_transition_deflection_deg"]
            if min_transition_deflection_deg is None
            else min_transition_deflection_deg
        )
        self.max_transition_spiral_ratio = float(
            curve_std["max_transition_spiral_ratio"]
            if max_transition_spiral_ratio is None
            else max_transition_spiral_ratio
        )

        self.cant_formula_divisor = float(curve_std["cant_formula_divisor"])
        self.cant_round_step_mm = float(curve_std["cant_round_step_mm"])
        self.high_speed_threshold_kmh = float(curve_std["high_speed_threshold_kmh"])
        self.cant_rate_coeff_high_speed = float(curve_std["cant_rate_coeff_high_speed"])
        self.cant_rate_coeff_normal_speed = float(curve_std["cant_rate_coeff_normal_speed"])
        self.cant_gradient_transition_factor = float(curve_std["cant_gradient_transition_factor"])
        self.min_transition_length_m = float(curve_std["min_transition_length_m"])
        self.transition_round_step_m = float(curve_std["transition_round_step_m"])
        self.min_bounded_transition_length_m = float(curve_std["min_bounded_transition_length_m"])
        self.vmax_speed_coeff = float(curve_std["vmax_speed_coeff"])
        self.goods_train_speed_kmh = float(curve_std["goods_train_speed_kmh"])
        self.chainage_precision = int(tp_std["chainage_precision"])

    def radius_to_degree(self, radius_m: float) -> float:
        """RDSO standard: D = G / R."""
        if not math.isfinite(radius_m) or radius_m <= 0.0:
            raise ValueError("Radius must be finite and greater than 0.")
        return round(self.dynamic_gauge_mm / radius_m, 4)

    def degree_to_radius(self, degree_deg: float) -> float:
        """RDSO standard: R = G / D."""
        if not math.isfinite(degree_deg) or degree_deg <= 0.0:
            raise ValueError("Degree of curve must be finite and greater than 0.")
        return round(self.dynamic_gauge_mm / degree_deg, 3)

    def _resolve_radius_and_degree(
        self,
        radius_m: Optional[float],
        degree_of_curve: Optional[float],
    ) -> Tuple[float, float]:
        """Resolve exact radius (m) and degree of curve from caller input."""
        if radius_m is None and degree_of_curve is None:
            raise ValueError("Either radius_m or degree_of_curve must be specified.")
        if radius_m is not None and degree_of_curve is None:
            r = float(radius_m)
            return r, self.radius_to_degree(r)
        if degree_of_curve is not None and radius_m is None:
            d = float(degree_of_curve)
            return self.degree_to_radius(d), d
        r = float(radius_m)  # type: ignore[arg-type]
        return r, self.radius_to_degree(r)

    def _equilibrium_cant_mm(self, radius_m: float, speed_kmh: float) -> float:
        """Compute theoretical equilibrium cant (mm) for speed (km/h) and radius (m)."""
        return (self.dynamic_gauge_mm * (speed_kmh ** 2)) / (self.cant_formula_divisor * radius_m)

    def _cant_rate_coeff(self, speed_kmh: float) -> float:
        """Select transition rate-of-gain coefficient based on operative speed threshold."""
        return (
            self.cant_rate_coeff_high_speed
            if speed_kmh >= self.high_speed_threshold_kmh
            else self.cant_rate_coeff_normal_speed
        )

    def _round_cant_safely(
        self,
        target_mm: float,
        upper_limit_mm: float,
        prefer_ceil: bool = True,
    ) -> float:
        """Round cant to configured step (e.g. 5 mm) without ever exceeding upper_limit_mm."""
        bounded = max(0.0, min(target_mm, upper_limit_mm))
        step_mm = self.cant_round_step_mm
        if step_mm <= 0.0:
            return bounded
        if prefer_ceil:
            rounded = math.ceil((bounded - 1e-9) / step_mm) * step_mm
        else:
            rounded = round(bounded / step_mm) * step_mm
        if rounded > upper_limit_mm + 1e-9:
            rounded = math.floor((upper_limit_mm + 1e-9) / step_mm) * step_mm
        return max(0.0, min(rounded, self.max_cant_mm))

    def _quantize_speed_limit(
        self,
        radius_m: float,
        cant_mm: float,
        design_speed_kmh: float,
    ) -> float:
        """Compute permissible speed Vmax = 0.27*sqrt(R*(Ca + Cd_max)), floored to 5 km/h & capped at design speed."""
        v_raw = self.vmax_speed_coeff * math.sqrt(radius_m * (cant_mm + self.max_cant_deficiency_mm))
        if v_raw >= 5.0:
            v_quantized = float(math.floor((v_raw + 1e-9) / 5.0) * 5.0)
        else:
            v_quantized = round(v_raw, 1)
        return min(design_speed_kmh, v_quantized)

    def _compute_cant_and_speed(
        self,
        radius_m: float,
        speed_kmh: float,
    ) -> Tuple[float, float, float, float, float]:
        """Compute rounded cant (Ca), operative Cd, design-speed Cd, goods Ce, and quantized Vmax.

        Under RDSO IRPWM & Indian Railways Curve Calculation Sheet (Sheet C-10):
        1. Target Ca is based on equilibrium speed (min(speed_kmh, 120.0)) or (C_eq - Cd_max),
           capped strictly by min(max_cant_mm, C_goods + max_cant_excess_mm).
        2. Ca rounds up to 5 mm steps only while remaining within that ceiling; otherwise it
           floors down so Ce <= 75 mm and Ca <= 165 mm always hold.
        3. Vmax is derived from Ca and max_cant_deficiency_mm, floored to 5 km/h and capped
           at speed_kmh; operative Cd is then recomputed at min(speed_kmh, Vmax).
        """
        c_eq_design = self._equilibrium_cant_mm(radius_m, speed_kmh)
        c_goods = self._equilibrium_cant_mm(radius_m, self.goods_train_speed_kmh)

        # Equilibrium speed: default 120 km/h for high speed / Group A (per Excel Sheet Row 11/25), or speed_kmh
        v_equim = min(speed_kmh, 120.0)
        c_equim = self._equilibrium_cant_mm(radius_m, v_equim)

        # Freight cant-excess ceiling takes precedence over passenger speed: Ce = Ca - C_goods <= max_cant_excess_mm
        ca_upper_limit = min(self.max_cant_mm, c_goods + self.max_cant_excess_mm)

        # Target cant meets passenger equilibrium / deficiency requirement within physical ceilings
        ca_min_req = max(0.0, c_eq_design - self.max_cant_deficiency_mm)
        ca_target = min(max(ca_min_req, c_equim), ca_upper_limit)
        ca_rounded = self._round_cant_safely(ca_target, ca_upper_limit, prefer_ceil=True)

        cd_at_design = max(0.0, c_eq_design - ca_rounded)
        v_max = self._quantize_speed_limit(radius_m, ca_rounded, speed_kmh)
        operative_speed = min(speed_kmh, v_max)
        cd_operative = max(0.0, self._equilibrium_cant_mm(radius_m, operative_speed) - ca_rounded)
        ce = max(0.0, ca_rounded - c_goods)
        return ca_rounded, cd_operative, cd_at_design, ce, v_max

    def _compute_required_transition_length(
        self,
        speed_kmh: float,
        ca_mm: float,
        cd_mm: float,
    ) -> float:
        """Compute theoretical IRPWM transition length Lt before deflection-angle bounding."""
        rate_coeff = self._cant_rate_coeff(speed_kmh)
        lt_1 = rate_coeff * cd_mm * speed_kmh
        lt_2 = rate_coeff * ca_mm * speed_kmh
        lt_3 = self.cant_gradient_transition_factor * ca_mm
        lt_raw = max(lt_1, lt_2, lt_3)
        step_m = self.transition_round_step_m
        lt_rounded = math.ceil((lt_raw - 1e-9) / step_m) * step_m if step_m > 0.0 else lt_raw
        return max(self.min_transition_length_m, lt_rounded)

    def _enforce_bounded_transition_limits(
        self,
        radius_m: float,
        design_speed_kmh: float,
        lt_bound_m: float,
        ca_nominal_mm: float,
    ) -> Tuple[float, float, float, float]:
        """Re-derive max feasible (Ca, Cd_op, Ce, Vmax) respecting IRPWM limits inside a fixed lt_bound_m."""
        c_goods = self._equilibrium_cant_mm(radius_m, self.goods_train_speed_kmh)
        if lt_bound_m <= 0.0:
            v_zero_cant = self._quantize_speed_limit(radius_m, 0.0, design_speed_kmh)
            cd_zero_cant = max(0.0, self._equilibrium_cant_mm(radius_m, v_zero_cant))
            return 0.0, cd_zero_cant, 0.0, v_zero_cant

        grad_factor = self.cant_gradient_transition_factor
        ca_grad_cap = (lt_bound_m / grad_factor) if grad_factor > 0.0 else ca_nominal_mm
        ca_upper = min(ca_nominal_mm, ca_grad_cap, self.max_cant_mm, c_goods + self.max_cant_excess_mm)
        ca_bounded = self._round_cant_safely(ca_upper, ca_upper, prefer_ceil=False)
        ce_bounded = max(0.0, ca_bounded - c_goods)

        v_cd_cap = self._quantize_speed_limit(radius_m, ca_bounded, design_speed_kmh)

        # Search highest permissible speed <= v_cd_cap satisfying hard IRPWM limits (rate <= ~50-55mm/s & Cd <= 75mm)
        permissible_rate_coeff = min(self.cant_rate_coeff_high_speed, self.cant_rate_coeff_normal_speed)
        v_top = int(math.floor(v_cd_cap / 5.0) * 5.0) if v_cd_cap >= 5.0 else 0
        chosen_v: Optional[float] = None
        for v_int in range(v_top, 0, -5):
            v_cand = float(v_int)
            cd_cand = max(0.0, self._equilibrium_cant_mm(radius_m, v_cand) - ca_bounded)
            req_lt = max(
                permissible_rate_coeff * ca_bounded * v_cand,
                permissible_rate_coeff * cd_cand * v_cand,
                grad_factor * ca_bounded,
            )
            if cd_cand <= self.max_cant_deficiency_mm + 1e-6 and req_lt <= lt_bound_m + 1e-6:
                chosen_v = v_cand
                break

        if chosen_v is None:
            denom = permissible_rate_coeff * max(ca_bounded, 1e-6)
            chosen_v = min(v_cd_cap, max(1.0, round(lt_bound_m / denom, 1)))

        cd_bounded = max(0.0, self._equilibrium_cant_mm(radius_m, chosen_v) - ca_bounded)
        return ca_bounded, cd_bounded, ce_bounded, chosen_v

    def _compute_transition_length(
        self,
        curve_id: str,
        radius_m: float,
        speed_kmh: float,
        ca_mm: float,
        cd_mm: float,
        delta_deg: float,
        delta_rad: float,
        bound_transition: bool,
    ) -> float:
        """Compute RDSO transition spiral length Lt with optional deflection bounding."""
        lt = self._compute_required_transition_length(speed_kmh, ca_mm, cd_mm)

        if not bound_transition:
            return lt

        max_lt = self.max_transition_spiral_ratio * radius_m * delta_rad
        if lt <= max_lt:
            return lt

        if delta_deg < self.min_transition_deflection_deg or max_lt < self.min_bounded_transition_length_m:
            logger.info(
                "Curve %s: Deflection %.2f° too small for spiral (max Lt=%.2fm); using simple circular curve.",
                curve_id, delta_deg, max_lt,
            )
            return 0.0

        adjusted_lt = max(self.min_bounded_transition_length_m, round(max_lt, 2))
        logger.info(
            "Curve %s: Theoretical Lt=%.1fm bounded by deflection angle (%.2f°) to Lt=%.2fm.",
            curve_id, lt, delta_deg, adjusted_lt,
        )
        return adjusted_lt

    def solve_curve(
        self,
        curve_id: str,
        pi_chainage: float,
        deflection_angle_deg: float,
        direction: CurveDirection,
        radius_m: Optional[float] = None,
        degree_of_curve: Optional[float] = None,
        speed_kmh: Optional[float] = None,
        bound_transition: bool = False,
    ) -> RDSOHorizontalCurve:
        """
        Solves complete horizontal curve geometry.
        User must provide EITHER radius_m OR degree_of_curve.
        """
        if not math.isfinite(pi_chainage):
            raise ValueError(f"pi_chainage must be finite; got {pi_chainage!r}.")
        if not math.isfinite(deflection_angle_deg):
            raise ValueError(f"deflection_angle_deg must be finite; got {deflection_angle_deg!r}.")

        r, d = self._resolve_radius_and_degree(radius_m, degree_of_curve)
        v = float(speed_kmh if speed_kmh is not None else self.default_speed_kmh)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"speed_kmh must be finite and greater than 0; got {v!r}.")

        delta_deg = abs(deflection_angle_deg)
        if delta_deg == 0.0 or delta_deg >= 180.0:
            raise ValueError("Deflection angle must be strictly between 0 and 180 degrees for a curve.")
        delta_rad = math.radians(delta_deg)

        ca_rounded, cd, cd_at_design, ce, v_max = self._compute_cant_and_speed(r, v)
        effective_cd = min(cd, self.max_cant_deficiency_mm)
        operative_speed = min(v, v_max)

        # Compute required transition length at operative speed & operative Cd
        lt_required = self._compute_required_transition_length(operative_speed, ca_rounded, effective_cd)
        lt = self._compute_transition_length(
            curve_id=curve_id,
            radius_m=r,
            speed_kmh=operative_speed,
            ca_mm=ca_rounded,
            cd_mm=effective_cd,
            delta_deg=delta_deg,
            delta_rad=delta_rad,
            bound_transition=bound_transition,
        )

        # If deflection angle bounded Lt below lt_required, backward-enforce IRPWM gradient & rate limits
        is_bounded_clamped = False
        if bound_transition and lt < lt_required - 1e-6:
            is_bounded_clamped = True
            ca_rounded, cd, ce, v_max = self._enforce_bounded_transition_limits(
                radius_m=r,
                design_speed_kmh=v,
                lt_bound_m=lt,
                ca_nominal_mm=ca_rounded,
            )

        warnings: List[str] = []
        if is_bounded_clamped:
            if lt <= 0.0:
                warnings.append(
                    f"Deflection ({delta_deg:.2f}°) too small for transition spiral (Lt=0m); "
                    f"cant omitted (Ca=0mm) and speed restricted to Vmax={v_max:.0f} km/h."
                )
            else:
                warnings.append(
                    f"Bounded transition (Lt={lt:.2f}m < {lt_required:.0f}m) sets Ca={ca_rounded:.0f}mm "
                    f"and Vmax={v_max:.0f} km/h to satisfy cant gradient (>=1 in {int(round(self.cant_gradient_transition_factor * 1000))}) "
                    "and permissible cant rate limits."
                )
        elif v_max < v - 1e-6:
            logger.warning(
                "Curve %s: Cant deficiency %.1fmm at %.1f km/h exceeds max %.1fmm (speed restricted to Vmax=%.1f km/h)",
                curve_id, cd_at_design, v, self.max_cant_deficiency_mm, v_max,
            )
            warnings.append(
                f"Cant deficiency ({cd_at_design:.1f}mm at {v:.0f} km/h) exceeds limit ({self.max_cant_deficiency_mm:.1f}mm); "
                f"speed restricted to Vmax={v_max:.0f} km/h (operative Cd={cd:.1f}mm)."
            )
        elif cd > self.max_cant_deficiency_mm:
            warnings.append(f"Cant deficiency ({cd:.1f}mm) slightly exceeds limit ({self.max_cant_deficiency_mm:.1f}mm).")
        if ce > self.max_cant_excess_mm:
            warnings.append(f"Cant excess ({ce:.1f}mm) exceeds limit ({self.max_cant_excess_mm:.1f}mm).")

        # Shift S = Lt^2 / (24*R), Spiral Angle theta_s = Lt / (2*R), Tangent T = (R+S)*tan(delta/2) + Lt/2
        shift = (lt ** 2) / (24.0 * r) if lt > 0.0 else 0.0
        theta_s_rad = (lt / (2.0 * r)) if lt > 0.0 else 0.0
        theta_s_deg = math.degrees(theta_s_rad)
        tangent_len = (r + shift) * math.tan(delta_rad / 2.0) + (lt / 2.0)

        delta_c_rad = max(0.0, delta_rad - (2.0 * theta_s_rad))
        if delta_c_rad <= 0.0:
            logger.warning(
                "Curve %s: Deflection angle (%.2f°) too small for transition length (%.1fm).",
                curve_id, delta_deg, lt,
            )
            warnings.append("Transitions consume the circular angle; curve is geometrically infeasible.")
            delta_c_rad = 0.0

        circular_len = r * delta_c_rad
        total_curve_len = (2.0 * lt) + circular_len
        apex_dist = ((r + shift) / math.cos(delta_rad / 2.0)) - r

        ch_ts = pi_chainage - tangent_len
        ch_sc = ch_ts + lt
        ch_cs = ch_sc + circular_len
        ch_st = ch_cs + lt
        if ch_ts < 0.0:
            warnings.append("Transition starts before chainage zero.")

        ch_prec = self.chainage_precision
        curve = RDSOHorizontalCurve(
            curve_id=curve_id,
            direction=direction,
            radius_m=round(r, 2),
            degree_of_curve=round(d, 3),
            deflection_angle_deg=round(delta_deg, 4),
            cant_actual_mm=ca_rounded,
            cant_deficiency_mm=round(cd, 2),
            transition_length_m=round(lt, 2),
            shift_m=round(shift, 4),
            tangent_length_m=round(tangent_len, 3),
            circular_length_m=round(circular_len, 3),
            total_curve_length_m=round(total_curve_len, 3),
            chainage_pi=round(pi_chainage, ch_prec),
            chainage_ts=round(ch_ts, ch_prec),
            chainage_sc=round(ch_sc, ch_prec),
            chainage_cs=round(ch_cs, ch_prec),
            chainage_st=round(ch_st, ch_prec),
            spiral_angle_deg=round(theta_s_deg, 4),
            apex_distance_m=round(apex_dist, 3),
            max_permissible_speed_kmh=v_max,
            cant_excess_mm=round(ce, 2),
            warnings=warnings,
        )

        logger.info(
            "Solved Curve %s: R=%.1fm, D=%.2f°, Lt=%.1fm, Shift=%.3fm, Tangent=%.2fm, TotalLen=%.2fm",
            curve_id, r, d, lt, shift, tangent_len, total_curve_len,
        )
        return curve

    @staticmethod
    def calculate_cubic_parabola_y(x: float, radius_m: float, transition_len_m: float) -> float:
        """
        RDSO Cubic Parabola formula: y = x^3 / (6 * R * Lt).
        x = distance along transition from TS (0 <= x <= Lt).
        y = perpendicular offset from tangent line.
        """
        if x <= 0.0 or radius_m <= 0.0 or transition_len_m <= 0.0:
            return 0.0
        return (x ** 3) / (6.0 * radius_m * transition_len_m)

