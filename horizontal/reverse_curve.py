"""
Module: horizontal/reverse_curve.py
Purpose: Solve an RDSO-compliant Reverse Curve (S-Curve) between two tangents
         with a configurable minimum straight tangent gap (default 50.0 m).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

try:
    from alignment.horizontal.alignment_curve_calculator import (
        AlignmentCurveCalculator,
        CalculatedAlignment,
    )
    from alignment.horizontal.curve_solver import CurveDirection
    from alignment.utils.logger import get_logger
except ImportError:
    from horizontal.alignment_curve_calculator import (
        AlignmentCurveCalculator,
        CalculatedAlignment,
    )
    from horizontal.curve_solver import CurveDirection
    from utils.logger import get_logger

logger = get_logger("ReverseCurveSolver")

Point2D = Tuple[float, float]


def _unit_vec(p_start: Point2D, p_end: Point2D, label: str) -> Tuple[float, float, float]:
    """Return (ux, uy, length) for segment p_start -> p_end."""
    dx = p_end[0] - p_start[0]
    dy = p_end[1] - p_start[1]
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        raise ValueError(f"{label} has zero length.")
    return dx / length, dy / length, length


def _signed_deflection_deg(u_in: Tuple[float, float], u_out: Tuple[float, float]) -> float:
    """Signed turn angle in degrees (+ = LEFT, - = RIGHT)."""
    cross = u_in[0] * u_out[1] - u_in[1] * u_out[0]
    dot = u_in[0] * u_out[0] + u_in[1] * u_out[1]
    return math.degrees(math.atan2(cross, dot))


def solve_reverse_curve_between_tangents(
    calculator: AlignmentCurveCalculator,
    t1_start: Point2D,
    t1_end: Point2D,
    t2_start: Point2D,
    t2_end: Point2D,
    *,
    radius1_m: Optional[float] = None,
    degree1: Optional[float] = None,
    use_transition1: bool = True,
    transition_length1_m: Optional[float] = None,
    radius2_m: Optional[float] = None,
    degree2: Optional[float] = None,
    use_transition2: bool = True,
    transition_length2_m: Optional[float] = None,
    speed_kmh: Optional[float] = None,
    min_straight_m: Optional[float] = None,
    start_chainage_m: float = 0.0,
) -> Dict[str, Any]:
    """
    Connect two tangents (T1: t1_start->t1_end, T2: t2_start->t2_end) with an
    opposite-direction reverse curve pair separated by at least `min_straight_m`.
    """
    u1x, u1y, len1 = _unit_vec(t1_start, t1_end, "Tangent 1")
    u2x, u2y, len2 = _unit_vec(t2_start, t2_end, "Tangent 2")

    req_gap = float(
        calculator.min_reverse_curve_straight_m if min_straight_m is None else min_straight_m
    )
    if req_gap < calculator.min_reverse_curve_straight_m - 1e-6:
        raise ValueError(
            f"Requested straight gap {req_gap:.2f}m is below RDSO minimum "
            f"{calculator.min_reverse_curve_straight_m:.1f}m."
        )

    eff_speed = float(speed_kmh if speed_kmh is not None else calculator.default_speed_kmh)

    def _evaluate(s1: float, s2: float) -> Optional[Tuple[Point2D, Point2D, float, float]]:
        pi1 = (t1_start[0] + s1 * u1x, t1_start[1] + s1 * u1y)
        pi2 = (t2_start[0] + s2 * u2x, t2_start[1] + s2 * u2y)
        mid_dx, mid_dy = pi2[0] - pi1[0], pi2[1] - pi1[1]
        mid_len = math.hypot(mid_dx, mid_dy)
        if mid_len <= 1e-3:
            return None
        um = (mid_dx / mid_len, mid_dy / mid_len)
        d1 = _signed_deflection_deg((u1x, u1y), um)
        d2 = _signed_deflection_deg(um, (u2x, u2y))
        if abs(d1) <= calculator.min_deflection_threshold_deg or abs(d2) <= calculator.min_deflection_threshold_deg:
            return None
        if d1 * d2 >= 0.0:
            return None  # Same direction; not a reverse curve

        dir1 = CurveDirection.LEFT if d1 > 0 else CurveDirection.RIGHT
        dir2 = CurveDirection.LEFT if d2 > 0 else CurveDirection.RIGHT
        c1 = calculator.solver.solve_curve(
            "RC-1", 0.0, abs(d1), dir1,
            radius_m=radius1_m if degree1 is None else None,
            degree_of_curve=degree1,
            speed_kmh=eff_speed,
            bound_transition=True,
            use_transition=use_transition1,
            transition_length_m=transition_length1_m,
        )
        c2 = calculator.solver.solve_curve(
            "RC-2", 0.0, abs(d2), dir2,
            radius_m=radius2_m if degree2 is None else None,
            degree_of_curve=degree2,
            speed_kmh=eff_speed,
            bound_transition=True,
            use_transition=use_transition2,
            transition_length_m=transition_length2_m,
        )
        if c1.tangent_length_m > s1 + 1e-3 or c2.tangent_length_m > (len2 - s2) + 1e-3:
            return None
        gap = mid_len - c1.tangent_length_m - c2.tangent_length_m
        return pi1, pi2, gap, mid_len

    # Start with PI1 at t1_end (s1 = len1) and PI2 at t2_start (s2 = 0); pull back if gap < req_gap
    chosen: Optional[Tuple[Point2D, Point2D, float, float]] = None
    steps = 20
    for step_idx in range(steps + 1):
        frac = step_idx / steps
        s1 = len1 * (1.0 - 0.5 * frac)
        s2 = len2 * (0.5 * frac)
        cand = _evaluate(s1, s2)
        if cand is not None and cand[2] + 1e-6 >= req_gap:
            chosen = cand
            break

    if chosen is None:
        raise ValueError(
            f"Cannot fit a reverse curve with >= {req_gap:.1f}m straight gap between the selected tangents. "
            "Try smaller radii/transitions or increase spacing between the tangents."
        )

    pi1, pi2, gap_m, _ = chosen
    spec1: Dict[str, Any] = {
        "radius_m": radius1_m,
        "degree_of_curve": degree1,
        "speed_kmh": eff_speed,
        "use_transition": use_transition1,
        "transition_length_m": transition_length1_m,
    }
    spec2: Dict[str, Any] = {
        "radius_m": radius2_m,
        "degree_of_curve": degree2,
        "speed_kmh": eff_speed,
        "use_transition": use_transition2,
        "transition_length_m": transition_length2_m,
    }

    calculated: CalculatedAlignment = calculator.calculate_alignment(
        [t1_start, pi1, pi2, t2_end],
        curve_specs={1: spec1, 2: spec2},
        start_chainage_m=start_chainage_m,
        auto_clamp_to_headroom=False,
        validate_reverse_curve_gap=True,
    )

    logger.info(
        "Solved reverse curve between tangents: PI1=(%.2f, %.2f), PI2=(%.2f, %.2f), straight_gap=%.2fm",
        pi1[0], pi1[1], pi2[0], pi2[1], gap_m,
    )
    return {
        "control_points": [t1_start, pi1, pi2, t2_end],
        "pi1": pi1,
        "pi2": pi2,
        "straight_gap_m": round(gap_m, 3),
        "min_required_gap_m": req_gap,
        "calculated": calculated,
    }
