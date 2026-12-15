"""
Module: modules/bridge_callout_formatter.py
Purpose: Shared formatting helpers for Brownfield railway bridge callouts
         across Plan View and L-Section Profile View.
Standards: Indian Railways / RDSO Brownfield Doubling & Quadrupling
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Optional


def normalize_brownfield_bridge_label(raw_no: Any, fallback_ch_m: float) -> str:
    """Normalize raw bridge number into 'BR. NO.<no>' (or preserve LC labels).

    Args:
        raw_no: Raw bridge number from Excel/DB (e.g. '3B', 'BRNo-112', 'BR. NO.3B').
        fallback_ch_m: Chainage in meters used if raw_no is empty.

    Returns:
        Normalized uppercase label such as 'BR. NO.3B'.
    """
    txt = str(raw_no).strip() if raw_no is not None else ""
    if not txt or txt.lower() == "nan":
        return f"BR. NO.{fallback_ch_m:.0f}"

    upper = txt.upper()
    if upper.startswith("LC"):
        return upper

    cleaned = re.sub(
        r"^(?:BRIDGE\s*NO\.?\s*|BRIDGE\s*|BR\.?\s*NO\.?\s*|BRNO[-:\s]*|BR[-:\s]*)",
        "",
        upper,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        return upper
    return f"BR. NO.{cleaned}"


def format_railway_km_slash(ch_m: float) -> str:
    """Format distance in meters as Indian Railways KM slash post 'K/MMM' (e.g. 62 -> '0/062')."""
    if ch_m < 0.0:
        sign = "-"
        val = abs(ch_m)
    else:
        sign = ""
        val = ch_m
    km_int = int(val // 1000.0)
    m_rem = int(round(val % 1000.0))
    if m_rem >= 1000:
        km_int += 1
        m_rem = 0
    return f"{sign}{km_int}/{m_rem:03d}"


def format_railway_ch_plus(ch_m: float) -> str:
    """Format chainage in meters as 'K+MMM' (e.g. 43.0 -> '0+043', 43.5 -> '0+043.5')."""
    if ch_m < 0.0:
        sign = "-"
        val = abs(ch_m)
    else:
        sign = ""
        val = ch_m
    km_int = int(val // 1000.0)
    m_rem = val - km_int * 1000.0
    if abs(m_rem - round(m_rem)) < 1e-2:
        m_int = int(round(m_rem))
        if m_int >= 1000:
            km_int += 1
            m_int = 0
        return f"{sign}{km_int}+{m_int:03d}"

    whole_m = int(m_rem)
    frac_str = f"{m_rem - whole_m:.3f}".lstrip("0").rstrip("0").rstrip(".")
    return f"{sign}{km_int}+{whole_m:03d}{frac_str}"


def _extract_existing_km_str(row_dict: Mapping[str, Any], fallback_ch_m: float) -> str:
    """Extract existing railway KM post ('0/062') from row metadata/columns, or derive from chainage."""
    meta = row_dict.get("metadata")
    meta_lower = {str(k).strip().lower(): v for k, v in meta.items()} if isinstance(meta, Mapping) else {}

    km_keys = [
        "existing km",
        "existing_km",
        "exg. km",
        "exg_km",
        "exg km",
        "exg.km",
        "existingkm",
        "km post",
        "km_post",
        "kmpost",
        "railway km",
        "railway_km",
        "km",
    ]
    raw_val: Any = None
    matched_key = ""
    for src in (row_dict, meta_lower):
        for key in km_keys:
            if key in src and src[key] is not None and str(src[key]).strip() not in ("", "nan", "None"):
                raw_val = src[key]
                matched_key = key
                break
        if raw_val is not None:
            break

    if raw_val is None:
        return format_railway_km_slash(fallback_ch_m)

    raw_str = str(raw_val).strip().upper()
    if "/" in raw_str:
        return raw_str

    try:
        num = float(raw_str)
        if math.isnan(num):
            return format_railway_km_slash(fallback_ch_m)
        # Values in km columns are typically in km (e.g. 0.062 -> 62 m);
        # if someone passed meters >= 1000 in a non-km field, keep meters.
        if "km" in matched_key and abs(num) < 1000.0:
            return format_railway_km_slash(num * 1000.0)
        return format_railway_km_slash(num)
    except (ValueError, TypeError):
        return raw_str


def _format_type_and_span(br_type: str, span_str: str) -> str:
    """Format '<TYPE> (<SPAN>)' cleanly in uppercase without duplicate parentheses."""
    parts: list[str] = []
    t_clean = br_type.strip().upper()
    if t_clean and t_clean != "NAN":
        parts.append(t_clean)

    s_clean = span_str.strip().upper()
    if s_clean and s_clean not in ("NAN", "EXISTING TO RETAIN"):
        if s_clean.startswith("(") and s_clean.endswith(")"):
            parts.append(s_clean)
        else:
            parts.append(f"({s_clean})")
    return " ".join(parts)


def format_brownfield_bridge_lines(
    row_dict: Mapping[str, Any],
    ch_m: float,
    br_no: str,
    br_type: str,
    exg_span: str = "",
    prop_span: str = "",
    exg_type: str = "",
) -> tuple[str, str]:
    """Build standard Brownfield 2-line bridge callout strings.

    Format:
        Existing (Black / ACI 7, above line):
            BR. NO.3B AT KM: 0/062 RCC BOX (1X1.1X1.2M)
        Proposed (Red / ACI 1, below line):
            BR. NO.3B AT CH:0+043 RCC BOX (1X1.1X1.2M)

    Args:
        row_dict: Lowercase-keyed row dictionary from bridge schedule DataFrame.
        ch_m: Proposed alignment chainage in meters.
        br_no: Raw bridge number string.
        br_type: Proposed bridge type string (e.g. 'RCC BOX').
        exg_span: Existing span string (falls back to prop_span if empty).
        prop_span: Proposed span string.
        exg_type: Existing bridge type string (falls back to br_type if empty).

    Returns:
        Tuple of (existing_line_black, proposed_line_red).
    """
    br_label = normalize_brownfield_bridge_label(br_no, ch_m)
    exg_km = _extract_existing_km_str(row_dict, ch_m)
    prop_ch = format_railway_ch_plus(ch_m)

    eff_exg_type = exg_type.strip() or br_type
    eff_exg_span = exg_span.strip() or prop_span
    eff_prop_span = prop_span.strip() or exg_span

    exg_desc = _format_type_and_span(eff_exg_type, eff_exg_span)
    prop_desc = _format_type_and_span(br_type, eff_prop_span)

    exg_line = f"{br_label} AT KM: {exg_km}" + (f" {exg_desc}" if exg_desc else "")
    prop_line = f"{br_label} AT CH:{prop_ch}" + (f" {prop_desc}" if prop_desc else "")
    return exg_line, prop_line
