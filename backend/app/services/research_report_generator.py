"""Module 8 — AI-Powered Research Report Generation & Export Service.

Synthesizes concise, executive-ready multi-agent research reports strictly from
persisted session results (`ResearchTask` + `ResearchAgentExecution` / `ResearchReport`)
without executing live market fetches, recalculating metrics, or mixing sessions.
Renders both ReportLab Platypus multi-page PDF and Markdown (.md) exports.
"""

from __future__ import annotations

import io
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import jwt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    CondPageBreak,
    Flowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.core.config import settings
from app.models import ResearchAgentExecution, ResearchReport, ResearchTask
from app.services.news_sentiment import normalize_news_report_sentiment

try:
    from zoneinfo import ZoneInfo

    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))

OPTIONAL_FINDING_KEYS: tuple[str, ...] = (
    "company_overview",
    "executive_summary",
    "fundamental_analysis",
    "technical_analysis",
    "news_sentiment",
    "risk_assessment",
    "conflicting_findings",
)

FINDING_LABELS: dict[str, str] = {
    "company_overview": "Company Overview",
    "executive_summary": "Detailed AI Executive Summary",
    "fundamental_analysis": "Fundamental Analysis",
    "technical_analysis": "Technical Analysis",
    "news_sentiment": "News and Sentiment Summary",
    "risk_assessment": "Risk Assessment",
    "conflicting_findings": "Conflicting Findings",
}

ALWAYS_INCLUDED_SECTIONS: tuple[str, ...] = (
    "Data Limitations and Uncertainty",
    "Inline Source Links & IST Timestamps",
)

EXPORT_TOKEN_PURPOSE = "module8_report_export"
EXPORT_TOKEN_TTL_SECONDS = 900  # 15 minutes


# =====================================================================
# Formatting & Curating Helpers
# =====================================================================

def _fmt_num(val: Any, decimals: int = 2, suffix: str = "", prefix: str = "") -> str:
    if val is None or val == "":
        return "Unavailable"
    try:
        num = float(val)
        return f"{prefix}{num:,.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_money(val: Any, currency: str = "", *, unit_hint: str = "") -> str:
    if val is None or val == "":
        return "Unavailable"
    try:
        num = float(val)
        cur = f"{currency} " if currency else ""
        abs_v = abs(num)
        sign = "-" if num < 0 else ""
        if "million" in str(unit_hint or "").lower():
            return f"{sign}{cur}{abs_v:,.1f}M"
        if abs_v >= 1e9:
            return f"{sign}{cur}{abs_v / 1e9:,.2f}B"
        if abs_v >= 1e6:
            return f"{sign}{cur}{abs_v / 1e6:,.2f}M"
        return f"{sign}{cur}{abs_v:,.2f}"
    except (TypeError, ValueError):
        return str(val)


def _parse_dt_or_date(val: Any) -> tuple[datetime | None, bool]:
    """Parse datetime or feed date string into (aware_datetime, is_date_only)."""
    if val is None or val == "":
        return None, False
    if isinstance(val, datetime):
        dt = val if val.tzinfo else val.replace(tzinfo=timezone.utc)
        return dt, False
    raw = str(val).strip()
    if not raw or raw.lower() in {"unavailable", "not supplied", "n/a", "none"}:
        return None, False
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        try:
            dt = datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=IST_TZ)
            return dt, True
        except ValueError:
            return None, False
    for fmt in ("%Y-%m-%d %H:%M UTC", "%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            return dt, False
        except ValueError:
            pass
    try:
        iso_norm = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.fromisoformat(iso_norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt, False
    except ValueError:
        return None, False


def _resolve_best_ts(*candidates: Any) -> Any:
    """Select the first candidate possessing a real time component, else date-only fallback."""
    date_fallback = None
    for cand in candidates:
        if cand is None or cand == "":
            continue
        dt, is_date_only = _parse_dt_or_date(cand)
        if dt is not None and not is_date_only:
            return cand
        if dt is not None and date_fallback is None:
            date_fallback = cand
    return date_fallback


def _fmt_date(val: Any) -> str:
    """Format calendar date cleanly as e.g. '23 Dec 2026'."""
    if val is None or val == "":
        return "Unavailable"
    dt, is_date_only = _parse_dt_or_date(val)
    if dt is None:
        return str(val)
    dt_use = dt if is_date_only else dt.astimezone(IST_TZ)
    return f"{dt_use.day:02d} {dt_use.strftime('%b %Y')}"


def _fmt_ts_parts(val: Any) -> tuple[str, str]:
    """Return ('23 Dec 2026', '2:51 PM IST' | 'Time unavailable')."""
    if val is None or val == "":
        return "Date unavailable", "Time unavailable"
    dt, is_date_only = _parse_dt_or_date(val)
    if dt is None:
        return str(val), "Time unavailable"
    if is_date_only:
        return f"{dt.day:02d} {dt.strftime('%b %Y')}", "Time unavailable"
    dt_ist = dt.astimezone(IST_TZ)
    hour_12 = dt_ist.hour % 12 or 12
    ampm = "AM" if dt_ist.hour < 12 else "PM"
    return f"{dt_ist.day:02d} {dt_ist.strftime('%b %Y')}", f"{hour_12}:{dt_ist.minute:02d} {ampm} IST"


def _fmt_ts(val: Any) -> str:
    """Format timestamp cleanly in IST: '23 Dec 2026, 2:51 PM IST'."""
    if val is None or val == "":
        return "Unavailable"
    d_str, t_str = _fmt_ts_parts(val)
    if d_str == "Date unavailable":
        return "Unavailable"
    if t_str == "Time unavailable":
        return f"{d_str} (Time unavailable)"
    return f"{d_str}, {t_str}"


def _fmt_ts_cell(val: Any) -> str:
    """Format two-line table timestamp: '23 Dec 2026\\n2:51 PM IST'."""
    d_str, t_str = _fmt_ts_parts(val)
    return f"{d_str}\n{t_str}"


def _safe_url(url: Any) -> str | None:
    if not url:
        return None
    s = str(url).strip()
    if s.lower().startswith("http://") or s.lower().startswith("https://"):
        return s
    return None


def _clean_sentence(text: Any) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    s = re.sub(r"\.\s*;", ".", s)
    s = re.sub(r";\s*\.", ".", s)
    return s


def _humanize_public_text(text: Any) -> str:
    """Strip internal agent, engine, or diagnostic terms without altering underlying facts."""
    s = _clean_sentence(text)
    if not s:
        return ""
    replacements = (
        (r"\bFundamental Analysis Agent\b", "Fundamental Analysis"),
        (r"\bTechnical Analysis Agent\b", "Technical Analysis"),
        (r"\bNews\s*(?:&|and)\s*Sentiment(?:\s+Analysis)?\s+Agent\b", "News and Sentiment Analysis"),
        (r"\bRisk Analysis Agent\b", "Risk Assessment"),
        (r"\bSupervisor Agent\b", "cross-discipline review"),
        (r"\bSupervisor Evaluation\b", "Comparison Summary"),
        (r"\bSupervisor\b", "cross-discipline review"),
        (r"\bvia Risk Engine\b", "(Historical Price & Risk Metrics)"),
        (r"\s*\(yfinance\)", ""),
        (r"\bdirec(?:t|tional)\s+agents?\b", "directional analyses"),
        (r"\banalytical\s+agents?\b", "analytical disciplines"),
        (r"\bcompleted\s+agents?\b", "completed analyses"),
        (r"\bacross\s+(\d+)\s+agent\(s\)", r"across \1 analytical areas"),
        (r"\b[Aa]gent\s+[Ff]indings\b", "Analytical Findings"),
        (r"\b[Aa]gent\s+[Oo]utputs?\b", "research findings"),
        (r"\bcross-agent\b", "cross-discipline"),
        (r"\bCross-Agent\b", "Cross-Discipline"),
        (r"\banalytical\s+area\(s\)", "analytical areas"),
        (r"\b[Aa]gents\b", "analytical areas"),
        (r"\b[Aa]gent\b", "analytical area"),
        (r"\b(\d+)\s+cross-discipline\s+conflict\(s\)", lambda m: "1 cross-discipline divergence" if m.group(1) == "1" else f"{m.group(1)} cross-discipline divergences"),
        (r"\b(\d+)\s+cross-discipline\s+tension\(s\)", lambda m: "1 cross-discipline divergence" if m.group(1) == "1" else f"{m.group(1)} cross-discipline divergences"),
        (r"\bdirectional agreement=0\b", "zero shared directional alignment"),
        (r"\bdirectional agreement=(\d+)\b", r"directional agreement count: \1"),
        (r"\banalytical\s+analytical(?:\s+areas)?\b", "analytical disciplines"),
        (r"\bin stored output\b", "in the available technical indicator dataset"),
        (r"\bNot calculated in stored output\b", "Unavailable"),
        (r"\bin this research session\b", "in the available research data"),
        (r"\bin this session\b", "in the available data"),
    )
    for pat, repl in replacements:
        s = re.sub(pat, repl, s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _is_numeric_cell(text_val: Any) -> bool:
    """Determine if a table cell displays a number, percentage, ratio, or currency figure."""
    if text_val is None:
        return False
    s = str(text_val).strip()
    if not s:
        return False
    low = s.lower()
    if any(w in low for w in ("unavailable", "increasing", "decreasing", "mixed", "healthy", "moderate", "high", "low", "evaluated", "trading days", "neutral", "positive", "negative", "yes", "no", "aligned")):
        return False
    pattern = r"^(?:(?:INR|USD|EUR|GBP|JPY|CHF|AUD|CAD|\$|₹|€|£)\s*)?[+-]?\d[\d,]*(?:\.\d+)?(?:%|M|B|K|x)?(?:\s*/\s*(?:(?:INR|USD|EUR|GBP|JPY|CHF|AUD|CAD|\$|₹|€|£)\s*)?[+-]?\d[\d,]*(?:\.\d+)?(?:%|M|B|K|x)?)*$"
    return bool(re.match(pattern, s))


def _resolve_display_exchange(raw_exchange: Any, provider_symbol: Any, task_market: Any) -> str:
    """Resolve display exchange name from listing suffix or raw provider exchange code without currency guessing."""
    sym = str(provider_symbol or "").strip().upper()
    raw = str(raw_exchange or "").strip().upper()
    mkt = str(task_market or "").strip().upper()

    suffix_map = {
        ".NS": "NSE",
        ".BO": "BSE",
    }
    for sfx, exch in suffix_map.items():
        if sym.endswith(sfx):
            return exch

    code_map = {
        "NSI": "NSE",
        "NSE": "NSE",
        "BOM": "BSE",
        "BSE": "BSE",
        "NMS": "NASDAQ",
        "NGM": "NASDAQ",
        "NCM": "NASDAQ",
        "NAS": "NASDAQ",
        "NASDAQ": "NASDAQ",
        "NYQ": "NYSE",
        "NYSE": "NYSE",
        "LSE": "LSE",
        "LON": "LSE",
        "TOR": "TSX",
        "TSX": "TSX",
    }
    for cand in (raw, mkt):
        if cand in code_map:
            return code_map[cand]
    return "Exchange unavailable"


def _sanitize_peer_text(text: Any, ticker: str) -> str:
    s = _humanize_public_text(text)
    low = s.lower()
    if (
        not s
        or "12-company" in low
        or "historical us dataset" in low
        or "historical cohort" in low
        or "sole designated representative" in low
        or "preprocessed dataset" in low
        or "csv" in low
        or "training" in low
    ):
        return (
            f"Comparable peer financial benchmarks could not be reliably matched for {ticker} "
            "by industry classification, currency, and fiscal period; unrelated industries were excluded."
        )
    return s


def _resolve_statement_currency(
    f_rev: dict[str, Any],
    f_prof: dict[str, Any],
    f_ov: dict[str, Any],
    f_meta: dict[str, Any],
    fallback_trading_currency: str,
) -> str:
    """Resolve financial statement currency from revenue/profitability unit headers before trading currency."""
    for unit_src in (f_rev.get("unit"), f_prof.get("unit"), f_ov.get("reporting_unit")):
        s = str(unit_src or "").upper()
        for code in ("USD", "INR", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD"):
            if re.search(rf"\b{code}\b", s):
                return code
    summary_s = str(f_rev.get("summary") or "")
    if re.search(r"\$\d", summary_s) and "INR" not in str(f_rev.get("unit") or "").upper():
        return "USD"
    return str(f_ov.get("reporting_currency") or f_meta.get("reporting_currency") or fallback_trading_currency or "N/A")


def _classify_missing_audit_fields(f_audit: dict[str, Any]) -> tuple[int, int, list[str], int, list[str], str]:
    """Separate core statement fields from optional per-share metrics and company/macro metadata."""
    missing_brk = f_audit.get("missing_breakdown") or {}
    opt_from_brk = list((missing_brk.get("optional_financial_metrics") or {}).get("fields") or [])
    meta_from_brk = list((missing_brk.get("company_metadata") or {}).get("fields") or [])
    macro_from_brk = list((missing_brk.get("macroeconomic_indicators") or {}).get("fields") or [])
    meta_list_brk = sorted(set(meta_from_brk + macro_from_brk))

    if f_audit.get("missing_core_values_count") is not None:
        cm = int(f_audit.get("missing_core_values_count") or 0)
        om = int(f_audit.get("missing_optional_count") or len(opt_from_brk))
        mm = int(f_audit.get("missing_metadata_count") or 0) + int(f_audit.get("missing_macro_count") or 0)
        return cm, om, opt_from_brk, mm, meta_list_brk, _humanize_public_text(f_audit.get("audit_summary") or "Completed")

    details = f_audit.get("missing_values_details") or []
    if details:
        core_fields: set[str] = set()
        core_cnt = 0
        opt_fields: set[str] = set()
        opt_cnt = 0
        meta_fields: set[str] = set()
        meta_cnt = 0
        for d in details:
            fname = str((d or {}).get("field") or "").strip()
            low = fname.lower()
            if any(k in low for k in ("earning per share", "eps", "free cash flow per share", "fcf per share")):
                opt_cnt += 1
                opt_fields.add(fname)
            elif any(k in low for k in ("market cap", "employee", "inflation", "gdp")):
                meta_cnt += 1
                meta_fields.add(fname)
            else:
                core_cnt += 1
                if fname:
                    core_fields.add(fname)
        opt_list = sorted(opt_fields)
        meta_list = sorted(meta_fields)
        if core_cnt == 0:
            summary_txt = (
                f"Core income-statement, balance-sheet, and cash-flow fields are complete (0 missing); "
                f"{opt_cnt + meta_cnt} supplementary per-share, metadata, or macro fields were unavailable."
            )
        else:
            summary_txt = _humanize_public_text(f_audit.get("audit_summary") or f"{core_cnt} core financial statement cell(s) missing.")
        return core_cnt, opt_cnt, opt_list, meta_cnt, meta_list, summary_txt

    cm_raw = int(f_audit.get("missing_values_count") or 0)
    return cm_raw, int(f_audit.get("missing_optional_count") or 0), opt_from_brk, 0, meta_list_brk, _humanize_public_text(f_audit.get("audit_summary") or "Completed")


def _count_headline_only_items(n_rep: dict[str, Any] | None) -> int:
    """Count headline-only items reliably across both modern and legacy news payloads."""
    if not n_rep:
        return 0
    nov = n_rep.get("sentiment_overview") or {}
    eb = nov.get("evidence_breakdown") or {}
    if isinstance(eb, dict) and eb.get("headline_only") is not None:
        return int(eb.get("headline_only") or 0)
    off_eb = nov.get("official_evidence_breakdown") or {}
    sec_eb = nov.get("secondary_news_evidence_breakdown") or {}
    if off_eb or sec_eb:
        return int(off_eb.get("headline_only") or 0) + int(sec_eb.get("headline_only") or 0)
    cnt = 0
    for it in (n_rep.get("official_announcements") or []) + (n_rep.get("news_articles") or []):
        el = str(it.get("evidence_level") or it.get("evidence_label") or "").lower()
        if "headline" in el and "snippet" not in el and "full" not in el and "complete" not in el:
            cnt += 1
    return cnt


def _capital_return_label(fa: dict[str, Any]) -> str:
    """Use an accurate financial name when the stored ratio is Net Income / (LT Debt + Equity)."""
    roi_def = str(fa.get("roi_definition") or "").lower()
    if ("net income" in roi_def and ("invested capital" in roi_def or "long-term debt" in roi_def)) or fa.get("roi_percent") is not None:
        return "Return on Long-Term Capital"
    return "Return on Investment (ROI)"


def _ratio_meaning(
    metric_key: str,
    val: Any,
    *,
    custom_roi_def: str | None = None,
) -> str:
    if val is None or val == "":
        if metric_key == "roi":
            return "Unavailable because Net Income or Long-Term Debt + Shareholders' Equity inputs were missing."
        return "Not supplied by the financial data provider for this reporting period."
    if metric_key == "current_ratio":
        try:
            cr_f = float(val)
            if cr_f < 1.0:
                return "Current assets relative to current liabilities (<1.0x indicates short-term liquidity below current obligations)."
            if cr_f < 1.2:
                return "Current assets relative to current liabilities (1.0x–1.19x reflects limited short-term liquidity headroom above current obligations)."
            return "Current assets relative to current liabilities (>=1.2x indicates solid short-term liquidity coverage)."
        except (TypeError, ValueError):
            pass
    if metric_key == "roe":
        try:
            roe_f = float(val)
            if roe_f >= 60.0:
                return "Net profit relative to shareholders' equity; elevated readings may reflect a compact equity base from share repurchases or leverage alongside profitability."
        except (TypeError, ValueError):
            pass
    meanings = {
        "revenue_growth": "Measures year-over-year expansion in top-line operating revenue.",
        "gross_margin": "Share of revenue retained after direct cost of goods or services.",
        "net_margin": "Percentage of revenue converted into bottom-line after-tax profit.",
        "roe": "Net profit generated per unit of shareholders' equity capital.",
        "roa": "Operating profitability relative to total balance-sheet assets.",
        "roi": "Calculated metric: Net Income divided by (Long-Term Debt + Shareholders' Equity); distinct from NOPAT-based ROIC and conventional ROI.",
        "current_ratio": "Short-term assets relative to short-term liabilities.",
        "debt_equity": "Financial leverage comparing total debt against shareholders' equity.",
        "ocf": "Net cash generated from core business operations during the fiscal period.",
    }
    if metric_key == "roi" and custom_roi_def:
        return "Calculated metric: Net Income divided by (Long-Term Debt + Shareholders' Equity); distinct from NOPAT-based ROIC and conventional ROI."
    return meanings.get(metric_key, "Quantitative financial statement indicator.")


def _build_financial_health_justification(fa: dict[str, Any], company_name: str) -> str:
    """Build a plain-language, metric-backed financial assessment with capital-structure & liquidity nuance."""
    parts: list[str] = []
    npm = fa.get("net_profit_margin_percent")
    roe = fa.get("roe_percent")
    roa = fa.get("roa_percent")
    cr = fa.get("current_ratio")
    de = fa.get("debt_to_equity_ratio")
    ocf = fa.get("operating_cash_flow")
    fin_cf = fa.get("financing_cash_flow")
    eq_val = fa.get("shareholder_equity")
    rev_trend = str(fa.get("revenue_trend") or "").strip().lower()
    rev_yoy = fa.get("revenue_growth_percent")
    cur = fa.get("currency") or ""
    unit_h = fa.get("statement_unit") or ""

    prof_bits: list[str] = []
    if npm is not None:
        prof_bits.append(f"net profit margin of {_fmt_num(npm, 2, '%')}")
    if roe is not None:
        prof_bits.append(f"ROE of {_fmt_num(roe, 2, '%')}")
    if roa is not None:
        prof_bits.append(f"ROA of {_fmt_num(roa, 2, '%')}")
    if prof_bits:
        parts.append(f"{company_name} records profitability metrics featuring a {', '.join(prof_bits)}.")

    try:
        if roe is not None and float(roe) >= 60.0:
            cap_reasons: list[str] = []
            if eq_val is not None:
                cap_reasons.append(f"a compact equity base ({_fmt_money(eq_val, cur, unit_hint=unit_h)})")
            if fin_cf is not None and float(fin_cf) < 0:
                cap_reasons.append("substantial capital returns such as share repurchases/dividends")
            if de is not None and float(de) >= 0.4:
                cap_reasons.append(f"balance-sheet leverage (D/E {_fmt_num(de, 2)})")
            reason_txt = "; ".join(cap_reasons) if cap_reasons else "a compact equity base and capital-structure leverage"
            parts.append(
                f"Because ROE ({_fmt_num(roe, 2, '%')}) is amplified by {reason_txt}, return on total assets ({_fmt_num(roa, 2, '%')}) provides essential operating context."
            )
    except (TypeError, ValueError):
        pass

    liq_bits: list[str] = []
    if cr is not None:
        cr_f = float(cr)
        if cr_f < 1.0:
            liq_label = "tight short-term liquidity headroom below current obligations"
        elif cr_f < 1.2:
            liq_label = "limited short-term liquidity headroom just above current obligations"
        elif cr_f < 1.5:
            liq_label = "moderate short-term liquidity buffer"
        else:
            liq_label = "solid short-term liquidity buffer"
        liq_bits.append(f"{liq_label} (current ratio {_fmt_num(cr, 2)})")
    if de is not None:
        de_f = float(de)
        lev_label = "low" if de_f <= 0.4 else ("moderate" if de_f <= 1.2 else "elevated")
        liq_bits.append(f"{lev_label} leverage (debt-to-equity {_fmt_num(de, 2)})")
    if ocf is not None:
        ocf_dir = "positive" if float(ocf) > 0 else "negative"
        liq_bits.append(f"{ocf_dir} operating cash flow ({_fmt_money(ocf, cur, unit_hint=unit_h)})")
    if liq_bits:
        parts.append(f"Balance-sheet stability reflects {', '.join(liq_bits)}.")

    if rev_trend and rev_trend != "unavailable":
        growth_s = f" ({_fmt_num(rev_yoy, 2, '%')} latest YoY)" if rev_yoy is not None else ""
        parts.append(f"Multi-year revenue trajectory has been {rev_trend}{growth_s}.")
    elif rev_yoy is not None:
        parts.append(f"Latest annual revenue growth stood at {_fmt_num(rev_yoy, 2, '%')}.")

    health_lbl = str(fa.get("financial_health_classification") or "Assessed").strip()
    parts.append(
        f"The {health_lbl} classification is an analytical model interpretation derived from available statement ratios rather than a forward performance guarantee or confirmation of complete provider data."
    )
    cm = int(fa.get("missing_core_count") or 0)
    om = int(fa.get("missing_optional_count") or 0)
    mm = int(fa.get("missing_meta_count") or 0)
    tot_miss = cm + om + mm
    if tot_miss > 0:
        if cm == 0:
            parts.append(
                f"The historical statement audit recorded {tot_miss} missing supplementary or metadata field(s) ({om} optional per-share and {mm} company metadata or macro items) alongside 0 missing core financial statement fields; missing items limit auxiliary cross-checks and lower confidence without serving as positive or negative company evidence."
            )
        else:
            parts.append(
                f"The statement audit identified {tot_miss} missing field(s) including {cm} core statement item(s), which lowers analytical confidence without constituting positive or negative financial evidence."
            )

    return " ".join(parts) if parts else _humanize_public_text(fa.get("synopsis") or "Financial health was assessed from the latest available financial statements.")


def _build_forecast_reliability_note(
    horizon_days: Any,
    da_pct: Any,
    mape_pct: Any,
    rmse_pct: Any,
    eval_samples: Any,
) -> str:
    """Generate dynamic accuracy caveat directly from the session's actual out-of-sample evaluation metrics."""
    if da_pct is None:
        return "Out-of-sample directional accuracy metrics were unavailable; statistical forecasts reflect historical price patterns and are not guaranteed outcomes."
    try:
        da = float(da_pct)
    except (TypeError, ValueError):
        return "Statistical forecasts estimate short-horizon patterns and do not guarantee future market performance."

    h_txt = f"{horizon_days}-trading-day" if horizon_days else "forecast"
    samp_txt = f" across {eval_samples} historical rollouts" if eval_samples else ""
    err_bits: list[str] = []
    if mape_pct is not None:
        err_bits.append(f"MAPE {_fmt_num(mape_pct, 2, '%')}")
    if rmse_pct is not None:
        err_bits.append(f"RMSE {_fmt_num(rmse_pct, 2, '%')}")
    err_clause = f" ({', '.join(err_bits)})" if err_bits else ""
    miss_pct = max(0.0, 100.0 - da)

    if da < 54.0:
        return (
            f"For the {h_txt} horizon{samp_txt}, out-of-sample directional accuracy of {_fmt_num(da, 2, '%')}{err_clause} "
            f"is close to a 50% coin-flip baseline, indicating low standalone directional reliability even when point-price error is modest."
        )
    if da < 65.0:
        return (
            f"For the {h_txt} horizon{samp_txt}, out-of-sample directional accuracy of {_fmt_num(da, 2, '%')}{err_clause} "
            f"shows modest above-chance historical consistency (mispredicting direction in {_fmt_num(miss_pct, 2, '%')} of test rollouts) "
            f"and remains an unguaranteed statistical estimate sensitive to earnings surprises or regime shifts."
        )
    return (
        f"For the {h_txt} horizon{samp_txt}, out-of-sample directional accuracy of {_fmt_num(da, 2, '%')}{err_clause} "
        f"reflects stronger historical sample consistency (incorrect direction in {_fmt_num(miss_pct, 2, '%')} of test rollouts), "
        f"though historical backtests do not guarantee future returns or anticipate sudden news shocks."
    )


def _format_fundamental_coverage(
    hist_cov: Any,
    rev_table: list[dict[str, Any]],
    basis: str,
) -> str:
    raw = str(hist_cov or "").strip()
    if raw and raw.lower() not in {"unavailable", "n/a", "none"}:
        cleaned = re.sub(r"\bperiod\(s\)", "periods", raw)
        if not cleaned.upper().startswith("FY"):
            cleaned = f"FY {cleaned}"
        return cleaned if basis.lower() in cleaned.lower() else f"{cleaned} ({basis})"
    years = [int(r["year"]) for r in rev_table if isinstance(r, dict) and str(r.get("year") or "").isdigit()]
    if years:
        return f"FY {min(years)}–{max(years)} ({len(years)} {basis} periods)" if len(years) > 1 else f"FY {years[0]} ({basis})"
    return f"{basis} statements"


def _extract_calendar_dates(text: str) -> set[tuple[int, int, int]]:
    """Extract normalized (year, month, day) tuples from natural-language or ISO dates."""
    months = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
        "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    }
    found: set[tuple[int, int, int]] = set()
    for m in re.finditer(r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2}),?\s+(\d{4})\b", text or "", re.I):
        mon = months.get(m.group(1).lower())
        if mon:
            found.add((int(m.group(3)), mon, int(m.group(2))))
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text or ""):
        found.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return found


def _is_genuine_news_conflict(scf: dict[str, Any]) -> bool:
    """Filter out pseudo-conflicts such as formatting differences ('$8.5 Billion' vs '$8.5 billion', 'December 08, 2026' vs 'December 8, 2026')."""
    ctype = str(scf.get("conflict_type") or "").lower()
    if "insufficient evidence" in ctype:
        return False
    exact_diff = str(scf.get("exact_difference") or "").strip()
    vs_m = re.search(r"\((.+?)\s+vs\.?\s+(.+?)\)", exact_diff, re.I)
    if vs_m:
        lhs_raw, rhs_raw = vs_m.group(1).strip(), vs_m.group(2).strip()
        lhs = re.sub(r"[\s,]+", " ", lhs_raw.lower())
        rhs = re.sub(r"[\s,]+", " ", rhs_raw.lower())
        if lhs == rhs:
            return False
        d_lhs = _extract_calendar_dates(lhs_raw)
        d_rhs = _extract_calendar_dates(rhs_raw)
        if d_lhs and d_lhs == d_rhs:
            return False
    srcs = scf.get("sources") or []
    if len(srcs) >= 2:
        c0 = str(srcs[0].get("claim") or "").strip()
        c1 = str(srcs[1].get("claim") or "").strip()
        nums0 = {n.lower() for n in re.findall(r"\$?\d[\d.,]*\s*(?:billion|million|%|bn|mn|b|m)?", c0, re.I)}
        nums1 = {n.lower() for n in re.findall(r"\$?\d[\d.,]*\s*(?:billion|million|%|bn|mn|b|m)?", c1, re.I)}
        s0 = str(srcs[0].get("sentiment") or "").lower()
        s1 = str(srcs[1].get("sentiment") or "").lower()
        compatible_tone = (s0 == s1 or {"positive", "neutral"} >= {s0, s1})
        if nums0 and nums0 == nums1 and compatible_tone:
            return False
        d0 = _extract_calendar_dates(c0)
        d1 = _extract_calendar_dates(c1)
        if d0 and d0 == d1 and compatible_tone and (nums0 == nums1 or (not nums0 and not nums1)):
            return False
    return True


def _headline_looks_non_adverse(headline: str) -> bool:
    low = str(headline or "").lower()
    pos_cues = ("beat expectations", "beats expectations", "record revenue", "wins ", "wins multi-year", "expands partnership", "great news")
    neg_cues = ("fall", "fell", "drop", "downgrade", "lawsuit", "countersuit", "overvalued", "risk", "cut", "miss", "decline", "loss", "probe", "warning", "investigation")
    return any(p in low for p in pos_cues) and not any(n in low for n in neg_cues)


def _format_item_tone_and_evidence(it: dict[str, Any]) -> tuple[str, bool]:
    """Preserve evidence depth and flag headline-only ambiguous classifications honestly."""
    raw_sent = str(it.get("sentiment") or "neutral").strip().lower()
    ev_lvl = str(it.get("evidence_level") or "").lower()
    ev_txt = str(it.get("evidence_completeness") or it.get("evidence_label") or "Unavailable")
    has_body = bool(str(it.get("summary") or "").strip()) or ("complete" in ev_lvl or "full" in ev_lvl or "snippet" in ev_lvl)
    is_hl_only = ("headline" in ev_lvl) or ("headline only" in ev_txt.lower() and not has_body)

    if is_hl_only and raw_sent == "negative" and _headline_looks_non_adverse(it.get("headline") or ""):
        return "Uncertain (Stored: Negative) · Headline Only", True
    if is_hl_only and raw_sent in {"positive", "negative"} and not has_body:
        return f"{raw_sent.title()} · Headline Only (Limited Context)", False
    return f"{raw_sent.title()} · {ev_txt}", False


def _is_routine_disclosure(text: str) -> bool:
    """Identify routine exchange filings or non-adverse corporate announcements."""
    low = str(text or "").lower()
    routine_cues = ("regulation 30", "newspaper publication", "investor conference", "esop", "esos", "esps", "trading window")
    adverse_cues = ("lawsuit", "countersuit", "penalty", "fine", "sanction", "probe", "investigation", "subpoena", "suspension", "fraud", "violation")
    return any(r in low for r in routine_cues) and not any(a in low for a in adverse_cues)


def _sanitize_risk_scenarios(
    raw_scen: dict[str, Any],
    *,
    technical_sr_available: bool,
    sector_risks: dict[str, Any],
    tech_vol_pct: float | None = None,
    risk_vol_pct: float | None = None,
    all_four_completed: bool = True,
    missing_core_count: int = 0,
) -> dict[str, Any]:
    """Ensure conditional scenarios are logical, evidence-backed, free of missing-field improvement claims, and distinguish short-term vs baseline volatility."""
    verified_adverse_titles: list[str] = []
    suspicious_titles: set[str] = set()
    for rk in (sector_risks.get("risks") or []):
        title = str(rk.get("title") or "").strip()
        if not title:
            continue
        if _headline_looks_non_adverse(title) or _is_routine_disclosure(title) or "factual conflict group" in title.lower():
            suspicious_titles.add(title.lower())
        else:
            verified_adverse_titles.append(title)

    cleaned: dict[str, Any] = {}
    for sk, sval in (raw_scen or {}).items():
        if not isinstance(sval, dict):
            continue
        sc_copy = dict(sval)
        out_conds: list[str] = []
        is_pos = "positive" in sk
        is_neu = "neutral" in sk
        is_neg = "negative" in sk
        for raw_c in (sval.get("conditions") or []):
            c = _humanize_public_text(raw_c)
            if not c:
                continue
            low_c = c.lower()

            # Drop missing-financial-field / data-audit references from Positive Scenario & non-core negative claims
            if is_pos and any(k in low_c for k in ("company data audit", "missing field", "missing financial", "incomplete financial", "flagged financial metric")):
                continue
            if is_neg and missing_core_count == 0 and any(k in low_c for k in ("company data audit", "incomplete financial statement metrics")):
                continue

            # Replace misleading positive headline or routine Regulation 30 disclosure inside risk scenarios
            matched_suspicious = any(st in low_c for st in suspicious_titles) or _is_routine_disclosure(c)
            if not matched_suspicious:
                m_paren = re.search(r"\((.{15,})\)\s*\.?$", c)
                if m_paren:
                    inner = m_paren.group(1).strip().lower()
                    matched_suspicious = any(st in inner or inner in st for st in suspicious_titles) or _headline_looks_non_adverse(inner) or _is_routine_disclosure(inner)
            if matched_suspicious:
                if is_neg:
                    if verified_adverse_titles:
                        c = f"Materialization of verified adverse legal, regulatory, or valuation risks (such as {verified_adverse_titles[0]})"
                    else:
                        c = "Emergence of material regulatory, legal, or operational disruptions impacting margins or supply"
                else:
                    c = "Continued absence of adverse legal, regulatory, or operational disruptions"

            # Never describe analytical coverage as partial/incomplete when all four analyses completed
            if is_neu and all_four_completed:
                c = re.sub(
                    r"(?:missing,\s*outdated,\s*or\s*partial\s*analytical\s*coverage|incomplete\s+or\s+outdated\s+multi-analytical\s+area\s+coverage)",
                    "incomplete supplementary provider valuation fields (such as per-share metrics) or headline-only news context",
                    c,
                    flags=re.I,
                )

            # Clearly distinguish elevated short-term volatility (e.g., 37.58% trailing 20d) from baseline (32.95%) and hypothetical future moderation
            if is_pos and "historical volatility" in low_c and ("contained" in low_c or "moderates" in low_c):
                if tech_vol_pct is not None and risk_vol_pct is not None and (tech_vol_pct >= 35.0 or abs(tech_vol_pct - risk_vol_pct) >= 1.0):
                    c = (
                        f"If elevated short-term trailing 20-day volatility ({_fmt_num(tech_vol_pct, 2, '%')} annualized) were to moderate below 35% "
                        f"toward or below the full-window historical baseline ({_fmt_num(risk_vol_pct, 2, '%')} annualized), adverse price swings could ease under calmer market conditions"
                    )
                elif risk_vol_pct is not None:
                    c = (
                        f"If historical price volatility (currently {_fmt_num(risk_vol_pct, 2, '%')} annualized) moderates under hypothetical calmer trading conditions, "
                        "large adverse price swings could diminish"
                    )

            if not technical_sr_available:
                c = re.sub(r"\s*and\s+breakdown\s+below\s+support\b", " without confirmed trend stabilization", c, flags=re.I)
                c = re.sub(r"\bbreakdown\s+below\s+support\b", "continued downward trend pressure", c, flags=re.I)
            out_conds.append(c)
        sc_copy["conditions"] = out_conds
        cleaned[sk] = sc_copy
    return cleaned


def _curate_significant_news(
    official_items: list[dict[str, Any]],
    news_items: list[dict[str, Any]],
    *,
    max_official: int = 6,
    max_news: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select significant, non-duplicate company items; drop cross-feed echoes & routine chatter."""

    def _norm_topic(headline: str) -> str:
        s = str(headline or "").strip().lower()
        s = re.sub(r"^(press\s+release|update|intimation)\s*[-–:]\s*", "", s)
        s = re.sub(r"['\"’`.,!?:;()-]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _priority(it: dict[str, Any], is_official: bool) -> tuple[int, int, int, int, str]:
        sent = str(it.get("sentiment") or "neutral").lower()
        is_directional = 1 if sent in {"positive", "negative"} else 0
        ev_lvl = str(it.get("evidence_level") or it.get("evidence_label") or "").lower()
        ev_score = 3 if ("complete" in ev_lvl or "full" in ev_lvl) else (2 if ("summary" in ev_lvl or "snippet" in ev_lvl or "filing" in ev_lvl or "excerpt" in ev_lvl) else 1)
        cat = str(it.get("event_category") or "").lower()
        is_routine_mkt = 1 if ("stock-price movement" in cat or "market commentary" in cat) else 0
        is_exchange = 1 if ("exchange" in str(it.get("source_type") or "").lower() or "nse" in str(it.get("source_name") or "").lower() or "sec" in str(it.get("source_name") or "").lower()) else 0
        pub_raw = str(it.get("published_at") or "")
        return (is_directional, 1 - is_routine_mkt, ev_score, is_exchange if is_official else 0, pub_raw)

    # First pass: across official items, keep highest-evidence/exchange item per unique underlying topic
    seen_topics: set[str] = set()
    off_sorted = sorted(official_items, key=lambda x: _priority(x, True), reverse=True)
    curated_off: list[dict[str, Any]] = []
    for it in off_sorted:
        key = _norm_topic(it.get("headline") or "")
        evt_id = str(it.get("unique_event_id") or "").strip()
        # Prefer deduplication by normalized topic AND avoid duplicate announcements of identical event
        if key and key in seen_topics:
            continue
        if evt_id and evt_id in seen_topics:
            continue
        if key:
            seen_topics.add(key)
        if evt_id:
            seen_topics.add(evt_id)
        curated_off.append(it)
        if len(curated_off) >= max_official:
            break

    # Second pass: select significant secondary news & analyst commentary (suppress repetitive daily price moves)
    news_sorted = sorted(news_items, key=lambda x: _priority(x, False), reverse=True)
    curated_news: list[dict[str, Any]] = []
    price_chatter_count = 0
    for it in news_sorted:
        key = _norm_topic(it.get("headline") or "")
        evt_id = str(it.get("unique_event_id") or "").strip()
        if (key and key in seen_topics) or (evt_id and evt_id in seen_topics):
            continue
        cat = str(it.get("event_category") or "").lower()
        is_routine_mkt = ("stock-price movement" in cat or "market commentary" in cat) and str(it.get("sentiment") or "neutral").lower() == "neutral"
        if is_routine_mkt:
            price_chatter_count += 1
            if price_chatter_count > 1:
                continue  # Keep at most 1 representative trading commentary row; skip near-identical weekday chatter
        if key:
            seen_topics.add(key)
        if evt_id:
            seen_topics.add(evt_id)
        curated_news.append(it)
        if len(curated_news) >= max_news:
            break

    # Sort selected items chronologically descending for clean reader scan
    curated_off.sort(key=lambda x: str(x.get("published_at") or ""), reverse=True)
    curated_news.sort(key=lambda x: str(x.get("published_at") or ""), reverse=True)
    return curated_off, curated_news


# =====================================================================
# Selection & Token Verification (Preserved Contracts)
# =====================================================================

def normalize_selected_findings(raw_findings: list[str] | None) -> list[str]:
    if not raw_findings:
        return []
    allowed = set(OPTIONAL_FINDING_KEYS)
    seen: set[str] = set()
    ordered: list[str] = []
    req_set = {f for f in raw_findings if f in allowed}
    for key in OPTIONAL_FINDING_KEYS:
        if key in req_set and key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def create_export_token(
    *,
    user_id: str,
    task_id: str,
    export_format: str,
    selected_findings: list[str],
    file_name: str,
    generated_at: datetime,
) -> tuple[str, str]:
    jti = str(uuid.uuid4())
    exp = generated_at + timedelta(seconds=EXPORT_TOKEN_TTL_SECONDS)
    payload = {
        "purpose": EXPORT_TOKEN_PURPOSE,
        "sub": str(user_id),
        "task_id": str(task_id),
        "jti": jti,
        "fmt": export_format,
        "findings": list(selected_findings),
        "file_name": file_name,
        "gen_at": generated_at.astimezone(timezone.utc).isoformat(),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return token, jti


def verify_export_token(token: str, *, expected_user_id: str, expected_task_id: str) -> dict[str, Any]:
    try:
        decoded = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
    except jwt.ExpiredSignatureError as exc:
        raise ValueError("Export confirmation token has expired. Please generate the report again.") from exc
    except jwt.InvalidTokenError as exc:
        raise ValueError("Invalid export confirmation token.") from exc

    if decoded.get("purpose") != EXPORT_TOKEN_PURPOSE:
        raise ValueError("Invalid token purpose for report export confirmation.")
    if str(decoded.get("sub")) != str(expected_user_id):
        raise ValueError("Export token does not match authenticated user.")
    if str(decoded.get("task_id")) != str(expected_task_id):
        raise ValueError("Export token does not belong to this research session.")
    return decoded


REQUIRED_AGENT_LABELS: tuple[tuple[str, str], ...] = (
    ("fundamental", "Fundamental Analysis"),
    ("technical", "Technical Analysis"),
    ("news", "News & Sentiment"),
    ("risk", "Risk Assessment"),
)

_STATUS_REASON_MAP: dict[str, str] = {
    "not_requested": "Not Started",
    "pending": "Pending",
    "running": "Running",
    "in_progress": "Running",
    "processing": "Running",
    "failed": "Failed",
    "cancelled": "Cancelled",
    "unavailable": "Unavailable",
}


def _is_valid_agent_report(agent_type: str, rc: Any) -> tuple[bool, str | None]:
    """Verify stored JSON belongs cleanly to a completed agent run with usable fields."""
    if not isinstance(rc, dict) or not rc:
        return False, "Missing or empty output"
    if rc.get("error"):
        return False, f"Error output: {rc.get('error')}"
    if agent_type == "fundamental":
        has_fin = any(
            isinstance(rc.get(k), dict) and len(rc.get(k) or {}) > 0
            for k in ("profitability_analysis", "revenue_and_earnings", "debt_and_financial_stability", "company_overview")
        )
        if not has_fin:
            return False, "Incomplete financial statement output"
        return True, None
    if agent_type == "technical":
        has_meta = isinstance(rc.get("meta"), dict) and len(rc.get("meta") or {}) > 0
        has_core = (isinstance(rc.get("technical_signals"), dict) and len(rc.get("technical_signals") or {}) > 0) or bool(rc.get("historical_series"))
        if not (has_meta and has_core):
            return False, "Incomplete technical indicator output"
        return True, None
    if agent_type == "news":
        has_ov = isinstance(rc.get("sentiment_overview"), dict) and len(rc.get("sentiment_overview") or {}) > 0
        has_meta = isinstance(rc.get("meta"), dict) and len(rc.get("meta") or {}) > 0
        if not (has_ov and has_meta):
            return False, "Incomplete news and sentiment output"
        return True, None
    if agent_type == "risk":
        r_ov = rc.get("overall_risk_assessment")
        if not isinstance(r_ov, dict) or (r_ov.get("normalized_risk_score") is None and not r_ov.get("category")):
            return False, "Incomplete risk assessment output"
        return True, None
    return True, None


def validate_module8_prerequisites(
    task: ResearchTask,
    executions: list[ResearchAgentExecution],
) -> tuple[bool, list[dict[str, str]]]:
    """Enforce that all 4 analyses for THIS session completed with valid stored results."""
    same_session = [ex for ex in (executions or []) if getattr(ex, "task_id", None) == task.id]
    by_type = {ex.agent_type: ex for ex in same_session}
    incomplete: list[dict[str, str]] = []

    task_st = str(getattr(task, "status", "") or "").lower()
    if task_st in {"failed", "cancelled"} and not same_session:
        for ag, label in REQUIRED_AGENT_LABELS:
            incomplete.append({"agent": ag, "label": label, "status": _STATUS_REASON_MAP.get(task_st, task_st.title()), "reason": f"Session is {task_st}"})
        return False, incomplete

    for ag, label in REQUIRED_AGENT_LABELS:
        rec = by_type.get(ag)
        if rec is None:
            incomplete.append({"agent": ag, "label": label, "status": "Not Started", "reason": "Analysis has not been executed"})
            continue
        st = str(rec.status or "not_requested").lower()
        if st != "completed":
            human_st = _STATUS_REASON_MAP.get(st, st.replace("_", " ").title())
            reason = rec.error_message or f"Status is {human_st}"
            incomplete.append({"agent": ag, "label": label, "status": human_st, "reason": str(reason)})
            continue
        ok, invalid_reason = _is_valid_agent_report(ag, rec.report_content)
        if not ok:
            incomplete.append({"agent": ag, "label": label, "status": "Incomplete Output", "reason": invalid_reason or "Missing or invalid stored data"})

    return len(incomplete) == 0, incomplete


def extract_session_reports(
    task: ResearchTask,
    executions: list[ResearchAgentExecution],
    legacy_report: ResearchReport | None = None,
) -> tuple[dict[str, dict[str, Any] | None], dict[str, dict[str, Any]]]:
    """Read persisted agent outputs exclusively from this exact session's DB rows."""
    by_type = {ex.agent_type: ex for ex in (executions or []) if getattr(ex, "task_id", None) == task.id}
    reports: dict[str, dict[str, Any] | None] = {
        "fundamental": None,
        "technical": None,
        "news": None,
        "risk": None,
    }
    statuses: dict[str, dict[str, Any]] = {}

    for ag in ("fundamental", "technical", "news", "risk"):
        rec = by_type.get(ag)
        if rec is not None:
            is_ok = rec.status == "completed" and isinstance(rec.report_content, dict)
            rep_data = rec.report_content if is_ok else None
            if is_ok and ag == "news":
                rep_data = normalize_news_report_sentiment(rep_data)
            reports[ag] = rep_data
            statuses[ag] = {
                "status": rec.status,
                "started_at": rec.started_at.isoformat() if rec.started_at else None,
                "completed_at": rec.completed_at.isoformat() if rec.completed_at else None,
                "error_message": rec.error_message,
                "available": bool(is_ok),
            }
        elif ag == "fundamental" and legacy_report is not None and isinstance(legacy_report.report_content, dict):
            ok = task.status != "failed"
            reports["fundamental"] = legacy_report.report_content if ok else None
            statuses["fundamental"] = {
                "status": task.status,
                "started_at": task.created_at.isoformat() if task.created_at else None,
                "completed_at": task.completed_at.isoformat() if task.completed_at else None,
                "error_message": legacy_report.report_content.get("error") if not ok else None,
                "available": ok,
            }
        else:
            statuses[ag] = {
                "status": "not_requested",
                "started_at": None,
                "completed_at": None,
                "error_message": None,
                "available": False,
            }

    return reports, statuses


# =====================================================================
# Synthesis Engine (Official 7 Sections + Two-Paragraph Summary)
# =====================================================================

def _build_two_paragraph_executive_summary(
    *,
    company_label: str,
    task: ResearchTask,
    reports: dict[str, dict[str, Any] | None],
    statuses: dict[str, dict[str, Any]],
    overview_data: dict[str, Any],
) -> tuple[str, str]:
    currency = overview_data.get("currency") or ""
    f_rep = reports.get("fundamental")
    t_rep = reports.get("technical")
    n_rep = reports.get("news")
    r_rep = reports.get("risk")

    # Paragraph 1: Business context + Fundamental position + Technical condition & Forecast
    p1_parts: list[str] = []
    sector = overview_data.get("sector")
    industry = overview_data.get("industry")
    biz_bits = [x for x in (industry, sector) if x and str(x).lower() not in {"unavailable", "n/a", "none"}]
    if biz_bits:
        p1_parts.append(f"{company_label} operates within the {' / '.join(biz_bits)} industry.")

    if f_rep:
        f_ov = f_rep.get("overall_fundamental_assessment") or {}
        prof = (f_rep.get("profitability_analysis") or {}).get("latest_metrics") or {}
        stab = (f_rep.get("debt_and_financial_stability") or {}).get("latest_metrics") or {}
        f_rev = f_rep.get("revenue_and_earnings") or {}
        f_rev_table = f_rev.get("table") or []
        latest_rev_row = f_rev_table[-1] if f_rev_table else {}
        rev_yoy = f_rev.get("revenue_growth_percent") or f_rev.get("yoy_revenue_growth_percent") or latest_rev_row.get("revenue_yoy_growth_percent")
        f_meta = f_rep.get("meta") or {}
        health = f_ov.get("financial_health_status") or "Assessed"
        verdict = f_ov.get("verdict") or "Completed"
        npm = prof.get("net_profit_margin_percent")
        roe = prof.get("roe_percent")
        de = stab.get("debt_to_equity_ratio")
        cr = stab.get("current_ratio")
        growth_note = f", and annual revenue growth of {_fmt_num(rev_yoy, 2, '%')}" if rev_yoy is not None else ""
        nuance_bits: list[str] = []
        try:
            if cr is not None and float(cr) < 1.2:
                nuance_bits.append(f"with limited short-term liquidity headroom (current ratio {_fmt_num(cr, 2)})")
            if roe is not None and float(roe) >= 60.0:
                nuance_bits.append("and ROE amplified by capital structure")
        except (TypeError, ValueError):
            pass
        nuance_str = f" ({', '.join(nuance_bits)})" if nuance_bits else ""
        p1_parts.append(
            f"Fundamental analysis ({f_meta.get('reporting_basis', task.reporting_basis)} basis, FY {f_meta.get('latest_period_label') or f_meta.get('latest_financial_year') or 'N/A'}) "
            f"assesses financial health as {health} ({verdict}), supported by a net profit margin of {_fmt_num(npm, 2, '%')}, "
            f"return on equity of {_fmt_num(roe, 2, '%')}, current ratio of {_fmt_num(cr, 2)}, debt-to-equity ratio of {_fmt_num(de, 2)}{growth_note}{nuance_str}."
        )
    else:
        p1_parts.append(f"Fundamental financial statement analysis is unavailable for {company_label} (status: {statuses['fundamental']['status']}).")

    if t_rep:
        sig = t_rep.get("technical_signals") or {}
        fc = t_rep.get("forecast") or {}
        t_meta = t_rep.get("meta") or {}
        trend = sig.get("overall_trend") or "Unavailable"
        rsi_cond = sig.get("rsi_condition") or "Unavailable"
        macd_cond = sig.get("macd_signal") or ""
        px = t_meta.get("latest_actual_price")
        px_dt = _fmt_date(t_meta.get("latest_trading_date"))
        fc_end_px = fc.get("expected_end_price") if fc.get("expected_end_price") is not None else fc.get("final_predicted_price")
        fc_dir = fc.get("expected_direction") or fc.get("forecast_outlook") or "Unavailable"
        fc_ret = fc.get("expected_total_return_percent") if fc.get("expected_total_return_percent") is not None else fc.get("expected_total_change_percent")
        fc_str = ""
        if fc.get("status") == "ready":
            ret_txt = ""
            if fc_ret is not None:
                try:
                    ret_txt = f", {float(fc_ret):+.2f}%"
                except (TypeError, ValueError):
                    ret_txt = f", {_fmt_num(fc_ret, 2, '%')}"
            fc_str = (
                f" Distinct from that trailing indicator state, the forward {fc.get('horizon')}-trading-day statistical forecast estimates "
                f"{fc_dir} ({_fmt_num(fc_end_px, 2, '', f'{currency} ' if currency else '')}{ret_txt})."
            )
        macd_txt = f"; MACD: {macd_cond}" if macd_cond and str(macd_cond).lower() != "unavailable" else ""
        p1_parts.append(
            f"Over the trailing {task.analysis_period} market window, observed price and moving-average indicators reflect {trend} "
            f"(latest close {_fmt_num(px, 2, '', f'{currency} ' if currency else '')} on {px_dt}; RSI: {rsi_cond}{macd_txt}).{fc_str}"
        )
    else:
        p1_parts.append(f"Technical price analysis is unavailable (status: {statuses['technical']['status']}).")

    # Paragraph 2: News sentiment + Risk rating + Cross-discipline differences + Key limitations
    p2_parts: list[str] = []
    if n_rep:
        nov = n_rep.get("sentiment_overview") or {}
        ov_sent = nov.get("overall_sentiment") or "Unavailable"
        net_s = nov.get("net_sentiment_score")
        cnts = nov.get("counts") or {}
        ret_n = nov.get("retained_article_count") or nov.get("total_items_analyzed") or 0
        evt_n = nov.get("unique_underlying_event_count") or nov.get("unique_event_count") or ret_n
        net_disp = f"{float(net_s):+.2f}" if isinstance(net_s, (int, float)) else "N/A"
        p2_parts.append(
            f"Recent {task.news_lookback_days}-day news and disclosures show {ov_sent} overall sentiment "
            f"(net score {net_disp} across {ret_n} items and {evt_n} unique events: {cnts.get('positive', 0)} positive, {cnts.get('neutral', 0)} neutral, {cnts.get('negative', 0)} negative)."
        )
    else:
        p2_parts.append(f"News and sentiment data are unavailable (status: {statuses['news']['status']}).")

    if r_rep:
        r_ov = r_rep.get("overall_risk_assessment") or {}
        hv = r_rep.get("historical_volatility") or {}
        mdd = r_rep.get("maximum_drawdown") or {}
        cf = r_rep.get("conflicting_findings") or {}
        genuine_news_conflicts = [c for c in ((n_rep or {}).get("conflicts_and_uncertainties") or {}).get("conflicts") or [] if _is_genuine_news_conflict(c)]
        score_s = f"{float(r_ov['normalized_risk_score']):.1f}/100" if r_ov.get("normalized_risk_score") is not None else "N/A"
        r_vol = hv.get("annualized_volatility_percent")
        t_vol_val = ((t_rep or {}).get("volatility") or {}).get("latest_annualized_volatility")
        vol_clause = f"{_fmt_num(r_vol, 2, '%')} full-window annualized volatility"
        if r_vol is not None and t_vol_val is not None and abs(float(r_vol) - float(t_vol_val)) >= 0.05:
            vol_clause += f" (distinct from {_fmt_num(t_vol_val, 2, '%')} trailing 20-day volatility)"
        p2_parts.append(
            f"Overall risk is rated {r_ov.get('category', 'Unavailable')} (composite score {score_s}), reflecting {vol_clause} and a maximum historical drawdown of "
            f"{_fmt_num(mdd.get('maximum_drawdown_percent'), 2, '%')}."
        )
        div_cnt = len(cf.get("conflicts") or [])
        if genuine_news_conflicts:
            p2_parts.append(f"Source verification identified {len(genuine_news_conflicts)} factual discrepancy item(s) alongside {div_cnt} cross-discipline divergence(s) detailed in Conflicting Findings.")
        elif div_cnt > 0:
            p2_parts.append(f"No direct factual contradictions emerged, though {div_cnt} cross-discipline divergence(s) reflect distinct analytical factors and evaluation horizons rather than logical inconsistency.")
        else:
            p2_parts.append("Available directional disciplines align without direct factual contradictions, while separate statistical forecast uncertainty is noted independently.")
    else:
        unavail_areas = [
            {"fundamental": "Fundamental Analysis", "technical": "Technical Analysis", "news": "News & Sentiment", "risk": "Risk Assessment"}[ag]
            for ag, st in statuses.items() if not st["available"]
        ]
        p2_parts.append(
            f"Integrated risk scoring is unavailable (status: {statuses['risk']['status']})."
            + (f" Incomplete areas: {', '.join(unavail_areas)}." if unavail_areas else "")
        )

    lim_notes: list[str] = []
    if n_rep:
        hl = _count_headline_only_items(n_rep)
        n_items_exec = (n_rep.get("official_announcements") or []) + (n_rep.get("news_articles") or [])
        pub_set_exec = {str(it.get("source_name") or it.get("publisher") or "").strip() for it in n_items_exec if str(it.get("source_name") or it.get("publisher") or "").strip()}
        ind_src = max(int((n_rep.get("sentiment_overview") or {}).get("independent_source_count") or 0), len(pub_set_exec))
        if ind_src > 0 or hl > 0:
            lim_notes.append(f"news coverage draws on {ind_src} publisher(s) including {hl} headline-only record(s) without full article text")
    if f_rep and (f_rep.get("peer_comparison") or {}).get("status") == "unavailable":
        lim_notes.append("industry peer benchmarking was unavailable due to unmatched comparable peers")
    if t_rep:
        fc = t_rep.get("forecast") or {}
        fc_eval = fc.get("model_evaluation") or {}
        h_val = fc.get("horizon")
        h_metrics = (fc_eval.get("summary") or {}).get(f"horizon_{h_val}d") if h_val else None
        da = (h_metrics or {}).get("directional_accuracy_percent") if isinstance(h_metrics, dict) else fc_eval.get("directional_accuracy_percent")
        samp_ev = (h_metrics or {}).get("samples") if isinstance(h_metrics, dict) else None
        if da is not None:
            samp_s = f" across {samp_ev} rollouts" if samp_ev else ""
            lim_notes.append(f"{h_val}-day forecast out-of-sample directional accuracy is {_fmt_num(da, 2, '%')}{samp_s}")

    lim_sentence = (
        f"Key constraints include that {'; '.join(lim_notes)}. This executive summary is an AI-generated synthesis of available research findings rather than investment advice."
        if lim_notes
        else "This executive summary is an AI-generated synthesis of available research findings; historical figures and estimates carry uncertainty and do not constitute investment advice."
    )
    p2_parts.append(lim_sentence)

    return " ".join(p1_parts), " ".join(p2_parts)


def build_module8_report_payload(
    task: ResearchTask,
    executions: list[ResearchAgentExecution],
    legacy_report: ResearchReport | None = None,
    selected_findings: list[str] | None = None,
) -> dict[str, Any]:
    """Synthesize structured Module 8 payload strictly from persisted session records."""
    reports, statuses = extract_session_reports(task, executions, legacy_report=legacy_report)
    norm_selected = normalize_selected_findings(selected_findings)
    generated_at_iso = datetime.now(timezone.utc).isoformat()

    f_rep = reports["fundamental"]
    t_rep = reports["technical"]
    n_rep = reports["news"]
    r_rep = reports["risk"]

    f_meta = (f_rep or {}).get("meta") or {}
    f_ov = (f_rep or {}).get("company_overview") or {}
    t_meta = (t_rep or {}).get("meta") or {}
    n_meta = (n_rep or {}).get("meta") or {}
    r_meta = (r_rep or {}).get("meta") or {}

    currency = (
        t_meta.get("currency")
        or r_meta.get("currency")
        or f_ov.get("reporting_currency")
        or f_meta.get("reporting_currency")
        or "N/A"
    )
    latest_price = t_meta.get("latest_actual_price")
    price_date = _fmt_date(t_meta.get("latest_trading_date") or r_meta.get("latest_trading_date"))
    raw_market_ts = _resolve_best_ts(
        t_meta.get("retrieval_timestamp"),
        (r_meta.get("source_timestamps") or {}).get("market_data"),
        n_meta.get("retrieved_at"),
        f_meta.get("generated_at"),
        f_meta.get("retrieved_at"),
        task.completed_at,
        task.created_at,
    )
    price_ts_inline = _fmt_ts(raw_market_ts)
    price_ts_cell = _fmt_ts_cell(raw_market_ts)

    fc_block = (t_rep or {}).get("forecast") or {}
    raw_desc = str(f_ov.get("description") or "").strip()
    desc_sentences = re.split(r"(?<=[.!?])\s+", raw_desc) if raw_desc else []
    concise_desc = " ".join(desc_sentences[:2]).strip() if desc_sentences else ""

    display_exchange = _resolve_display_exchange(
        t_meta.get("exchange") or n_meta.get("exchange"),
        t_meta.get("provider_symbol"),
        task.market,
    )

    f_rev_meta = (f_rep or {}).get("revenue_and_earnings") or {}
    f_rev_tbl_meta = list(f_rev_meta.get("table") or [])
    fund_cov_label = _format_fundamental_coverage(
        f_meta.get("historical_statement_coverage") or f_ov.get("historical_statement_coverage"),
        f_rev_tbl_meta,
        str(f_meta.get("reporting_basis") or task.reporting_basis or "annual"),
    )

    overview = {
        "company_name": task.company_name,
        "ticker": task.ticker,
        "exchange": display_exchange,
        "sector": f_ov.get("sector") or n_meta.get("sector") or "Unavailable",
        "industry": f_ov.get("industry") or "Unavailable",
        "currency": currency,
        "latest_stock_price": _fmt_num(latest_price, 2, "", f"{currency} " if currency and currency != "N/A" else "") if latest_price is not None else "Unavailable",
        "price_date": price_date,
        "price_timestamp": price_ts_inline,
        "price_timestamp_cell": price_ts_cell,
        "company_provider": _humanize_public_text(f_ov.get("financial_data_provider") or f_meta.get("financial_data_provider") or t_meta.get("data_source") or "Yahoo Finance"),
        "description": concise_desc,
        "market_cap_billions": f_ov.get("market_cap_billions"),
        "employee_count": f_ov.get("employee_count"),
        "research_session_id": task.id,
        "research_session_date": _fmt_ts(task.created_at),
        "research_session_date_cell": _fmt_ts_cell(task.created_at),
        "data_retrieval_timestamp": price_ts_inline,
        "data_retrieval_timestamp_cell": price_ts_cell,
        "session_status": task.status,
        "fundamental_analysis_period": fund_cov_label,
        "technical_analysis_period": task.analysis_period,
        "news_lookback_period": f"{task.news_lookback_days or 30} days",
        "forecast_horizon": (
            f"{fc_block.get('horizon')} trading days"
            if isinstance(fc_block, dict) and fc_block.get("horizon")
            else (f"{task.forecast_horizon} trading days" if task.forecast_horizon else "Adaptive (5 or 21 trading days)")
        ),
        "agent_statuses": statuses,
    }

    company_label = f"{task.company_name} ({task.ticker})"
    exec_p1, exec_p2 = _build_two_paragraph_executive_summary(
        company_label=company_label,
        task=task,
        reports=reports,
        statuses=statuses,
        overview_data=overview,
    )

    # Fundamental Analysis (No Historical Annual Performance table)
    if f_rep:
        f_prof = (f_rep.get("profitability_analysis") or {}).get("latest_metrics") or {}
        f_stab = (f_rep.get("debt_and_financial_stability") or {}).get("latest_metrics") or {}
        f_rev = f_rep.get("revenue_and_earnings") or {}
        f_ml = f_rep.get("ml_financial_health_classification") or {}
        f_assess = f_rep.get("overall_fundamental_assessment") or {}
        f_peer = f_rep.get("peer_comparison") or {}
        f_audit = (f_rep.get("data_quality_audit") or {}).get("company_level") or {}
        rev_table = list((f_rev.get("table") or []))
        latest_rev_row = rev_table[-1] if rev_table else {}
        rev_growth = (
            f_rev.get("revenue_growth_percent")
            if f_rev.get("revenue_growth_percent") is not None
            else (
                f_rev.get("yoy_revenue_growth_percent")
                if f_rev.get("yoy_revenue_growth_percent") is not None
                else latest_rev_row.get("revenue_yoy_growth_percent")
            )
        )
        stmt_currency = _resolve_statement_currency(f_rev, f_prof, f_ov, f_meta, currency)
        statement_unit = str(f_rev.get("unit") or f_ov.get("reporting_unit") or "")
        if not statement_unit and f_stab.get("operating_cash_flow") is not None and abs(float(f_stab["operating_cash_flow"])) < 1e8:
            statement_unit = f"{stmt_currency} Millions"

        f_ret_raw = _resolve_best_ts(
            f_meta.get("retrieved_at"),
            f_meta.get("generated_at"),
            statuses["fundamental"]["completed_at"],
            f_ov.get("retrieved_at"),
        )
        miss_core, miss_opt, opt_fields, miss_meta_cnt, meta_fields, audit_sum_txt = _classify_missing_audit_fields(f_audit)
        if miss_core == 0 and "inconsistencies detected" in str(f_audit.get("quality_rating") or "").lower():
            qual_rating_txt = "Core Statements Complete (Supplementary Fields Missing)"
        else:
            qual_rating_txt = f_audit.get("quality_rating") or "Assessed"

        f_roi_def = str((f_rep.get("profitability_analysis") or {}).get("roi_definition") or "").strip()
        raw_roi_val = f_prof.get("roi_percent")
        raw_roa_val = f_prof.get("roa_percent")
        if not f_roi_def and raw_roi_val is not None and raw_roa_val is not None:
            try:
                if abs(float(raw_roi_val) - float(raw_roa_val)) < 1e-3:
                    raw_roi_val = None
            except (TypeError, ValueError):
                pass
        curr_mismatch_note = (
            f"Statements reported in {stmt_currency} Millions while shares trade in {currency}."
            if stmt_currency != currency and currency not in {"", "N/A"} and stmt_currency not in {"", "N/A"}
            else ""
        )

        fundamental_sec = {
            "available": True,
            "status_note": f"Completed ({f_meta.get('financial_data_provider') or 'Yahoo Finance'})",
            "financial_health_classification": f_assess.get("financial_health_status") or "Unavailable",
            "overall_verdict": f_assess.get("verdict") or "Unavailable",
            "synopsis": _humanize_public_text(f_assess.get("synopsis") or "Unavailable"),
            "reporting_basis": f_meta.get("reporting_basis") or task.reporting_basis,
            "latest_period": str(f_meta.get("latest_period_label") or f_meta.get("latest_financial_year") or f_ov.get("latest_period_label") or "Unavailable"),
            "period_end_date": _fmt_date(f_meta.get("latest_period_end_date") or f_ov.get("latest_period_end_date")),
            "historical_coverage": fund_cov_label,
            "provider": _humanize_public_text(f_meta.get("financial_data_provider") or f_ov.get("financial_data_provider") or f_meta.get("dataset_source") or "Yahoo Finance"),
            "retrieved_at_ist": _fmt_ts(f_ret_raw),
            "statement_unit": statement_unit or f"{stmt_currency} Millions",
            "currency_mismatch_note": curr_mismatch_note,
            "revenue_trend": f_rev.get("trend") or "Unavailable",
            "revenue_growth_percent": rev_growth,
            "gross_profit_margin_percent": f_prof.get("gross_profit_margin_percent"),
            "net_profit_margin_percent": f_prof.get("net_profit_margin_percent"),
            "roe_percent": f_prof.get("roe_percent"),
            "roa_percent": raw_roa_val,
            "roi_percent": raw_roi_val,
            "roi_label": _capital_return_label({"roi_definition": f_roi_def, "roi_percent": raw_roi_val}),
            "roi_definition": f_roi_def,
            "current_ratio": f_stab.get("current_ratio"),
            "debt_to_equity_ratio": f_stab.get("debt_to_equity_ratio"),
            "operating_cash_flow": f_stab.get("operating_cash_flow"),
            "financing_cash_flow": f_stab.get("financing_cash_flow"),
            "shareholder_equity": f_stab.get("shareholder_equity"),
            "currency": stmt_currency,
            "peer_comparison": {
                "status": f_peer.get("status") or "unavailable",
                "peers": list(f_peer.get("peers") or []),
                "note": _sanitize_peer_text(f_peer.get("commentary") or f_peer.get("limitation"), task.ticker),
            },
            "missing_core_count": miss_core,
            "missing_optional_count": miss_opt,
            "missing_optional_fields": opt_fields,
            "missing_meta_count": miss_meta_cnt,
            "missing_meta_fields": meta_fields,
            "audit_summary": audit_sum_txt,
            "quality_rating": qual_rating_txt,
        }
        fundamental_sec["health_justification"] = _build_financial_health_justification(fundamental_sec, task.company_name)
    else:
        fundamental_sec = {
            "available": False,
            "status_note": f"Fundamental financial analysis is unavailable in the stored research data (status: {statuses['fundamental']['status']}).",
        }

    # Technical Analysis
    if t_rep:
        t_sig = t_rep.get("technical_signals") or {}
        t_plain = t_sig.get("plain_language") or {}
        t_ind = t_rep.get("latest_indicators") or t_rep.get("indicators") or {}
        t_vol = t_rep.get("volatility") or {}
        t_fc = t_rep.get("forecast") or {}
        t_eval = t_fc.get("model_evaluation") or {}
        t_series = t_rep.get("historical_series") or t_rep.get("price_history") or []
        last_pt = t_series[-1] if t_series else {}
        t_preds = t_fc.get("daily_predictions") or t_fc.get("points") or []
        last_pred = t_preds[-1] if t_preds else {}

        horizon_days = t_fc.get("horizon")
        eval_summary = t_eval.get("summary") or {}
        h_eval = eval_summary.get(f"horizon_{horizon_days}d") if horizon_days else None
        da_pct = (h_eval or {}).get("directional_accuracy_percent") if isinstance(h_eval, dict) else None
        if da_pct is None:
            da_pct = t_eval.get("directional_accuracy_percent")
        mape_pct = (h_eval or {}).get("mape_percent") if isinstance(h_eval, dict) else None
        if mape_pct is None:
            mape_pct = t_eval.get("mape_percent")
        rmse_pct = (h_eval or {}).get("rmse_percent") if isinstance(h_eval, dict) else None
        eval_samples = (h_eval or {}).get("samples") if isinstance(h_eval, dict) else None

        macd_val = t_ind.get("macd") if t_ind.get("macd") is not None else (last_pt.get("macd_line") if last_pt.get("macd_line") is not None else last_pt.get("macd"))
        macd_sig_val = t_ind.get("macd_signal") if t_ind.get("macd_signal") is not None else last_pt.get("macd_signal")
        macd_hist_val = t_ind.get("macd_histogram") if t_ind.get("macd_histogram") is not None else last_pt.get("macd_histogram")

        pred_price = t_fc.get("expected_end_price") if t_fc.get("expected_end_price") is not None else (t_fc.get("final_predicted_price") if t_fc.get("final_predicted_price") is not None else last_pred.get("predicted_price"))
        move_pct = t_fc.get("expected_total_return_percent") if t_fc.get("expected_total_return_percent") is not None else (t_fc.get("expected_total_change_percent") if t_fc.get("expected_total_change_percent") is not None else last_pred.get("cumulative_change_percent"))
        target_dt = _fmt_date(t_fc.get("forecast_end_date") or t_fc.get("final_predicted_date") or last_pred.get("date"))

        risk_full_vol = ((r_rep or {}).get("historical_volatility") or {}).get("annualized_volatility_percent")
        tech_20d_vol = t_vol.get("latest_annualized_volatility") or t_vol.get("annualized_volatility_percent") or last_pt.get("volatility_20_annualized")
        vol_reconciliation = ""
        if tech_20d_vol is not None and risk_full_vol is not None and abs(float(tech_20d_vol) - float(risk_full_vol)) >= 0.05:
            vol_reconciliation = (
                f"Volatility measurement note: Technical Analysis reports trailing 20-trading-day annualized volatility ({_fmt_num(tech_20d_vol, 2, '%')}), "
                f"capturing short-term session fluctuations for forecast-horizon selection, whereas Risk Assessment reports full-window historical volatility "
                f"({_fmt_num(risk_full_vol, 2, '%')}) across the full {task.analysis_period} return series."
            )

        t_ret_raw = _resolve_best_ts(t_meta.get("retrieval_timestamp"), statuses["technical"]["completed_at"])

        technical_sec = {
            "available": True,
            "status_note": f"Completed ({t_meta.get('provider_symbol') or task.ticker} · {task.analysis_period})",
            "provider": t_meta.get("data_source") or "Yahoo Finance",
            "provider_symbol": t_meta.get("provider_symbol") or task.ticker,
            "analysis_window": task.analysis_period,
            "retrieved_at_ist": _fmt_ts(t_ret_raw),
            "current_trend": t_sig.get("overall_trend") or "Unavailable",
            "trend_direction": t_sig.get("trend_direction") or "",
            "trend_explanation": _humanize_public_text(t_sig.get("trend_explanation") or t_plain.get("summary") or t_sig.get("explanation") or "Unavailable"),
            "latest_price": t_meta.get("latest_actual_price"),
            "latest_trading_date": _fmt_date(t_meta.get("latest_trading_date")),
            "currency": t_meta.get("currency") or currency,
            "sessions_analyzed": len(t_series),
            "sma_20": t_ind.get("sma_20") if t_ind.get("sma_20") is not None else last_pt.get("sma_20"),
            "sma_50": t_ind.get("sma_50") if t_ind.get("sma_50") is not None else last_pt.get("sma_50"),
            "sma_200": t_ind.get("sma_200") if t_ind.get("sma_200") is not None else last_pt.get("sma_200"),
            "ema_12": t_ind.get("ema_12") if t_ind.get("ema_12") is not None else last_pt.get("ema_12"),
            "ema_26": t_ind.get("ema_26") if t_ind.get("ema_26") is not None else last_pt.get("ema_26"),
            "rsi_14": t_ind.get("rsi_14") if t_ind.get("rsi_14") is not None else last_pt.get("rsi_14"),
            "rsi_condition": t_sig.get("rsi_condition") or "Unavailable",
            "macd": macd_val,
            "macd_signal": macd_sig_val,
            "macd_histogram": macd_hist_val,
            "bollinger_bands": _humanize_public_text(t_rep.get("bollinger_bands") or "Unavailable"),
            "support_resistance": _humanize_public_text(t_rep.get("support_and_resistance") or t_rep.get("support_resistance") or "Unavailable"),
            "latest_volume": last_pt.get("volume"),
            "annualized_volatility_percent": tech_20d_vol,
            "volatility_regime": t_vol.get("classification") or t_vol.get("regime") or "Unavailable",
            "volatility_reconciliation_note": vol_reconciliation,
            "plain_explanations": {
                "moving_averages": t_plain.get("moving_average_trend") or t_plain.get("sma") or "",
                "momentum": t_plain.get("momentum") or t_plain.get("ema") or "",
                "rsi": t_plain.get("overbought_oversold") or t_plain.get("rsi") or "",
                "macd": t_plain.get("macd_signal") or "",
                "volatility": t_plain.get("volatility") or "",
            },
            "forecast_status": t_fc.get("status") or "unavailable",
            "forecast_horizon": horizon_days,
            "predicted_price": pred_price,
            "expected_move_percent": move_pct,
            "forecast_target_date": target_dt,
            "forecast_direction": t_fc.get("expected_direction") or t_fc.get("forecast_outlook") or "Unavailable",
            "forecast_plain_summary": _humanize_public_text(t_fc.get("plain_summary") or ""),
            "directional_accuracy_percent": da_pct,
            "mape_percent": mape_pct,
            "rmse_percent": rmse_pct,
            "eval_samples": eval_samples,
            "directional_reliability_note": _build_forecast_reliability_note(horizon_days, da_pct, mape_pct, rmse_pct, eval_samples),
        }
    else:
        technical_sec = {
            "available": False,
            "status_note": f"Technical price analysis is unavailable in the stored research data (status: {statuses['technical']['status']}).",
        }

    # News & Sentiment Summary (Curated significant non-duplicate items; preserve headline-only limitation)
    if n_rep:
        n_ov = n_rep.get("sentiment_overview") or {}
        n_off = list(n_rep.get("official_announcements") or [])
        n_news = list(n_rep.get("news_articles") or [])
        n_all = n_off + n_news
        curated_off, curated_news = _curate_significant_news(n_off, n_news, max_official=6, max_news=6)
        n_ret_raw = _resolve_best_ts(n_meta.get("retrieved_at"), statuses["news"]["completed_at"])

        raw_publishers = {
            str(it.get("source_name") or it.get("publisher") or "").strip()
            for it in n_all
            if str(it.get("source_name") or it.get("publisher") or "").strip()
        }
        pub_count = max(int(n_ov.get("independent_source_count") or 0), len(raw_publishers))

        diag_list = [d for d in (n_meta.get("source_diagnostics") or []) if isinstance(d, dict)]
        feeds_searched = len(diag_list)
        feeds_returned = sum(1 for d in diag_list if int(d.get("raw_retrieved_count") or 0) > 0)
        feeds_retained = sum(1 for d in diag_list if int(d.get("retained_count") or 0) > 0)
        if feeds_searched > 0:
            source_cov_summary = (
                f"{feeds_searched} feeds queried ({feeds_returned} returned items, {feeds_retained} contributed retained articles) · "
                f"{pub_count} unique publisher(s) represented · {len(n_off)} official disclosure(s)"
            )
        else:
            source_cov_summary = f"{pub_count} unique publisher(s) represented · {len(n_off)} official disclosure(s)"

        off_eb = dict(n_ov.get("official_evidence_breakdown") or {})
        if not off_eb and n_off:
            off_eb = {"complete_text": 0, "summary_or_metadata_only": 0, "headline_only": 0, "total": len(n_off)}
            for it in n_off:
                el = str(it.get("evidence_level") or it.get("evidence_label") or "").lower()
                if "complete" in el or "full" in el:
                    off_eb["complete_text"] += 1
                elif "summary" in el or "metadata" in el or "excerpt" in el or "snippet" in el:
                    off_eb["summary_or_metadata_only"] += 1
                else:
                    off_eb["headline_only"] += 1

        sec_eb = dict(n_ov.get("secondary_news_evidence_breakdown") or {})
        if not sec_eb and n_news:
            sec_eb = {"full_article": 0, "snippet": 0, "headline_only": 0, "total": len(n_news)}
            for it in n_news:
                el = str(it.get("evidence_level") or it.get("evidence_label") or "").lower()
                if "full" in el or "complete" in el:
                    sec_eb["full_article"] += 1
                elif "snippet" in el or "partial" in el:
                    sec_eb["snippet"] += 1
                else:
                    sec_eb["headline_only"] += 1

        uncertain_hl_count = 0
        for it in n_all:
            _, is_uncertain = _format_item_tone_and_evidence(it)
            if is_uncertain:
                uncertain_hl_count += 1

        def _fmt_news_item(it: dict[str, Any]) -> dict[str, Any]:
            copied = dict(it)
            raw_pub = it.get("published_at") or it.get("published_display")
            copied["published_ist"] = _fmt_ts(raw_pub) if raw_pub else "Date unavailable"
            copied["published_ist_cell"] = _fmt_ts_cell(raw_pub)
            tone_disp, is_uncertain = _format_item_tone_and_evidence(it)
            copied["tone_evidence_display"] = tone_disp
            copied["is_uncertain_headline"] = is_uncertain
            return copied

        news_sec = {
            "available": True,
            "status_note": f"Completed ({task.news_lookback_days or 30}d lookback)",
            "retrieved_at_ist": _fmt_ts(n_ret_raw),
            "lookback_days": task.news_lookback_days or 30,
            "overall_sentiment": n_ov.get("overall_sentiment") or "Unavailable",
            "net_sentiment_score": n_ov.get("net_sentiment_score"),
            "counts": n_ov.get("counts") or {},
            "percentages": n_ov.get("percentages") or {},
            "retained_items": n_ov.get("retained_article_count") or n_ov.get("total_items_analyzed") or len(n_all),
            "unique_underlying_events": n_ov.get("unique_underlying_event_count") or n_ov.get("unique_event_count") or len(n_all),
            "independent_source_count": pub_count,
            "source_coverage_summary": source_cov_summary,
            "uncertain_headline_count": uncertain_hl_count,
            "financial_news_sentiment": n_ov.get("financial_news_sentiment") or {},
            "corporate_business_sentiment": n_ov.get("corporate_business_sentiment") or {},
            "market_investor_sentiment": n_ov.get("market_investor_sentiment") or {},
            "official_announcement_sentiment": n_ov.get("official_announcement_sentiment") or {},
            "official_evidence_breakdown": off_eb,
            "secondary_news_evidence_breakdown": sec_eb,
            "evidence_breakdown": n_ov.get("evidence_breakdown") or {},
            "significant_official": [_fmt_news_item(it) for it in curated_off],
            "significant_news": [_fmt_news_item(it) for it in curated_news],
            "total_official_count": len(n_off),
            "total_news_count": len(n_news),
        }
    else:
        news_sec = {
            "available": False,
            "status_note": f"News and Sentiment Analysis is unavailable in the stored research data (status: {statuses['news']['status']}).",
        }

    # Risk Assessment
    if r_rep:
        r_ov = r_rep.get("overall_risk_assessment") or {}
        r_hv = r_rep.get("historical_volatility") or {}
        r_mdd = r_rep.get("maximum_drawdown") or {}
        r_fin = r_rep.get("financial_risks") or {}
        r_sec = r_rep.get("sector_and_business_risks") or {}
        r_cf = r_rep.get("conflicting_findings") or {}
        r_scen = r_rep.get("alternative_scenarios") or {}
        r_ts_map = r_meta.get("source_timestamps") or {}
        r_ret_raw = _resolve_best_ts(r_ts_map.get("market_data"), r_meta.get("generated_at"), statuses["risk"]["completed_at"])

        r_vol_pct = r_hv.get("annualized_volatility_percent")
        r_roll20 = r_hv.get("latest_rolling_20d_volatility")
        r_vol_note = _clean_sentence(r_hv.get("explanation") or "")
        if r_vol_pct is not None and r_roll20 is not None and abs(float(r_vol_pct) - float(r_roll20)) >= 0.05:
            r_vol_note = (
                f"{r_vol_note} This full-window baseline differs from Technical Analysis's trailing 20-day volatility ({_fmt_num(r_roll20, 2, '%')}), which captures recent short-term session turbulence."
            ).strip()

        r_pillars_clean: list[dict[str, Any]] = []
        raw_sec_risks = list(r_sec.get("risks") or [])
        only_pseudo_conflict_in_sector = (
            len(raw_sec_risks) == 1
            and "factual conflict group" in str(raw_sec_risks[0].get("title") or "").lower()
            and not any(_is_genuine_news_conflict(c) for c in ((n_rep or {}).get("conflicts_and_uncertainties") or {}).get("conflicts") or [])
        )
        for p in (r_ov.get("components") or []):
            pc = dict(p)
            pc["pillar"] = _humanize_public_text(p.get("pillar") or "")
            p_det = _humanize_public_text(p.get("detail") or "—")
            if "Sector & Business Risk" in pc["pillar"] and only_pseudo_conflict_in_sector:
                p_det = "No verified adverse regulatory, legal, or conflicting-report risks were identified after filtering date-formatting duplicates."
            if "Financial Risk" in pc["pillar"] and fundamental_sec.get("missing_core_count", 0) == 0 and "20 missing" in p_det:
                p_det = "Core financial statements are complete (0 missing); unavailable fields reflect optional per-share metrics and supplementary metadata."
            pc["detail"] = p_det
            r_pillars_clean.append(pc)

        tech_sr_avail = "unavailable" not in str(technical_sec.get("support_resistance") or "unavailable").lower()
        tech_vol_f = None
        risk_vol_f = None
        try:
            if technical_sec.get("available") and technical_sec.get("annualized_volatility_percent") is not None:
                tech_vol_f = float(technical_sec["annualized_volatility_percent"])
        except (TypeError, ValueError):
            pass
        try:
            if r_vol_pct is not None:
                risk_vol_f = float(r_vol_pct)
        except (TypeError, ValueError):
            pass
        all_four_ok = all(statuses[ag]["available"] for ag in ("fundamental", "technical", "news", "risk"))
        r_scen_clean = _sanitize_risk_scenarios(
            r_scen,
            technical_sr_available=tech_sr_avail,
            sector_risks=r_sec,
            tech_vol_pct=tech_vol_f,
            risk_vol_pct=risk_vol_f,
            all_four_completed=all_four_ok,
            missing_core_count=fundamental_sec.get("missing_core_count", 0) if fundamental_sec.get("available") else 0,
        )

        raw_dd_expl = _humanize_public_text(r_mdd.get("explanation") or "")
        # Strip duplicate opening "Maximum Drawdown of ... Jul 2026." sentence (decimal in -39.49% contains '.')
        raw_dd_expl = re.sub(r"^Maximum Drawdown of .*?\b\d{4}\.\s*", "", raw_dd_expl).strip()

        risk_sec = {
            "available": True,
            "status_note": f"Completed ({r_ov.get('category', 'Assessed')})",
            "provider": "Yahoo Finance (Historical Price & Risk Metrics)",
            "retrieved_at_ist": _fmt_ts(r_ret_raw),
            "analysis_window": task.analysis_period,
            "overall_category": r_ov.get("category") or "Unavailable",
            "composite_score": r_ov.get("normalized_risk_score"),
            "data_completeness_percent": r_ov.get("data_completeness_percent"),
            "scoring_rubric": _humanize_public_text(r_ov.get("scoring_rubric") or ""),
            "pillars": r_pillars_clean,
            "annualized_volatility_percent": r_vol_pct,
            "latest_rolling_20d_volatility": r_roll20,
            "volatility_measurement_period": r_hv.get("measurement_period") or "Selected historical analysis window",
            "volatility_classification": r_hv.get("classification") or "Unavailable",
            "volatility_explanation": _humanize_public_text(r_vol_note),
            "maximum_drawdown_percent": r_mdd.get("maximum_drawdown_percent"),
            "peak_date": _fmt_date(r_mdd.get("peak_date")),
            "peak_price": r_mdd.get("peak_price"),
            "trough_date": _fmt_date(r_mdd.get("trough_date")),
            "trough_price": r_mdd.get("trough_price"),
            "drawdown_explanation": raw_dd_expl,
            "currency": r_meta.get("currency") or currency,
            "financial_risks": r_fin,
            "sector_and_business_risks": r_sec,
            "cross_agent_alignment": _humanize_public_text(r_cf.get("alignment_explanation") or r_cf.get("summary") or ""),
            "scenarios": r_scen_clean,
        }
    else:
        risk_sec = {
            "available": False,
            "status_note": f"Risk Assessment is unavailable in the stored research data (status: {statuses['risk']['status']}).",
        }

    # Conflicting Findings (company-focused analytical comparison, zero internal agent names)
    r_conflicts = (r_rep or {}).get("conflicting_findings") or {}
    n_conflicts = (n_rep or {}).get("conflicts_and_uncertainties") or {}
    raw_cross_conflicts = list(r_conflicts.get("conflicts") or [])
    perspective_notes = [_humanize_public_text(p) for p in (r_conflicts.get("perspective_notes") or []) if _humanize_public_text(p)]
    non_dir_excluded = [_humanize_public_text(x) for x in (r_conflicts.get("non_directional_agents_excluded") or []) if _humanize_public_text(x)]
    missing_for_cmp = [
        {"fundamental": "Fundamental Analysis", "technical": "Technical Analysis", "news": "News & Sentiment Analysis"}[ag]
        for ag in ("fundamental", "technical", "news") if not statuses[ag]["available"]
    ]

    direct_contradictions: list[dict[str, Any]] = []
    cross_divergences: list[dict[str, Any]] = []
    for cf in raw_cross_conflicts:
        areas_inv = [_humanize_public_text(a) for a in (cf.get("agents_involved") or [])]
        why_txt = _humanize_public_text(cf.get("why_they_differ") or "Fundamental analysis evaluates financial condition, Technical analysis tracks observed price behaviour, and Statistical forecasting estimates a multi-day horizon; these can diverge without logical contradiction.")
        cross_divergences.append({
            "conflict_title": f"Cross-Discipline Divergence: {' vs '.join(areas_inv)}" if areas_inv else "Cross-Discipline Divergence",
            "category": "Cross-Discipline Divergence",
            "areas_involved": areas_inv,
            "finding_a": _humanize_public_text(cf.get("agent_a_finding") or "Unavailable"),
            "finding_b": _humanize_public_text(cf.get("agent_b_finding") or "Unavailable"),
            "why_they_differ": why_txt,
            "resolution_status": "Scope / Horizon Difference",
            "implications": _humanize_public_text(cf.get("risk_and_uncertainty") or "Interpret analytical signals within their distinct financial, technical, or horizon contexts."),
        })
    seen_news_topics: set[str] = set()
    for scf in (n_conflicts.get("conflicts") or []):
        if not _is_genuine_news_conflict(scf):
            continue
        topic_k = str(scf.get("shared_event_topic") or scf.get("factual_subject") or "").strip().lower()
        if topic_k and topic_k in seen_news_topics:
            continue
        if topic_k:
            seen_news_topics.add(topic_k)
        srcs = scf.get("sources") or []
        direct_contradictions.append({
            "conflict_title": f"Source Discrepancy: {scf.get('factual_subject', 'Reported Claim')}",
            "category": "Source Discrepancy",
            "areas_involved": ["News & Sentiment Source Verification"],
            "finding_a": _humanize_public_text(srcs[0].get("claim") if len(srcs) > 0 else "Source A claim"),
            "finding_b": _humanize_public_text(srcs[1].get("claim") if len(srcs) > 1 else "Source B claim"),
            "why_they_differ": _humanize_public_text(scf.get("explanation") or "Incompatible reported claims across primary and secondary reports."),
            "resolution_status": _humanize_public_text(scf.get("resolution_status") or "Unresolved"),
            "implications": _humanize_public_text(scf.get("unverified_aspect") or "Consult primary corporate filings to verify reported figures."),
        })

    combined_table_rows = direct_contradictions + cross_divergences

    raw_dir_summary = _humanize_public_text(
        r_conflicts.get("alignment_explanation") or r_conflicts.get("summary") or "Directional comparison across evaluated analytical disciplines."
    )
    if not direct_contradictions:
        raw_dir_summary = re.sub(r"\s*with\s+0\s+contradictions\b", "", raw_dir_summary, flags=re.I)
        raw_dir_summary = re.sub(r"^No\s+direct\s+contradictions(?:\s+were)?\s*(?:identified|detected)?\.?\s*", "", raw_dir_summary, flags=re.I).strip()
        if raw_dir_summary.lower().startswith("detected "):
            raw_dir_summary = "Compared across Fundamental Analysis, Technical Analysis, and News & Sentiment: " + raw_dir_summary[0].lower() + raw_dir_summary[1:]
        elif raw_dir_summary.lower().startswith("across "):
            raw_dir_summary = "Evaluated " + raw_dir_summary[0].lower() + raw_dir_summary[1:]
        elif raw_dir_summary and raw_dir_summary[0].islower():
            raw_dir_summary = raw_dir_summary[0].upper() + raw_dir_summary[1:]
    dir_summary_base = raw_dir_summary or "Directional comparison evaluates analytical disciplines with clear directional signals separately from mixed or statistical horizon estimates."
    risk_stance_note = "Fundamental Analysis, Technical Analysis, and News & Sentiment contribute directional evidence where clear signals exist; Risk Assessment evaluates downside and volatility risk rather than acting as a bullish or bearish directional signal."
    dir_summary = (
        dir_summary_base.rstrip(".") + ". " + risk_stance_note
        if "risk assessment" not in dir_summary_base.lower()
        else dir_summary_base
    )
    horizon_note = (
        "Analytical findings span distinct evaluation windows and questions: Fundamental Analysis assesses financial condition from audited statements "
        f"(FY {fundamental_sec.get('latest_period', 'latest') if fundamental_sec.get('available') else 'N/A'}), Technical Analysis evaluates observed "
        f"price momentum over {task.analysis_period}, Statistical Forecasting projects a {overview['forecast_horizon']} trajectory, and News & Sentiment covers {task.news_lookback_days or 30} days."
    )

    if direct_contradictions and cross_divergences:
        summary_lead_txt = f"{len(direct_contradictions)} factual discrepancy item(s) and {len(cross_divergences)} cross-discipline divergence(s) were identified across available findings."
    elif direct_contradictions:
        summary_lead_txt = f"{len(direct_contradictions)} direct source discrepancy item(s) were identified across the compared analytical findings and source records."
    elif cross_divergences:
        summary_lead_txt = (
            f"No direct factual contradictions were identified; {len(cross_divergences)} cross-discipline divergence(s) reflect Fundamental Analysis, "
            "Technical Analysis, and Statistical Forecasting evaluating different financial factors and time horizons."
        )
    else:
        summary_lead_txt = "No direct contradictions were identified among the compared analytical findings across Fundamental Analysis, Technical Analysis, and News & Sentiment."

    conflicting_sec = {
        "has_direct_contradictions": len(direct_contradictions) > 0,
        "has_cross_discipline_divergences": len(cross_divergences) > 0,
        "direct_contradictions": direct_contradictions,
        "divergences": cross_divergences,
        "summary_lead": summary_lead_txt,
        "conflicts": combined_table_rows,
        "analytical_perspectives": perspective_notes,
        "neutral_or_mixed_signals": non_dir_excluded,
        "alignment_summary": dir_summary,
        "horizon_context": horizon_note,
        "missing_evidence_preventing_comparison": (
            [f"{ar} findings were unavailable for cross-discipline comparison." for ar in missing_for_cmp]
            if missing_for_cmp
            else []
        ),
    }

    # Concise, reader-focused Data Limitations and Uncertainty (Always Included)
    limitations_items: list[dict[str, str]] = []
    area_titles = {
        "fundamental": "Fundamental Financial Data",
        "technical": "Technical Market Data",
        "news": "News & Disclosure Coverage",
        "risk": "Risk Assessment",
    }
    for ag in ("fundamental", "technical", "news", "risk"):
        if not statuses[ag]["available"]:
            limitations_items.append({
                "area": f"Unavailable {area_titles[ag]}",
                "detail": f"{area_titles[ag]} could not be completed (status: {statuses[ag]['status']}). Unavailable information is never treated as favorable or adverse evidence for the company.",
            })

    if f_rep and fundamental_sec.get("available"):
        cm = fundamental_sec.get("missing_core_count", 0)
        om = fundamental_sec.get("missing_optional_count", 0)
        mm = fundamental_sec.get("missing_meta_count", 0)
        total_audit_missing = cm + om + mm
        opt_names = ", ".join(fundamental_sec.get("missing_optional_fields") or [])
        meta_names = ", ".join(fundamental_sec.get("missing_meta_fields") or [])
        if total_audit_missing > 0:
            parts_audit: list[str] = [f"{cm} missing core financial statement field(s)"]
            if om > 0:
                parts_audit.append(f"{om} missing supplementary per-share metric(s)" + (f" ({opt_names})" if opt_names else ""))
            if mm > 0:
                parts_audit.append(f"{mm} missing company metadata or macro field(s)" + (f" ({meta_names})" if meta_names else ""))
            limitations_items.append({
                "area": "Statement Audit & Missing Financial Fields",
                "detail": (
                    f"The financial statement audit recorded {total_audit_missing} missing cell(s) across the historical series: "
                    f"{'; '.join(parts_audit)}. Unsupplied provider values limit per-share valuation cross-checks and historical metadata context without constituting positive or negative financial evidence."
                ),
            })
        peer_obj = fundamental_sec.get("peer_comparison") or {}
        if peer_obj.get("status") == "unavailable" or "unavailable" in str(peer_obj.get("note") or "").lower():
            limitations_items.append({
                "area": "Unavailable Peer Comparison",
                "detail": f"Comparable live peer benchmarks could not be matched for {task.ticker} across industry classification, currency, and fiscal period, preventing relative sector valuation.",
            })

    if t_rep:
        missing_ti: list[str] = []
        if "unavailable" in str(technical_sec.get("bollinger_bands", "")).lower():
            missing_ti.append("Bollinger Bands")
        if "unavailable" in str(technical_sec.get("support_resistance", "")).lower():
            missing_ti.append("Support and Resistance levels")
        if missing_ti:
            limitations_items.append({
                "area": "Missing Technical Indicators",
                "detail": f"{' and '.join(missing_ti)} were unavailable in the technical indicator dataset, so volatility envelopes and formal support/resistance bounds are excluded.",
            })
        t_eval = (t_rep.get("forecast") or {}).get("model_evaluation") or {}
        t_lim = t_eval.get("directional_reliability_note") or (t_rep.get("forecast") or {}).get("limitations_note")
        if t_lim or technical_sec.get("directional_reliability_note"):
            limitations_items.append({
                "area": "Forecast Directional Uncertainty",
                "detail": technical_sec.get("directional_reliability_note") or _humanize_public_text(t_lim),
            })

    if n_rep:
        hl_cnt = _count_headline_only_items(n_rep)
        if hl_cnt > 0:
            limitations_items.append({
                "area": "Headline-Only News Evidence",
                "detail": f"{hl_cnt} retained item(s) provided only headlines without full article text, which limits deeper verification of underlying facts.",
            })
        fa_sum = n_meta.get("feed_availability_summary") or {}
        if fa_sum.get("is_partial_coverage"):
            limitations_items.append({
                "area": "Partial News Feed Coverage",
                "detail": f"Some news or disclosure feeds could not be reached during retrieval ({', '.join(fa_sum.get('failed_or_unavailable_sources') or [])}).",
            })

    if r_rep:
        for ulim in (r_rep.get("uncertainty_and_limitations") or []):
            if isinstance(ulim, dict) and ulim.get("detail"):
                area_l = _humanize_public_text(ulim.get("area") or "Risk Measurement Limitation")
                if "cross-discipline" in area_l.lower() or "cross-agent" in area_l.lower() or "boundaries" in area_l.lower():
                    continue
                if "missing, incomplete, or outdated" in area_l.lower():
                    if not (f_rep and fundamental_sec.get("available") and (fundamental_sec.get("missing_core_count", 0) + fundamental_sec.get("missing_optional_count", 0) + fundamental_sec.get("missing_meta_count", 0)) > 0):
                        limitations_items.append({
                            "area": "Missing Data Neutrality",
                            "detail": "Missing or unverified provider data is disclosed transparently and is never treated as positive or negative risk evidence.",
                        })
                    continue
                raw_d = _humanize_public_text(ulim["detail"])
                raw_d = re.sub(r"\)\s+([A-Z])", r"). \1", raw_d)
                limitations_items.append({"area": area_l, "detail": raw_d})

    return {
        "report_meta": {
            "report_title": f"EquityLens Research Report — {task.company_name} ({task.ticker})",
            "research_session_id": task.id,
            "generated_at": _fmt_ts(generated_at_iso),
            "generated_at_cell": _fmt_ts_cell(generated_at_iso),
            "generated_at_iso": generated_at_iso,
            "selected_findings": norm_selected,
            "included_standard_sections": list(ALWAYS_INCLUDED_SECTIONS),
        },
        "company_overview": overview,
        "executive_summary": {
            "classification": "AI-Generated Interpretation",
            "paragraph_1": exec_p1,
            "paragraph_2": exec_p2,
        },
        "fundamental_analysis": fundamental_sec,
        "technical_analysis": technical_sec,
        "news_sentiment": news_sec,
        "risk_assessment": risk_sec,
        "conflicting_findings": conflicting_sec,
        "data_limitations": {
            "always_included": True,
            "limitations": limitations_items,
            "disclaimer": (
                "Informational notice: This report synthesizes stored session findings strictly for research purposes. "
                "Factual Data, Calculated Metrics, and AI-Generated Interpretations are distinguished throughout; none constitute investment advice."
            ),
        },
    }


def build_export_filename(ticker: str, task_id: str, export_format: str) -> str:
    safe_tk = re.sub(r"[^A-Za-z0-9_-]", "_", ticker.upper())
    short_id = re.sub(r"[^A-Za-z0-9]", "", task_id)[:8]
    date_part = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ext = "pdf" if export_format == "pdf" else "md"
    return f"EquityLens_{safe_tk}_{short_id}_{date_part}.{ext}"


# =====================================================================
# Markdown Exporter (Parity with Official Module 8 Sections)
# =====================================================================

def _md_bullet_block(items: list[Any], fallback: str = "None reported.") -> list[str]:
    cleaned = [_clean_sentence(x) for x in (items or []) if _clean_sentence(x)]
    if not cleaned:
        return [f"- {fallback}"]
    return [f"- {c}" for c in cleaned]


def render_markdown_text(payload: dict[str, Any]) -> str:
    """Render concise Markdown matching the official 7-section Module 8 structure with inline sources & IST timestamps."""
    meta = payload["report_meta"]
    selected = set(meta["selected_findings"])
    ov = payload["company_overview"]
    sec_num = 0

    def _next() -> int:
        nonlocal sec_num
        sec_num += 1
        return sec_num

    lines: list[str] = [
        f"# {meta['report_title']}",
        "",
        f"- **Company & Ticker:** {ov['company_name']} ({ov['ticker']}) `[Factual Data]`",
        f"- **Exchange & Currency:** {ov['exchange']} · {ov['currency']} `[Factual Data]`",
        f"- **Data Retrieved (IST):** {ov['data_retrieval_timestamp']} · **Report Generated (IST):** {meta['generated_at']}",
        f"- **Analysis Coverage:** Fundamental {ov['fundamental_analysis_period']} | Technical {ov['technical_analysis_period']} | News {ov['news_lookback_period']} | Forecast {ov['forecast_horizon']}",
        f"- **Classification Legend:** `Factual Data` (provider/source records) · `Calculated Metric` (quantitative formulas) · `AI-Generated Interpretation` (research synthesis)",
        "",
        f"> *{payload['data_limitations']['disclaimer']}*",
        "",
    ]

    if "executive_summary" in selected:
        ex = payload["executive_summary"]
        lines += [
            "## Executive Summary — `[AI-Generated Interpretation]`",
            "",
            ex["paragraph_1"],
            "",
            ex["paragraph_2"],
            "",
        ]

    if "company_overview" in selected:
        n = _next()
        lines += [
            f"## {n}. Company Overview `[Factual Data]`",
            "",
            f"*Source: {ov['company_provider']} · Retrieved: {ov['price_timestamp']}*",
            "",
            "| Field | Value | Field | Value |",
            "|---|---|---|---|",
            f"| Company Name | {ov['company_name']} | Ticker / Exchange | {ov['ticker']} · {ov['exchange']} |",
            f"| Sector | {ov['sector']} | Industry | {ov['industry']} |",
            f"| Latest Stock Price | {ov['latest_stock_price']} | Latest Price Date | {ov['price_date']} |",
            f"| Reporting Currency | {ov['currency']} | Market Capitalization | {_fmt_num(ov.get('market_cap_billions'), 2, 'B', f'{ov['currency']} ') if ov.get('market_cap_billions') is not None else 'Unavailable'} |",
            f"| Employees | {_fmt_num(ov.get('employee_count'), 0) if ov.get('employee_count') is not None else 'Unavailable'} | Retrieval Timestamp | {ov['price_timestamp']} |",
            "",
        ]
        if ov.get("description"):
            lines += [f"**Business Profile:** {ov['description']}", ""]

    if "fundamental_analysis" in selected:
        n = _next()
        fa = payload["fundamental_analysis"]
        lines += [f"## {n}. Fundamental Analysis", ""]
        if not fa["available"]:
            lines += [f"*{fa['status_note']}*", ""]
        else:
            cur = fa.get("currency") or ov["currency"]
            unit_h = fa.get("statement_unit") or ""
            period_end_suffix = f" (Ended {fa['period_end_date']})" if fa.get("period_end_date") and fa["period_end_date"] != "Unavailable" else ""
            curr_note_md = f" · {fa['currency_mismatch_note']}" if fa.get("currency_mismatch_note") else ""
            lines += [
                f"*Source (`Factual Data`): {fa['provider']} · Basis: {fa['reporting_basis']} · Latest Period: FY {fa['latest_period']}{period_end_suffix} · Coverage: {fa['historical_coverage']} · Retrieved: {fa['retrieved_at_ist']}{curr_note_md}*",
                "",
                f"**Financial Health Assessment (`AI-Generated Interpretation`):** {fa['financial_health_classification']} — {fa['overall_verdict']}. {fa['health_justification']}",
                "",
                "| Metric | Value | Type | Financial Meaning |",
                "|---|---|---|---|",
                f"| Revenue Trend | {fa['revenue_trend']} | AI Interpretation | Multi-period directional trajectory across annual statements. |",
                f"| Revenue Growth (YoY) | {_fmt_num(fa['revenue_growth_percent'], 2, '%')} | Calculated Metric | {_ratio_meaning('revenue_growth', fa['revenue_growth_percent'])} |",
                f"| Gross Profit Margin | {_fmt_num(fa['gross_profit_margin_percent'], 2, '%')} | Calculated Metric | {_ratio_meaning('gross_margin', fa['gross_profit_margin_percent'])} |",
                f"| Net Profit Margin | {_fmt_num(fa['net_profit_margin_percent'], 2, '%')} | Calculated Metric | {_ratio_meaning('net_margin', fa['net_profit_margin_percent'])} |",
                f"| Return on Equity (ROE) | {_fmt_num(fa['roe_percent'], 2, '%')} | Calculated Metric | {_ratio_meaning('roe', fa['roe_percent'])} |",
                f"| Return on Assets (ROA) | {_fmt_num(fa['roa_percent'], 2, '%')} | Calculated Metric | {_ratio_meaning('roa', fa['roa_percent'])} |",
                f"| {fa.get('roi_label', 'Return on Long-Term Capital')} | {_fmt_num(fa.get('roi_percent'), 2, '%')} | Calculated Metric | {_ratio_meaning('roi', fa.get('roi_percent'), custom_roi_def=fa.get('roi_definition'))} |",
                f"| Current Ratio | {_fmt_num(fa['current_ratio'], 2)} | Calculated Metric | {_ratio_meaning('current_ratio', fa['current_ratio'])} |",
                f"| Debt-to-Equity Ratio | {_fmt_num(fa['debt_to_equity_ratio'], 2)} | Calculated Metric | {_ratio_meaning('debt_equity', fa['debt_to_equity_ratio'])} |",
                f"| Operating Cash Flow | {_fmt_money(fa['operating_cash_flow'], cur, unit_hint=unit_h)} | Factual Data | {_ratio_meaning('ocf', fa['operating_cash_flow'])} |",
                "",
                f"**Peer Comparison:** {fa['peer_comparison']['note']}",
                "",
                f"**Statement Data Quality:** {fa.get('quality_rating', 'Assessed')} — {fa.get('audit_summary', '')} Missing core fields: {fa.get('missing_core_count', 0)}; supplementary per-share fields unavailable: {fa.get('missing_optional_count', 0)} ({', '.join(fa.get('missing_optional_fields') or []) or 'None'}).",
                "",
            ]

    if "technical_analysis" in selected:
        n = _next()
        ta = payload["technical_analysis"]
        lines += [f"## {n}. Technical Analysis", ""]
        if not ta["available"]:
            lines += [f"*{ta['status_note']}*", ""]
        else:
            cur = ta.get("currency") or ov["currency"]
            pe = ta.get("plain_explanations") or {}
            lines += [
                f"*Source (`Factual Data`): {ta['provider']} ({ta['provider_symbol']}) · Window: {ta['analysis_window']} ({ta['sessions_analyzed']} trading sessions) · Retrieved: {ta['retrieved_at_ist']}*",
                "",
                f"**Observed Market Conditions (`AI-Generated Interpretation`):** {ta['current_trend']} — {ta['trend_explanation']}",
                "",
                "| Indicator / Metric | Value | Classification | Plain-Language Meaning |",
                "|---|---|---|---|",
                f"| Latest Closing Price | {_fmt_num(ta['latest_price'], 2, '', f'{cur} ')} | Factual Data | Latest closing price recorded on {ta['latest_trading_date']}. |",
                f"| Moving Averages (SMA 20 / 50 / 200) | {_fmt_num(ta['sma_20'])} / {_fmt_num(ta['sma_50'])} / {_fmt_num(ta['sma_200'])} | Calculated Metric | {pe.get('moving_averages') or 'Compares short-, medium-, and long-term averages.'} |",
                f"| Exponential Averages (EMA 12 / 26) | {_fmt_num(ta['ema_12'])} / {_fmt_num(ta['ema_26'])} | Calculated Metric | {pe.get('momentum') or 'Tracks short-term buying momentum.'} |",
                f"| RSI (14) | {_fmt_num(ta['rsi_14'])} | Calculated Metric | Condition: {ta['rsi_condition']} — {pe.get('rsi') or 'Measures overbought or oversold momentum.'} |",
                f"| MACD / Signal / Histogram | {_fmt_num(ta['macd'])} / {_fmt_num(ta['macd_signal'])} / {_fmt_num(ta.get('macd_histogram'))} | Calculated Metric | {pe.get('macd') or 'Tracks momentum convergence and signal spread.'} |",
                f"| Trailing 20-Day Volatility | {_fmt_num(ta['annualized_volatility_percent'], 2, '%')} | Calculated Metric | {ta['volatility_regime']} — {pe.get('volatility') or 'Annualized dispersion over trailing 20 trading days.'} |",
                f"| Latest Daily Volume | {_fmt_num(ta.get('latest_volume'), 0)} | Factual Data | Shares traded on the latest available session. |",
                f"| Bollinger Bands | {ta['bollinger_bands']} | Calculated Metric | Not included in the available technical indicator dataset. |",
                f"| Support & Resistance | {ta['support_resistance']} | Calculated Metric | Not included in the available technical indicator dataset. |",
                "",
                "### Statistical Forecast & Model Evaluation",
                "| Forecast Metric | Value | Classification |",
                "|---|---|---|",
                f"| Forecast Horizon & Target Date | {ta['forecast_horizon'] or 'Unavailable'} trading days (Target: {ta['forecast_target_date']}) | Calculated Metric |",
                f"| Projected End Price | {_fmt_num(ta['predicted_price'], 2, '', f'{cur} ')} | AI Interpretation |",
                f"| Expected Return | {_fmt_num(ta['expected_move_percent'], 2, '%')} | Calculated Metric |",
                f"| Forecast Direction | {ta['forecast_direction']} | AI Interpretation |",
                f"| Out-of-Sample Directional Accuracy | {_fmt_num(ta['directional_accuracy_percent'], 2, '%')} | Calculated Metric |",
                f"| Out-of-Sample Error (MAPE / RMSE) | {_fmt_num(ta['mape_percent'], 2, '%')} / {_fmt_num(ta['rmse_percent'], 2, '%')} | Calculated Metric |",
                "",
            ]
            if ta.get("directional_reliability_note"):
                lines.append(f"**Forecast Reliability & Horizon Note:** {ta['directional_reliability_note']} Statistical forecasts reflect multi-day historical patterns and remain distinct from current momentum indicators.")
            if ta.get("volatility_reconciliation_note"):
                lines.append(f"\n**Volatility Measurement Scope:** {ta['volatility_reconciliation_note']}")
            lines.append("")

    if "news_sentiment" in selected:
        n = _next()
        ns = payload["news_sentiment"]
        lines += [f"## {n}. News and Sentiment Summary", ""]
        if not ns["available"]:
            lines += [f"*{ns['status_note']}*", ""]
        else:
            cnts = ns["counts"]
            pcts = ns["percentages"]
            off_eb = ns.get("official_evidence_breakdown") or {}
            sec_eb = ns.get("secondary_news_evidence_breakdown") or {}
            lines += [
                f"*Sources (`Factual Data`): Official Exchange/Company Releases & Secondary News Feeds · Window: {ns['lookback_days']} Days · Retrieved: {ns['retrieved_at_ist']}*",
                "",
                "| Sentiment Metric | Value | Classification |",
                "|---|---|---|",
                f"| Overall Sentiment | {ns['overall_sentiment']} | AI-Generated Interpretation |",
                f"| Net Sentiment Score | {_fmt_num(ns['net_sentiment_score'], 2)} (-1.00 to +1.00 scale) | Calculated Metric |",
                f"| Sentiment Distribution | Positive {cnts.get('positive', 0)} ({_fmt_num(pcts.get('positive'), 1, '%')}) · Neutral {cnts.get('neutral', 0)} ({_fmt_num(pcts.get('neutral'), 1, '%')}) · Negative {cnts.get('negative', 0)} ({_fmt_num(pcts.get('negative'), 1, '%')}) | Calculated Metric |",
                f"| Retained Coverage | {ns['retained_items']} retained item(s) · {ns['unique_underlying_events']} unique events · {ns['independent_source_count']} publisher(s) | Factual Data |",
                f"| Source Feeds vs. Publishers | {ns.get('source_coverage_summary', '')} | Factual Data |",
                f"| Sub-Dimensions | News: {ns['financial_news_sentiment'].get('overall_sentiment', 'N/A')} · Corporate: {ns['corporate_business_sentiment'].get('overall_sentiment', 'N/A')} · Analyst: {ns['market_investor_sentiment'].get('overall_sentiment', 'N/A')} · Official: {ns['official_announcement_sentiment'].get('overall_sentiment', 'N/A')} | Calculated Metric |",
                f"| Evidence Availability | Official (Complete: {off_eb.get('complete_text', 0)}, Summary: {off_eb.get('summary_or_metadata_only', 0)}, Headline Only: {off_eb.get('headline_only', 0)}) · Secondary (Full: {sec_eb.get('full_article', 0)}, Snippet: {sec_eb.get('snippet', 0)}, Headline Only: {sec_eb.get('headline_only', 0)}) | Factual Data |",
                "",
            ]
            hl_note_md = (
                f" Note: {ns['uncertain_headline_count']} headline-only item(s) displayed headline phrasing inconsistent with automated tone and are marked Uncertain due to missing article body text."
                if ns.get("uncertain_headline_count", 0) > 0
                else ""
            )
            lines += [
                f"*Selected significant, non-duplicate company items shown below ({len(ns['significant_official'])} disclosures, {len(ns['significant_news'])} news items from {ns['retained_items']} retained records). Headline-only entries indicate limited context and are not treated as verified full-article evidence.{hl_note_md}*",
                "",
            ]
            combined_sig = ns["significant_official"] + ns["significant_news"]
            if combined_sig:
                lines += [
                    "### Significant Company Announcements, News & Analyst Commentary `[Factual Data]`",
                    "",
                    "| Headline | Source | Published (IST) | Tone / Evidence |",
                    "|---|---|---|---|",
                ]
                for it in combined_sig:
                    url = _safe_url(it.get("source_url"))
                    src_name = it.get("source_name") or "Source"
                    link_str = f"[{src_name}]({url})" if url else src_name
                    ev = it.get("evidence_completeness") or it.get("evidence_label") or "Unavailable"
                    pub_cell = str(it.get("published_ist_cell") or "Date unavailable\nTime unavailable").replace("\n", "<br>")
                    lines.append(
                        f"| {str(it.get('headline') or '').replace('|', '/')} | {link_str} | {pub_cell} | {it.get('tone_evidence_display') or (str(it.get('sentiment') or 'neutral').title() + ' · ' + ev)} |"
                    )
                lines.append("")

    if "risk_assessment" in selected:
        n = _next()
        ra = payload["risk_assessment"]
        lines += [f"## {n}. Risk Assessment", ""]
        if not ra["available"]:
            lines += [f"*{ra['status_note']}*", ""]
        else:
            cur = ra.get("currency") or ov["currency"]
            lines += [
                f"*Source (`Factual Data`): {ra['provider']} · Window: {ra['analysis_window']} · Retrieved: {ra['retrieved_at_ist']}*",
                "",
                f"**Overall Risk Assessment (`AI-Generated Interpretation`):** {ra['overall_category']} (Composite Score: {_fmt_num(ra['composite_score'], 1, '/100')} · Data Completeness: {_fmt_num(ra['data_completeness_percent'], 1, '%')}).",
                "",
                f"**Historical Volatility:** {_fmt_num(ra['annualized_volatility_percent'], 2, '%')} ({ra['volatility_classification']}). {ra.get('volatility_explanation', '')}",
                "",
                f"**Maximum Drawdown:** {_fmt_num(ra['maximum_drawdown_percent'], 2, '%')} from peak {_fmt_num(ra.get('peak_price'), 2, '', f'{cur} ')} ({ra['peak_date']}) to trough {_fmt_num(ra.get('trough_price'), 2, '', f'{cur} ')} ({ra['trough_date']}). {ra.get('drawdown_explanation', '')}",
                "",
                "| Risk Pillar | Status | Score | Rating | Score Rationale |",
                "|---|---|---|---|---|",
            ]
            for p in ra["pillars"]:
                pts_s = f"{p.get('earned_points')}/{p.get('max_points')}" if p.get("status") == "evaluated" else "Unavailable"
                lines.append(f"| {p.get('pillar')} | {str(p.get('status') or '').title()} | {pts_s} | {p.get('rating')} | {str(p.get('detail') or '—').replace('|', '/')} |")
            lines += [
                "",
                "### Conditional Forward Scenarios (`AI-Generated Interpretation`)",
                "*Scenarios outline conditional forward possibilities based on observed data rather than guaranteed price predictions.*",
                "",
            ]
            scen = ra.get("scenarios") or {}
            for key, label in (("positive_scenario", "Positive Scenario"), ("neutral_scenario", "Neutral Scenario"), ("negative_scenario", "Negative Scenario")):
                sc = scen.get(key) or {}
                conds = [_clean_sentence(x) for x in (sc.get("conditions") or []) if _clean_sentence(x)]
                joined = "; ".join(c.rstrip(".") for c in conds) + "." if conds else "Unavailable."
                lines.append(f"**{label}:** {joined}")
                lines.append("")

    if "conflicting_findings" in selected:
        n = _next()
        cf = payload["conflicting_findings"]
        lines += [
            f"## {n}. Conflicting Findings",
            "",
            f"**Comparison Summary (`AI-Generated Interpretation`):** {cf['summary_lead']}",
            "",
            f"**Directional Alignment & Mixed Indicators:** {cf['alignment_summary']}",
        ]
        if cf["neutral_or_mixed_signals"]:
            lines.append(f"\n**Separated Neutral / Mixed Classifications:** {', '.join(cf['neutral_or_mixed_signals'])}. Balanced short-term technical signals reflect indicator dispersion rather than opposing directional business conclusions.")
        lines.append(f"\n**Time-Horizon Differences:** {cf['horizon_context']}")
        if cf["missing_evidence_preventing_comparison"]:
            lines.append(f"\n**Comparison Coverage Gaps:** {' '.join(cf['missing_evidence_preventing_comparison'])}")
        for c in cf["conflicts"]:
            lines += [
                "",
                f"### Conflict: {c['conflict_title']}",
                f"- **Analytical Areas:** {', '.join(c['areas_involved'])}",
                f"- **First Finding:** {c['finding_a']}",
                f"- **Second Finding:** {c['finding_b']}",
                f"- **Why Findings Differ (`AI-Generated Interpretation`):** {c['why_they_differ']}",
                f"- **Resolution Status:** {c['resolution_status']}",
                f"- **Implications:** {c['implications']}",
            ]
        lines.append("")

    # Always included final section: Data Limitations and Uncertainty
    n = _next()
    dl = payload["data_limitations"]
    lines += [f"## {n}. Data Limitations and Uncertainty", ""]
    for lim in dl["limitations"]:
        lines.append(f"**{lim['area']}:** {lim['detail']}")
        lines.append("")

    return "\n".join(lines)


# =====================================================================
# ReportLab Platypus Multi-Page PDF Exporter
# =====================================================================

class _SectionHeaderRule(Flowable):
    """Unified heading Paragraph + full-width EquityLens purple accent rule that stays attached to content."""

    def __init__(self, text_html: str, style: ParagraphStyle, width: float, rule_color: colors.Color):
        super().__init__()
        self.para = Paragraph(text_html, style)
        self.width = width
        self.rule_color = rule_color
        self.keepWithNext = True
        self._p_w = width
        self._p_h = 0.0

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:
        self.width = availWidth
        self._p_w, self._p_h = self.para.wrap(availWidth, availHeight)
        return availWidth, self._p_h + 7

    def draw(self):
        self.para.drawOn(self.canv, 0, 7)
        self.canv.saveState()
        self.canv.setStrokeColor(self.rule_color)
        self.canv.setLineWidth(1.2)
        self.canv.line(0, 2, self.width, 2)
        self.canv.restoreState()


class _NumberedResearchCanvas(pdf_canvas.Canvas):
    """Two-pass canvas rendering clean header, non-overlapping disclaimer footer, and Page X of Y."""

    def __init__(self, *args, header_title: str = "", footer_top: str = "", footer_disclaimer: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._header_title = header_title
        self._footer_top = footer_top
        self._footer_disclaimer = footer_disclaimer

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _fit_text(self, text: str, font_name: str, font_size: float, max_width: float) -> str:
        if stringWidth(text, font_name, font_size) <= max_width:
            return text
        ellipsis = "..."
        trimmed = text
        while trimmed and stringWidth(trimmed + ellipsis, font_name, font_size) > max_width:
            trimmed = trimmed[:-1]
        return (trimmed.rstrip() + ellipsis) if trimmed else ""

    def _draw_chrome(self, total_pages: int):
        w, h = A4
        margin = 18 * mm
        usable_w = w - (2 * margin)
        page_num = self._pageNumber

        self.saveState()
        # Running subtle header on pages 2+ (>= 5.5mm clear above topMargin=20mm)
        if page_num > 1:
            self.setFont("Helvetica-Bold", 8.5)
            self.setFillColor(colors.HexColor("#5B21B6"))
            self.drawString(margin, h - 11.5 * mm, self._fit_text(self._header_title, "Helvetica-Bold", 8.5, usable_w))
            self.setStrokeColor(colors.HexColor("#DDD6FE"))
            self.setLineWidth(0.7)
            self.line(margin, h - 14.5 * mm, w - margin, h - 14.5 * mm)

        # Two-line footer positioned cleanly below bottomMargin=22mm (divider at 16.5mm)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.6)
        self.line(margin, 16.5 * mm, w - margin, 16.5 * mm)
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#334155"))
        page_label = f"Page {page_num} of {total_pages}"
        page_label_w = stringWidth(page_label, "Helvetica-Bold", 8) + 12
        self.drawString(margin, 12 * mm, self._fit_text(self._footer_top, "Helvetica-Bold", 8, usable_w - page_label_w))
        self.drawRightString(w - margin, 12 * mm, page_label)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(margin, 8 * mm, self._fit_text(self._footer_disclaimer, "Helvetica", 8, usable_w))
        self.restoreState()


def render_pdf_bytes(payload: dict[str, Any]) -> bytes:
    """Render a professionally typeset A4 EquityLens research PDF matching official Module 8 sections."""
    buf = io.BytesIO()
    meta = payload["report_meta"]
    ov = payload["company_overview"]
    selected = set(meta["selected_findings"])

    margin = 18 * mm
    usable_w = A4[0] - (2 * margin)  # 174mm exact printable content width
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=18 * mm,
        bottomMargin=20.5 * mm,
        title=meta["report_title"],
        author="EquityLens Multi-Agent Research System",
    )

    c_ink = colors.HexColor("#0F172A")
    c_body = colors.HexColor("#1E293B")
    c_muted = colors.HexColor("#475569")
    c_purple = colors.HexColor("#6D28D9")
    c_purple_deep = colors.HexColor("#4C1D95")
    c_th_bg = colors.HexColor("#EDE9FE")
    c_th_ink = colors.HexColor("#1E1B4B")
    c_lav_bg = colors.HexColor("#F5F3FF")
    c_lav_border = colors.HexColor("#DDD6FE")
    c_zebra = colors.HexColor("#F8FAFC")
    c_grid = colors.HexColor("#CBD5E1")

    base = getSampleStyleSheet()
    s_title = ParagraphStyle("ELTitle", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=c_ink, spaceAfter=4)
    s_company = ParagraphStyle("ELCompany", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=16.5, leading=21, textColor=c_purple, spaceAfter=10)
    s_h2 = ParagraphStyle("ELH2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=15.5, leading=20, textColor=c_th_ink, keepWithNext=True)
    s_h3 = ParagraphStyle("ELH3", parent=base["Heading3"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=c_purple_deep, spaceBefore=8, spaceAfter=3.5, keepWithNext=True)
    s_h3_splittable = ParagraphStyle("ELH3Split", parent=s_h3, keepWithNext=False)
    # Normal body paragraphs: strictly JUSTIFIED alignment with natural left-aligned last line
    s_body = ParagraphStyle("ELBody", parent=base["Normal"], fontName="Helvetica", fontSize=10.5, leading=14.0, alignment=TA_JUSTIFY, textColor=c_body, spaceAfter=5.5)
    s_bullet = ParagraphStyle("ELBullet", parent=s_body, alignment=TA_JUSTIFY, leftIndent=18, bulletIndent=6, firstLineIndent=0, bulletFontName="Helvetica", bulletFontSize=10.5, spaceAfter=3.2)
    s_meta = ParagraphStyle("ELMeta", parent=base["Normal"], fontName="Helvetica", fontSize=9.5, leading=12.5, alignment=TA_LEFT, textColor=c_muted, spaceAfter=5)
    s_tag = ParagraphStyle("ELTag", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=9.5, leading=13.5, alignment=TA_LEFT, textColor=c_purple, spaceAfter=8)
    s_callout = ParagraphStyle("ELCallout", parent=base["Normal"], fontName="Helvetica", fontSize=9.5, leading=14, alignment=TA_JUSTIFY, textColor=c_body)

    s_th = ParagraphStyle("ELTh", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=9.5, leading=12.5, alignment=TA_LEFT, textColor=c_th_ink)
    s_cell = ParagraphStyle("ELCell", parent=base["Normal"], fontName="Helvetica", fontSize=9.5, leading=12.2, alignment=TA_LEFT, textColor=c_body)
    s_cell_b = ParagraphStyle("ELCellB", parent=s_cell, fontName="Helvetica-Bold", textColor=c_ink)

    def _p(text_v: Any, style=s_cell) -> Paragraph:
        return Paragraph(xml_escape(str(text_v if text_v is not None else "—")), style)

    def _lead_p(label: str, body_text: Any, style=s_body) -> Paragraph:
        """Render justified paragraph with bold topic lead-in label only."""
        return Paragraph(f"<b>{xml_escape(label)}:</b> {xml_escape(str(body_text or '').strip())}", style)

    def _bullet_lead_p(label: str, body_text: Any, style=s_bullet) -> Paragraph:
        """Render justified hanging-indent bullet with bold introductory label and wrapped text aligned with first letter."""
        return Paragraph(f"<bullet>&bull;</bullet><b>{xml_escape(label)}:</b> {xml_escape(str(body_text or ''))}", style)

    def _val_p(text_v: Any) -> Paragraph:
        """Strictly left-aligned cell value renderer for consistent table presentation."""
        s = str(text_v if text_v is not None else "Unavailable")
        return _p(s, s_cell)

    def _ts_p(ts_two_line: Any, style=s_cell) -> Paragraph:
        raw = str(ts_two_line or "Date unavailable\nTime unavailable")
        parts = raw.split("\n", 1)
        d_line = xml_escape(parts[0].strip())
        t_line = xml_escape(parts[1].strip()) if len(parts) > 1 else "Time unavailable"
        return Paragraph(f"{d_line}<br/>{t_line}", style)

    def _section_head(title_text: str) -> list[Any]:
        return [
            _SectionHeaderRule(xml_escape(title_text), s_h2, usable_w, c_purple),
            Spacer(1, 7),
        ]

    def _callout_box(title_lbl: str, text_str: str) -> list[Any]:
        box = Table(
            [[Paragraph(f"<b>{xml_escape(title_lbl)}:</b> {xml_escape(text_str)}", s_callout)]],
            colWidths=[usable_w],
        )
        box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), c_lav_bg),
            ("BOX", (0, 0), (-1, -1), 0.75, c_lav_border),
            ("LINEBEFORE", (0, 0), (0, -1), 3, c_purple),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        return [box, Spacer(1, 10)]

    def _link_p(provider_lbl: Any, url: str | None, style=s_cell) -> Paragraph:
        safe_u = _safe_url(url)
        raw_lbl = str(provider_lbl or "Source").strip()
        if raw_lbl.lower().startswith("www."):
            raw_lbl = raw_lbl[4:]
        prov = xml_escape(raw_lbl)
        if safe_u:
            href_esc = xml_escape(safe_u, entities={'"': "&quot;"})
            return Paragraph(f'<link href="{href_esc}"><font color="#5B21B6"><u>{prov}</u></font></link>', style)
        return Paragraph(prov, style)

    def _styled_table(
        rows: list[list[Any]],
        col_widths: list[float],
        *,
        has_header: bool = True,
        header_bg=c_th_bg,
        v_pad: float = 4.6,
        h_pad: float = 7.0,
    ) -> list[Any]:
        # splitByRow=1 + splitInRow=0 keeps rows intact while multi-row tables wrap naturally with repeated headers
        tbl = Table(rows, colWidths=col_widths, repeatRows=1 if has_header else 0, splitByRow=1, splitInRow=0)
        style_cmds = [
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.45, c_grid),
            ("LEFTPADDING", (0, 0), (-1, -1), h_pad),
            ("RIGHTPADDING", (0, 0), (-1, -1), h_pad),
            ("TOPPADDING", (0, 0), (-1, -1), v_pad),
            ("BOTTOMPADDING", (0, 0), (-1, -1), v_pad),
        ]
        if has_header:
            style_cmds += [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), c_th_ink),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("LINEBELOW", (0, 0), (-1, 0), 1.2, c_purple),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_zebra]),
            ]
        else:
            style_cmds.append(("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, c_zebra]))
        tbl.setStyle(TableStyle(style_cmds))
        return [tbl, Spacer(1, 8)]

    def _measure_min_header_block(header_flows: list[Any], tbl: Table, min_rows: int = 2) -> float:
        """Compute exact height needed so heading + intro never strand without at least table header + first rows."""
        total = 12.0
        for fl in header_flows:
            _, fh = fl.wrap(usable_w, 1000)
            total += fh
        sample_count = min(len(tbl._cellvalues), min_rows)
        for r_idx in range(sample_count):
            row_max = 18.0
            for c_idx, cell in enumerate(tbl._cellvalues[r_idx]):
                if hasattr(cell, "wrap") and c_idx < len(tbl._colWidths):
                    _, ch = cell.wrap(max(20.0, tbl._colWidths[c_idx] - 12.0), 1000)
                    row_max = max(row_max, ch + 10.0)
            total += row_max
        return min(total, 360.0)

    story: list[Any] = []
    sec_num = 0

    def _next_num() -> int:
        nonlocal sec_num
        sec_num += 1
        return sec_num

    # ================================================================
    # PAGE 1: Title, Company Context Header, Classification Notice, Two-Paragraph AI Summary
    # ================================================================
    story.append(_p("EquityLens AI-Powered Research Report", s_title))
    story.append(_p(f"{ov['company_name']} ({ov['ticker']})", s_company))

    meta_rows = [
        [_p("Exchange / Currency", s_th), _p(f"{ov['exchange']} · {ov['currency']}"), _p("Data Retrieved (IST)", s_th), _ts_p(ov["data_retrieval_timestamp_cell"])],
        [_p("Analysis Coverage", s_th), _p(f"Fund: {ov['fundamental_analysis_period']} | Tech: {ov['technical_analysis_period']} | News: {ov['news_lookback_period']} | Forecast: {ov['forecast_horizon']}"), _p("Report Generated (IST)", s_th), _ts_p(meta["generated_at_cell"])],
    ]
    story.extend(_styled_table(meta_rows, [usable_w * 0.205, usable_w * 0.325, usable_w * 0.205, usable_w * 0.265], has_header=False, h_pad=5.5))
    story.extend(_callout_box(
        "Information Classification & Scope Notice",
        "Factual Data = records retrieved from financial providers or primary sources  |  "
        "Calculated Metric = values computed through quantitative formulas  |  "
        "AI-Generated Interpretation = model-generated summaries and classifications. "
        + payload["data_limitations"]["disclaimer"],
    ))

    if "executive_summary" in selected:
        ex = payload["executive_summary"]
        story.extend(_section_head("Executive Summary [AI-Generated Interpretation]"))
        story.append(_p("AI-generated synthesis grounded strictly in available research findings; not investment advice.", s_tag))
        story.append(_p(ex["paragraph_1"], s_body))
        story.append(_p(ex["paragraph_2"], s_body))
    elif not selected:
        story.extend(_callout_box(
            "Report Scope",
            "No optional analytical sections were selected for this export. Data Limitations and Uncertainty follows on Page 2.",
        ))

    # Page 1 is a dedicated Executive Summary & Title opening page; Page 2 begins numbered analytical sections
    story.append(PageBreak())

    def _begin_section(title_txt: str, min_block_pt: float = 160.0) -> list[Any]:
        if sec_num > 0:
            story.append(Spacer(1, 10))
            story.append(CondPageBreak(min_block_pt))
        return _section_head(title_txt)

    # ================================================================
    # 1. Company Overview
    # ================================================================
    if "company_overview" in selected:
        n = _next_num()
        ov_head = _begin_section(f"{n}. Company Overview [Factual Data]", 210.0)
        ov_meta = _p(f"Source [Factual Data]: {ov['company_provider']}  |  Retrieved: {ov['price_timestamp']}", s_meta)
        ov_rows = [
            [_p("Field", s_th), _p("Value", s_th), _p("Field", s_th), _p("Value", s_th)],
            [_p("Company Name", s_cell_b), _val_p(ov["company_name"]), _p("Ticker / Exchange", s_cell_b), _val_p(f"{ov['ticker']} · {ov['exchange']}")],
            [_p("Sector", s_cell_b), _val_p(ov["sector"]), _p("Industry", s_cell_b), _val_p(ov["industry"])],
            [_p("Latest Stock Price", s_cell_b), _val_p(ov["latest_stock_price"]), _p("Latest Price Date", s_cell_b), _val_p(ov["price_date"])],
            [_p("Reporting Currency", s_cell_b), _val_p(ov["currency"]), _p("Market Capitalization", s_cell_b), _val_p(_fmt_num(ov.get("market_cap_billions"), 2, "B", f"{ov['currency']} ") if ov.get("market_cap_billions") is not None else "Unavailable")],
            [_p("Employees", s_cell_b), _val_p(_fmt_num(ov.get("employee_count"), 0) if ov.get("employee_count") is not None else "Unavailable"), _p("Retrieved (IST)", s_cell_b), _ts_p(ov["price_timestamp_cell"])],
        ]
        ov_tbl_wrap = _styled_table(ov_rows, [usable_w * 0.21, usable_w * 0.28, usable_w * 0.235, usable_w * 0.275], v_pad=4.0, h_pad=5.0)
        story.append(KeepTogether(ov_head + [ov_meta] + ov_tbl_wrap))
        if ov.get("description"):
            story.append(_lead_p("Business Profile [Factual Data]", ov["description"], s_body))

    # ================================================================
    # 2. Fundamental Analysis
    # ================================================================
    if "fundamental_analysis" in selected:
        n = _next_num()
        fa = payload["fundamental_analysis"]
        fa_head = _begin_section(f"{n}. Fundamental Analysis", 220.0)
        if not fa["available"]:
            story.extend(fa_head)
            story.extend(_callout_box("Information Unavailable", fa["status_note"]))
        else:
            cur = fa.get("currency") or ov["currency"]
            unit_h = fa.get("statement_unit") or ""
            period_end_suffix = f" (Ended {fa['period_end_date']})" if fa.get("period_end_date") and fa["period_end_date"] != "Unavailable" else ""
            curr_note_pdf = f"  |  {fa['currency_mismatch_note']}" if fa.get("currency_mismatch_note") else ""
            fa_meta = _p(
                f"Source [Factual Data]: {fa['provider']}  |  Basis: {fa['reporting_basis']}  |  Latest Period: FY {fa['latest_period']}{period_end_suffix}  |  Coverage: {fa['historical_coverage']}  |  Retrieved: {fa['retrieved_at_ist']}{curr_note_pdf}",
                s_meta,
            )
            fa_assess_p = _lead_p(
                "Financial Health Assessment [AI-Generated Interpretation]",
                f"{fa['financial_health_classification']} — {fa['overall_verdict']}. {fa['health_justification']}",
                s_body,
            )
            f_rows = [
                [_p("Metric", s_th), _p("Value", s_th), _p("Type", s_th), _p("Financial Meaning", s_th)],
                [_p("Revenue Trend", s_cell_b), _val_p(fa["revenue_trend"]), _p("AI Interpretation"), _p("Multi-year trajectory across annual financial statements.")],
                [_p("Revenue Growth (YoY)", s_cell_b), _val_p(_fmt_num(fa["revenue_growth_percent"], 2, "%")), _p("Calculated Metric"), _p(_ratio_meaning("revenue_growth", fa["revenue_growth_percent"]))],
                [_p("Gross Profit Margin", s_cell_b), _val_p(_fmt_num(fa["gross_profit_margin_percent"], 2, "%")), _p("Calculated Metric"), _p(_ratio_meaning("gross_margin", fa["gross_profit_margin_percent"]))],
                [_p("Net Profit Margin", s_cell_b), _val_p(_fmt_num(fa["net_profit_margin_percent"], 2, "%")), _p("Calculated Metric"), _p(_ratio_meaning("net_margin", fa["net_profit_margin_percent"]))],
                [_p("Return on Equity (ROE)", s_cell_b), _val_p(_fmt_num(fa["roe_percent"], 2, "%")), _p("Calculated Metric"), _p(_ratio_meaning("roe", fa["roe_percent"]))],
                [_p("Return on Assets (ROA)", s_cell_b), _val_p(_fmt_num(fa["roa_percent"], 2, "%")), _p("Calculated Metric"), _p(_ratio_meaning("roa", fa["roa_percent"]))],
                [_p(fa.get("roi_label", "Return on Long-Term Capital"), s_cell_b), _val_p(_fmt_num(fa.get("roi_percent"), 2, "%")), _p("Calculated Metric"), _p(_ratio_meaning("roi", fa.get("roi_percent"), custom_roi_def=fa.get("roi_definition")))],
                [_p("Current Ratio", s_cell_b), _val_p(_fmt_num(fa["current_ratio"], 2)), _p("Calculated Metric"), _p(_ratio_meaning("current_ratio", fa["current_ratio"]))],
                [_p("Debt-to-Equity Ratio", s_cell_b), _val_p(_fmt_num(fa["debt_to_equity_ratio"], 2)), _p("Calculated Metric"), _p(_ratio_meaning("debt_equity", fa["debt_to_equity_ratio"]))],
                [_p("Operating Cash Flow", s_cell_b), _val_p(_fmt_money(fa["operating_cash_flow"], cur, unit_hint=unit_h)), _p("Factual Data"), _p(_ratio_meaning("ocf", fa["operating_cash_flow"]))],
            ]
            f_tbl_wrap = _styled_table(f_rows, [usable_w * 0.225, usable_w * 0.215, usable_w * 0.175, usable_w * 0.385], v_pad=3.0, h_pad=5.0)
            min_h = _measure_min_header_block(fa_head + [fa_meta, fa_assess_p], f_tbl_wrap[0], min_rows=3)
            story.append(CondPageBreak(min_h))
            story.extend(fa_head)
            story.append(fa_meta)
            story.append(fa_assess_p)
            story.extend(f_tbl_wrap)

            peer = fa.get("peer_comparison") or {}
            story.append(_lead_p("Peer Comparison [Factual Data]", peer.get("note") or "Comparable live peer financial benchmarks are unavailable.", s_body))
            story.append(_lead_p(
                "Statement Data Quality [Factual Data]",
                f"Audit rating: {fa.get('quality_rating', 'Assessed')}. {fa.get('audit_summary', '')} "
                f"Missing core statement fields: {fa.get('missing_core_count', 0)}; supplementary per-share fields unavailable: {fa.get('missing_optional_count', 0)} "
                f"({', '.join(fa.get('missing_optional_fields') or []) or 'None'}); supplementary metadata/macro fields unavailable: {fa.get('missing_meta_count', 0)} "
                f"({', '.join(fa.get('missing_meta_fields') or []) or 'None'}).",
                s_body,
            ))

    # ================================================================
    # 3. Technical Analysis
    # ================================================================
    if "technical_analysis" in selected:
        n = _next_num()
        ta = payload["technical_analysis"]
        ta_head = _begin_section(f"{n}. Technical Analysis", 220.0)
        if not ta["available"]:
            story.extend(ta_head)
            story.extend(_callout_box("Information Unavailable", ta["status_note"]))
        else:
            cur = ta.get("currency") or ov["currency"]
            pe = ta.get("plain_explanations") or {}
            ta_meta = _p(
                f"Source [Factual Data]: {ta['provider']} ({ta['provider_symbol']})  |  Analysis Window: {ta['analysis_window']} ({ta['sessions_analyzed']} trading sessions)  |  Retrieved: {ta['retrieved_at_ist']}",
                s_meta,
            )
            ta_intro = _lead_p(
                "Observed Market Conditions [AI-Generated Interpretation]",
                f"{ta['current_trend']}. {ta['trend_explanation']} Historical market indicators below remain distinct from the statistical price forecast that follows.",
                s_body,
            )
            t_rows = [
                [_p("Indicator / Metric", s_th), _p("Value", s_th), _p("Type", s_th), _p("Plain-Language Interpretation", s_th)],
                [_p("Latest Closing Price", s_cell_b), _val_p(_fmt_num(ta["latest_price"], 2, "", f"{cur} ")), _p("Factual Data"), _p(f"Most recent actual closing stock price recorded on {ta['latest_trading_date']}.")],
                [_p("SMA 20 / 50 / 200", s_cell_b), _val_p(f"{_fmt_num(ta['sma_20'])} / {_fmt_num(ta['sma_50'])} / {_fmt_num(ta['sma_200'])}"), _p("Calculated Metric"), _p(pe.get("moving_averages") or "Short-, medium-, and long-term simple moving averages.")],
                [_p("EMA 12 / 26", s_cell_b), _val_p(f"{_fmt_num(ta['ema_12'])} / {_fmt_num(ta['ema_26'])}"), _p("Calculated Metric"), _p(pe.get("momentum") or "Exponential moving averages tracking short-term buying momentum.")],
                [_p("RSI (14)", s_cell_b), _val_p(_fmt_num(ta["rsi_14"])), _p("Calculated Metric"), _p(f"Condition: {ta['rsi_condition']} — {pe.get('rsi') or 'Evaluates overbought or oversold momentum.'}")],
                [_p("MACD / Signal / Hist.", s_cell_b), _val_p(f"{_fmt_num(ta['macd'])} / {_fmt_num(ta['macd_signal'])} / {_fmt_num(ta.get('macd_histogram'))}"), _p("Calculated Metric"), _p(pe.get("macd") or "Trend-following momentum convergence and signal line spread.")],
                [_p("Trailing 20d Volatility", s_cell_b), _val_p(_fmt_num(ta["annualized_volatility_percent"], 2, "%")), _p("Calculated Metric"), _p(f"{ta['volatility_regime']} — {pe.get('volatility') or 'Trailing 20-trading-day annualized price dispersion.'}")],
                [_p("Latest Trading Volume", s_cell_b), _val_p(_fmt_num(ta.get("latest_volume"), 0)), _p("Factual Data"), _p("Share turnover volume recorded on the latest trading date.")],
                [_p("Bollinger Bands", s_cell_b), _val_p(ta["bollinger_bands"]), _p("Calculated Metric"), _p("Not included in the available technical indicator dataset.")],
                [_p("Support & Resistance", s_cell_b), _val_p(ta["support_resistance"]), _p("Calculated Metric"), _p("Not included in the available technical indicator dataset.")],
            ]
            t_tbl_wrap = _styled_table(t_rows, [usable_w * 0.215, usable_w * 0.225, usable_w * 0.175, usable_w * 0.385], v_pad=2.5, h_pad=5.0)
            min_t = _measure_min_header_block(ta_head + [ta_meta, ta_intro], t_tbl_wrap[0], min_rows=3)
            story.append(CondPageBreak(min_t))
            story.extend(ta_head)
            story.append(ta_meta)
            story.append(ta_intro)
            story.extend(t_tbl_wrap)

            fc_sub = _p("Statistical Forecast & Model Evaluation", s_h3_splittable)
            fc_rows = [
                [_p("Forecast Attribute", s_th), _p("Value", s_th), _p("Classification", s_th)],
                [_p("Forecast Horizon & Target Date", s_cell_b), _val_p(f"{ta['forecast_horizon'] or 'Unavailable'} trading days (Target: {ta['forecast_target_date']})"), _p("Calculated Metric")],
                [_p("Predicted End Price", s_cell_b), _val_p(_fmt_num(ta["predicted_price"], 2, "", f"{cur} ")), _p("AI Interpretation")],
                [_p("Expected Return", s_cell_b), _val_p(_fmt_num(ta["expected_move_percent"], 2, "%")), _p("Calculated Metric")],
                [_p("Forecast Direction", s_cell_b), _val_p(ta["forecast_direction"]), _p("AI Interpretation")],
                [_p("Out-of-Sample Directional Accuracy", s_cell_b), _val_p(_fmt_num(ta["directional_accuracy_percent"], 2, "%")), _p("Calculated Metric")],
                [_p("Out-of-Sample Error (MAPE / RMSE)", s_cell_b), _val_p(f"{_fmt_num(ta['mape_percent'], 2, '%')} / {_fmt_num(ta['rmse_percent'], 2, '%')}"), _p("Calculated Metric")],
            ]
            fc_tbl_wrap = _styled_table(fc_rows, [usable_w * 0.34, usable_w * 0.45, usable_w * 0.21], v_pad=3.5, h_pad=5.5)
            story.append(KeepTogether([fc_sub] + fc_tbl_wrap))

            if ta.get("directional_reliability_note"):
                story.append(_lead_p(
                    "Forecast Reliability & Horizon Note",
                    f"{ta['directional_reliability_note']} Current momentum indicators and multi-day forecasts represent distinct analytical perspectives.",
                    s_body,
                ))
            if ta.get("volatility_reconciliation_note"):
                story.append(_lead_p("Volatility Measurement Scope", ta["volatility_reconciliation_note"], s_body))

    # ================================================================
    # 4. News and Sentiment Summary (Natural flow + repeated table headers)
    # ================================================================
    if "news_sentiment" in selected:
        n = _next_num()
        ns = payload["news_sentiment"]
        ns_head = _begin_section(f"{n}. News and Sentiment Summary", 210.0)
        if not ns["available"]:
            story.extend(ns_head)
            story.extend(_callout_box("Information Unavailable", ns["status_note"]))
        else:
            cnts = ns["counts"]
            pcts = ns["percentages"]
            off_eb = ns.get("official_evidence_breakdown") or {}
            sec_eb = ns.get("secondary_news_evidence_breakdown") or {}
            ns_meta = _p(
                f"Sources [Factual Data]: Official Company/Exchange Filings & Financial News Feeds  |  Lookback: {ns['lookback_days']} Days  |  Retrieved: {ns['retrieved_at_ist']}",
                s_meta,
            )
            n_rows = [
                [_p("Sentiment Dimension", s_th), _p("Result", s_th), _p("Classification", s_th)],
                [_p("Overall Sentiment", s_cell_b), _val_p(ns["overall_sentiment"]), _p("AI Interpretation")],
                [_p("Net Sentiment Score", s_cell_b), _val_p(f"{_fmt_num(ns['net_sentiment_score'], 2)} (-1.00 to +1.00 scale)"), _p("Calculated Metric")],
                [_p("Sentiment Distribution", s_cell_b), _val_p(f"Positive {cnts.get('positive', 0)} ({_fmt_num(pcts.get('positive'), 1, '%')})  ·  Neutral {cnts.get('neutral', 0)} ({_fmt_num(pcts.get('neutral'), 1, '%')})  ·  Negative {cnts.get('negative', 0)} ({_fmt_num(pcts.get('negative'), 1, '%')})"), _p("Calculated Metric")],
                [_p("Retained Coverage", s_cell_b), _val_p(f"{ns['retained_items']} retained item(s)  ·  {ns['unique_underlying_events']} unique events  ·  {ns['independent_source_count']} publisher(s) ({ns.get('source_coverage_summary', '')})"), _p("Factual Data")],
                [_p("Sub-Dimensions", s_cell_b), _val_p(f"Financial News: {ns['financial_news_sentiment'].get('overall_sentiment', 'N/A')}  |  Corporate: {ns['corporate_business_sentiment'].get('overall_sentiment', 'N/A')}  |  Analyst: {ns['market_investor_sentiment'].get('overall_sentiment', 'N/A')}  |  Official: {ns['official_announcement_sentiment'].get('overall_sentiment', 'N/A')}"), _p("Calculated Metric")],
                [_p("Evidence Text Availability", s_cell_b), _val_p(f"Official — Complete: {off_eb.get('complete_text', 0)}, Summary: {off_eb.get('summary_or_metadata_only', 0)}, Headline Only: {off_eb.get('headline_only', 0)}  |  Secondary — Full: {sec_eb.get('full_article', 0)}, Snippet: {sec_eb.get('snippet', 0)}, Headline Only: {sec_eb.get('headline_only', 0)}"), _p("Factual Data")],
            ]
            n_tbl_wrap = _styled_table(n_rows, [usable_w * 0.25, usable_w * 0.54, usable_w * 0.21], v_pad=3.8, h_pad=6.0)
            story.append(KeepTogether(ns_head + [ns_meta] + n_tbl_wrap))

            total_cur = len(ns["significant_official"]) + len(ns["significant_news"])
            hl_uncert_note = (
                f" Note: {ns['uncertain_headline_count']} headline-only item(s) showed wording that differed from automated sentiment scores and are marked Uncertain due to missing article body text."
                if ns.get("uncertain_headline_count", 0) > 0
                else ""
            )
            sel_note = _lead_p(
                "Selection and Evidence Note",
                f"To highlight substantive developments without wire duplication, {total_cur} significant company items ({len(ns['significant_official'])} official disclosure(s), {len(ns['significant_news'])} news/commentary item(s)) "
                f"were selected from {ns['retained_items']} retained records. Headline-only entries convey limited context and are not presented as verified full-article proof.{hl_uncert_note}",
                s_body,
            )

            combined_sig = ns["significant_official"] + ns["significant_news"]
            if combined_sig:
                sig_sub = _p("Significant Official Disclosures, News & Analyst Commentary [Factual Data]", s_h3_splittable)
                news_rows = [[_p("Headline", s_th), _p("Source", s_th), _p("Published (IST)", s_th), _p("Tone / Evidence", s_th)]]
                for it in combined_sig:
                    ev = it.get("evidence_completeness") or it.get("evidence_label") or "Unavailable"
                    news_rows.append([
                        _p(it.get("headline")),
                        _link_p(it.get("source_name") or "Source", it.get("source_url")),
                        _ts_p(it.get("published_ist_cell")),
                        _p(it.get("tone_evidence_display") or f"{str(it.get('sentiment') or 'neutral').title()} · {ev}"),
                    ])
                news_tbl_wrap = _styled_table(news_rows, [usable_w * 0.415, usable_w * 0.205, usable_w * 0.165, usable_w * 0.215], v_pad=4.2, h_pad=5.5)
                min_news_h = _measure_min_header_block([sel_note, sig_sub], news_tbl_wrap[0], min_rows=3)
                story.append(CondPageBreak(min_news_h))
                story.append(sel_note)
                story.append(sig_sub)
                story.extend(news_tbl_wrap)
            else:
                story.append(sel_note)

    # ================================================================
    # 5. Risk Assessment (Flows naturally after News continuation!)
    # ================================================================
    if "risk_assessment" in selected:
        n = _next_num()
        ra = payload["risk_assessment"]
        ra_head = _begin_section(f"{n}. Risk Assessment", 210.0)
        if not ra["available"]:
            story.extend(ra_head)
            story.extend(_callout_box("Information Unavailable", ra["status_note"]))
        else:
            cur = ra.get("currency") or ov["currency"]
            ra_meta = _p(
                f"Source [Factual Data]: {ra['provider']}  |  Window: {ra['analysis_window']}  |  Data Completeness: {_fmt_num(ra['data_completeness_percent'], 1, '%')}  |  Retrieved: {ra['retrieved_at_ist']}",
                s_meta,
            )
            eval_cnt = sum(1 for p in ra["pillars"] if p.get("status") == "evaluated")
            ra_over = _lead_p(
                "Overall Risk Assessment [AI-Generated Interpretation]",
                f"{ra['overall_category']} with a composite score of {_fmt_num(ra['composite_score'], 1, '/100')} across {eval_cnt} evaluated risk pillars "
                "(Historical Volatility, Maximum Drawdown, Financial Risk, Sector & Business Risk, and Cross-Discipline Alignment), reflecting observed market dispersion alongside fundamental and news evidence.",
                s_body,
            )
            ra_vol_p = _lead_p(
                "Historical Volatility [Calculated Metric]",
                f"{_fmt_num(ra['annualized_volatility_percent'], 2, '%')} ({ra['volatility_classification']}). {ra.get('volatility_explanation', '')}",
                s_body,
            )
            ra_mdd_p = _lead_p(
                "Maximum Drawdown [Calculated Metric]",
                f"{_fmt_num(ra['maximum_drawdown_percent'], 2, '%')} (from peak {_fmt_num(ra.get('peak_price'), 2, '', f'{cur} ')} on {ra['peak_date']} to trough {_fmt_num(ra.get('trough_price'), 2, '', f'{cur} ')} on {ra['trough_date']}). {ra.get('drawdown_explanation', '')}",
                s_body,
            )

            p_rows = [[_p("Risk Pillar", s_th), _p("Status", s_th), _p("Score", s_th), _p("Rating", s_th), _p("Score Rationale", s_th)]]
            for p in ra["pillars"]:
                pts_s = f"{p.get('earned_points')}/{p.get('max_points')}" if p.get("status") == "evaluated" else "Unavailable"
                p_rows.append([
                    _p(p.get("pillar"), s_cell_b),
                    _val_p(str(p.get("status") or "").title()),
                    _val_p(pts_s),
                    _val_p(p.get("rating")),
                    _p(p.get("detail") or "—"),
                ])
            p_tbl_wrap = _styled_table(p_rows, [usable_w * 0.19, usable_w * 0.115, usable_w * 0.11, usable_w * 0.125, usable_w * 0.46], v_pad=3.2, h_pad=5.0)

            min_ra = _measure_min_header_block(ra_head + [ra_meta, ra_over, ra_vol_p, ra_mdd_p], p_tbl_wrap[0], min_rows=2)
            story.append(CondPageBreak(min_ra))
            story.extend(ra_head)
            story.append(ra_meta)
            story.append(ra_over)
            story.append(ra_vol_p)
            story.append(ra_mdd_p)
            story.extend(p_tbl_wrap)

            scen_head = _p("Conditional Forward Scenarios [AI-Generated Interpretation]", s_h3)
            scen_intro = _p(
                "Measured volatility and maximum drawdown reflect historical market dispersion, whereas the conditional scenarios below describe possible forward paths rather than guaranteed price predictions.",
                s_body,
            )
            scen_bullets: list[Any] = []
            scen = ra.get("scenarios") or {}
            for key, label in (("positive_scenario", "Positive Scenario"), ("neutral_scenario", "Neutral Scenario"), ("negative_scenario", "Negative Scenario")):
                sc = scen.get(key) or {}
                conds = [_clean_sentence(x) for x in (sc.get("conditions") or []) if _clean_sentence(x)]
                joined = "; ".join(c.rstrip(".") for c in conds) + "." if conds else "Unavailable."
                scen_bullets.append(_bullet_lead_p(label, joined, s_bullet))
            story.append(CondPageBreak(135))
            story.append(scen_head)
            story.append(scen_intro)
            story.extend(scen_bullets)

    # ================================================================
    # 6. Conflicting Findings
    # ================================================================
    if "conflicting_findings" in selected:
        n = _next_num()
        cf = payload["conflicting_findings"]
        cf_head = _begin_section(f"{n}. Conflicting Findings", 145.0)
        cf_blocks: list[Any] = [
            _lead_p("Comparison Summary [AI-Generated Interpretation]", cf["summary_lead"], s_body),
            _lead_p("Directional Alignment", cf["alignment_summary"], s_body),
        ]
        if cf["neutral_or_mixed_signals"]:
            cf_blocks.append(_lead_p(
                "Neutral / Mixed Indicators",
                f"{', '.join(cf['neutral_or_mixed_signals'])}. Balanced short-term technical signals reflect indicator consolidation rather than an opposing business or fundamental conclusion.",
                s_body,
            ))
        cf_blocks.append(_lead_p("Analytical Time Horizons", cf["horizon_context"], s_body))
        if cf["missing_evidence_preventing_comparison"]:
            cf_blocks.append(_lead_p("Comparison Coverage Gaps", " ".join(cf["missing_evidence_preventing_comparison"]), s_body))
        story.append(KeepTogether(cf_head + cf_blocks[:2]))
        story.extend(cf_blocks[2:])
        if cf["conflicts"]:
            cf_rows = [[_p("Topic / Scope", s_th), _p("Compared Findings", s_th), _p("Analytical Context & Implications", s_th), _p("Classification", s_th)]]
            for c in cf["conflicts"]:
                findings_html = Paragraph(
                    f"<b>Finding A:</b> {xml_escape(str(c['finding_a']))}<br/><b>Finding B:</b> {xml_escape(str(c['finding_b']))}",
                    s_cell,
                )
                context_html = Paragraph(
                    f"{xml_escape(str(c['why_they_differ']))}<br/><b>Implications:</b> {xml_escape(str(c['implications']))}",
                    s_cell,
                )
                cf_rows.append([
                    _p(c["conflict_title"], s_cell_b),
                    findings_html,
                    context_html,
                    _val_p(c["resolution_status"]),
                ])
            story.extend(_styled_table(cf_rows, [usable_w * 0.21, usable_w * 0.265, usable_w * 0.365, usable_w * 0.16], v_pad=3.8, h_pad=5.0))

    # ================================================================
    # 7. Data Limitations and Uncertainty (Always Included)
    # ================================================================
    n = _next_num()
    dl = payload["data_limitations"]
    dl_head = _begin_section(f"{n}. Data Limitations and Uncertainty", 150.0)
    dl_intro = _p(
        "The limitations below explain missing provider information, evidence-depth bounds, and model uncertainties relevant to evaluating these company findings.",
        s_body,
    )
    dl_bullets = [_bullet_lead_p(lim["area"], lim["detail"], s_bullet) for lim in dl["limitations"]]
    story.append(KeepTogether(dl_head + [dl_intro] + (dl_bullets[:2] if dl_bullets else [])))
    story.extend(dl_bullets[2:])

    header_title = f"{ov['company_name']} ({ov['ticker']}) · EquityLens Research Report"
    footer_top = f"{ov['company_name']} ({ov['ticker']}) · EquityLens Research Report · {meta['generated_at']}"
    footer_disclaimer = "Informational only; AI-generated interpretations synthesize available research findings and do not constitute investment advice."

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedResearchCanvas(
            *args,
            header_title=header_title,
            footer_top=footer_top,
            footer_disclaimer=footer_disclaimer,
            **kwargs,
        ),
    )
    pdf_bytes = buf.getvalue()
    if not pdf_bytes or not pdf_bytes.startswith(b"%PDF"):
        raise RuntimeError("Generated PDF artifact failed validity verification.")
    return pdf_bytes
