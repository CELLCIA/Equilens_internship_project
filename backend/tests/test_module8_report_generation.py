import base64
import zlib
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from app.models import ResearchAgentExecution, ResearchReportDownload, ResearchTask
from app.services.research_report_generator import (
    OPTIONAL_FINDING_KEYS,
    build_module8_report_payload,
    render_markdown_text,
    render_pdf_bytes,
)
from tests.test_module5_multi_agent_research import db_session, isolated_users, make_client


def _decompress_pdf_streams(pdf_bytes: bytes) -> str:
    chunks: list[str] = []
    pos = 0
    while True:
        idx = pdf_bytes.find(b"stream", pos)
        if idx == -1:
            break
        end = pdf_bytes.find(b"endstream", idx)
        if end == -1:
            break
        raw = pdf_bytes[idx + 6 : end].strip(b"\r\n")
        decoded = raw
        if decoded.endswith(b"~>"):
            try:
                decoded = base64.a85decode(decoded, adobe=True)
            except Exception:
                pass
        try:
            chunks.append(zlib.decompress(decoded).decode("latin1", errors="ignore"))
        except Exception:
            chunks.append(decoded.decode("latin1", errors="ignore"))
        pos = end + 9
    return "\n".join(chunks).replace(r"\(", "(").replace(r"\)", ")")


def _seed_tcs_session(db, user_id: str, *, price: float = 4125.5, npm: float = 19.8, with_conflict: bool = False) -> ResearchTask:
    now = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    task = ResearchTask(
        user_id=user_id,
        company_name="Tata Consultancy Services Limited",
        ticker="TCS",
        market="NSE",
        analysis_period="1 Year",
        forecast_horizon=30,
        news_lookback_days=30,
        reporting_basis="annual",
        status="completed",
        created_at=now - timedelta(minutes=5),
        completed_at=now,
    )
    db.add(task)
    db.flush()

    fund_rep = {
        "meta": {
            "ticker": "TCS",
            "reporting_basis": "annual",
            "latest_period_label": "FY2025",
            "latest_period_end_date": "2025-03-31",
            "historical_statement_coverage": "2022–2025 (4 annual periods)",
            "financial_data_provider": "Yahoo Finance (yfinance)",
            "dataset_source": "Yahoo Finance Live Annual Statements",
            "retrieved_at": "2026-12-20T09:50:00+00:00",
            "generated_at": now.isoformat(),
        },
        "company_overview": {
            "ticker": "TCS",
            "company_name": "Tata Consultancy Services Limited",
            "sector": "Information Technology",
            "industry": "IT Consulting & Services",
            "reporting_currency": "INR",
        },
        "revenue_and_earnings": {"trend": "steady growth", "revenue_growth_percent": 7.4, "table": [{"year": 2025, "revenue": 2553240000000.0}]},
        "profitability_analysis": {"latest_metrics": {"gross_profit_margin_percent": 41.2, "net_profit_margin_percent": npm, "roe_percent": 48.5, "roa_percent": 31.2}},
        "debt_and_financial_stability": {"latest_metrics": {"current_ratio": 2.45, "debt_to_equity_ratio": 0.08, "operating_cash_flow": 480000000000.0}},
        "ml_financial_health_classification": {"status": "success", "predicted_class": "Healthy", "probability_interpretation": "Model class probability 100.0% based on live ratios."},
        "data_quality_audit": {"company_level": {"missing_core_values_count": 0, "missing_optional_count": 1, "missing_metadata_count": 0, "missing_macro_count": 0, "audit_summary": "Core statements complete."}},
        "peer_comparison": {"status": "unavailable"},
        "overall_fundamental_assessment": {"financial_health_status": "Healthy", "verdict": "Strong Fundamental Health", "synopsis": "High profitability and minimal leverage.", "key_strengths": ["Strong ROE (48.5%)"], "key_risks_and_weaknesses": []},
    }
    tech_rep = {
        "meta": {
            "ticker": "TCS",
            "provider_symbol": "TCS.NS",
            "exchange": "NSI",
            "currency": "INR",
            "latest_actual_price": price,
            "latest_trading_date": "2026-12-19",
            "retrieval_timestamp": "2026-12-20T09:51:00+00:00",
        },
        "technical_signals": {"overall_trend": "Mixed Signals", "rsi_condition": "Neutral", "plain_language": {"summary": "Short- and medium-term indicators are balanced."}},
        "latest_indicators": {"sma_20": 4090.0, "sma_50": 4045.0, "sma_200": 3980.0, "ema_12": 4105.0, "ema_26": 4070.0, "rsi_14": 54.2, "macd": 18.4, "macd_signal": 14.1},
        "volatility": {"latest_annualized_volatility": 17.8, "classification": "Moderate Volatility"},
        "forecast": {
            "status": "ready",
            "horizon": 30,
            "expected_end_price": price + 65.0,
            "expected_total_return_percent": 1.58,
            "forecast_end_date": "2027-01-30",
            "expected_direction": "Positive Estimate (+1.58%)",
            "forecast_outlook": "Positive",
            "model_evaluation": {"directional_accuracy_percent": 52.4, "mape_percent": 3.12, "directional_reliability_note": "Out-of-sample directional accuracy (52.4%) reflects modest predictive power."},
        },
        "historical_series": [{"date": "2026-12-19", "price": price, "volume": 2150000}],
    }
    news_rep = {
        "meta": {"ticker": "TCS", "exchange": "NSI", "sector": "Information Technology", "lookback_days": 30, "retrieved_at": "2026-12-20T09:52:00+00:00", "feed_availability_summary": {"is_partial_coverage": False, "failed_or_unavailable_sources": []}},
        "sentiment_overview": {
            "overall_sentiment": "Positive",
            "net_sentiment_score": 0.5,
            "retained_article_count": 2,
            "total_items_analyzed": 2,
            "unique_underlying_event_count": 2,
            "unique_event_count": 2,
            "independent_source_count": 2,
            "counts": {"positive": 1, "neutral": 1, "negative": 0},
            "percentages": {"positive": 50.0, "neutral": 50.0, "negative": 0.0},
            "financial_news_sentiment": {"overall_sentiment": "Positive", "count": 1},
            "corporate_business_sentiment": {"overall_sentiment": "Positive", "count": 2},
            "market_investor_sentiment": {"overall_sentiment": "No Coverage", "count": 0},
            "official_announcement_sentiment": {"overall_sentiment": "Neutral", "count": 1},
            "official_evidence_breakdown": {"complete_text": 0, "summary_or_metadata_only": 1, "headline_only": 0, "total": 1},
            "secondary_news_evidence_breakdown": {"full_article": 0, "snippet": 1, "headline_only": 0, "total": 1},
            "evidence_breakdown": {"official_regulatory_filing": 1, "official_announcement": 0, "full_article": 0, "snippet": 1, "headline_only": 0},
            "executive_summary": "Positive overall sentiment across 2 retained items.",
        },
        "official_announcements": [
            {
                "headline": "Intimation under Regulation 30 - TCS Wins Multi-Year Cloud Deal",
                "source_name": "NSE India Official",
                "source_url": "https://nsearchives.nseindia.com/corporate/TCS_deal.pdf",
                "published_display": "2026-12-18 10:00 UTC",
                "retrieved_at": "2026-12-20T09:52:00+00:00",
                "sentiment": "neutral",
                "event_category": "Official Disclosures",
                "evidence_label": "Exchange Statutory Filing",
                "evidence_completeness": "Filing Metadata / Summary Only (Attachment Not Retrieved)",
            }
        ],
        "news_articles": [
            {
                "headline": "Tata Consultancy Services Reports Margin Expansion Across Digital Contracts",
                "source_name": "Reuters",
                "source_url": "https://www.reuters.com/technology/tcs-digital-margins",
                "published_display": "2026-12-19 08:30 UTC",
                "retrieved_at": "2026-12-20T09:52:00+00:00",
                "sentiment": "positive",
                "event_category": "Product and Business Developments",
                "evidence_label": "Partial Article Text / Search Snippet",
            }
        ],
        "conflicts_and_uncertainties": {"conflicts": [], "uncertainties": [], "conflict_count": 0},
    }
    risk_rep = {
        "meta": {
            "ticker": "TCS",
            "currency": "INR",
            "latest_trading_date": "2026-12-19",
            "source_timestamps": {"market_data": "2026-12-20T09:51:00+00:00"},
            "generated_at": now.isoformat(),
        },
        "overall_risk_assessment": {
            "category": "Low Risk",
            "normalized_risk_score": 21.5,
            "data_completeness_percent": 100.0,
            "scoring_rubric": "<35 Low Risk, 35-64.9 Moderate Risk, >=65 High Risk",
            "components": [
                {"pillar": "Historical Volatility", "status": "evaluated", "earned_points": 5.0, "max_points": 25.0, "rating": "Low"},
                {"pillar": "Maximum Drawdown", "status": "evaluated", "earned_points": 5.0, "max_points": 25.0, "rating": "Low"},
                {"pillar": "Financial Risk (Fundamental)", "status": "evaluated", "earned_points": 4.0, "max_points": 25.0, "rating": "Low"},
                {"pillar": "Sector & Business Risk (News)", "status": "evaluated", "earned_points": 2.0, "max_points": 15.0, "rating": "Low"},
                {"pillar": "Cross-Agent Alignment & Technical Conditions", "status": "evaluated", "earned_points": 0.0, "max_points": 10.0, "rating": "Aligned"},
            ],
        },
        "historical_volatility": {"annualized_volatility_percent": 17.8, "daily_volatility_percent": 1.12, "classification": "Moderate Volatility"},
        "maximum_drawdown": {"maximum_drawdown_percent": -8.4, "peak_date": "2026-08-10", "peak_price": 4380.0, "trough_date": "2026-10-05", "trough_price": 4012.0},
        "financial_risks": {"risk_level": "Low", "risks": []},
        "sector_and_business_risks": {"risk_level": "Low", "risks": []},
        "conflicting_findings": (
            {
                "conflict_count": 1,
                "conflicts": [
                    {
                        "agents_involved": ["Fundamental Analysis Agent", "Technical Analysis Agent"],
                        "agent_a_finding": "Strong Fundamental Health (Healthy)",
                        "agent_b_finding": "Downward Trend",
                        "why_they_differ": "Accounting strength contrasts with recent market selling pressure.",
                        "resolution_status": "Unresolved",
                        "risk_and_uncertainty": "Near-term drawdown risk remains elevated despite solid balance sheet.",
                    }
                ],
                "alignment_explanation": "Directional divergence detected between Fundamental and Technical stances.",
                "non_directional_agents_excluded": [],
                "perspective_notes": [],
            }
            if with_conflict
            else {
                "conflict_count": 0,
                "conflicts": [],
                "alignment_explanation": "2/2 directional agents (Fundamental, News) agree (Positive); Technical is Mixed (excluded from directional agreement). Risk penalty: 0.0/10.0 pts.",
                "non_directional_agents_excluded": ["Technical: Mixed"],
                "perspective_notes": ["Mixed Technical classification does not contradict Positive Fundamental or News findings."],
            }
        ),
        "missing_or_outdated_info": {"missing_agents": [], "outdated_items": []},
        "alternative_scenarios": {
            "positive_scenario": {"conditions": ["Sustained revenue growth above 7%."]},
            "neutral_scenario": {"conditions": ["Mixed Signals across technical indicators without directional follow-through."]},
            "negative_scenario": {"conditions": ["Unexpected margin compression."]},
        },
        "uncertainty_and_limitations": [{"area": "Historical Volatility", "detail": "Past return dispersion does not guarantee future stability."}],
        "disclaimer": "Risk assessment reflects historical data and available agent outputs.",
    }

    for ag, rep in (("fundamental", fund_rep), ("technical", tech_rep), ("news", news_rep), ("risk", risk_rep)):
        db.add(
            ResearchAgentExecution(
                task_id=task.id,
                user_id=user_id,
                agent_type=ag,
                status="completed",
                started_at=now - timedelta(minutes=2),
                completed_at=now,
                summary=f"{ag} completed",
                report_content=rep,
            )
        )
    db.commit()
    db.refresh(task)
    return task


def test_module8_report_correctness_two_paragraph_summary_conflicts_and_session_isolation(db_session, isolated_users, make_client):
    user_a, user_b = isolated_users
    task_a1 = _seed_tcs_session(db_session, user_a.id, price=4125.5, npm=19.8, with_conflict=False)
    task_a2 = _seed_tcs_session(db_session, user_a.id, price=3890.0, npm=14.2, with_conflict=True)

    # Zero live provider calls or agent re-executions may happen during report generation
    with patch("yfinance.Ticker", side_effect=AssertionError("Must not call yfinance during report generation")):
        client_a = make_client(user_a)
        prev_res = client_a.get(f"/api/research/{task_a1.id}/report-export/preview")
        assert prev_res.status_code == 200
        payload = prev_res.json()

        assert payload["report_meta"]["research_session_id"] == task_a1.id
        assert payload["company_overview"]["ticker"] == "TCS"
        assert payload["company_overview"]["latest_stock_price"] == "INR 4,125.50"
        assert payload["fundamental_analysis"]["net_profit_margin_percent"] == 19.8

        ex = payload["executive_summary"]
        assert ex["classification"] == "AI-Generated Interpretation"
        assert "INR 4,125.50" in ex["paragraph_1"] and "19.80%" in ex["paragraph_1"]
        assert "Low Risk" in ex["paragraph_2"] and "21.5/100" in ex["paragraph_2"]
        assert "recommendation" not in ex["paragraph_1"].lower()

        cf = payload["conflicting_findings"]
        assert cf["has_direct_contradictions"] is False
        assert "No direct contradictions were identified" in cf["summary_lead"]
        assert "Technical: Mixed" in cf["neutral_or_mixed_signals"]

        # Second session must use its own isolated values (3,890.00 / 14.2% / 1 cross-discipline divergence, 0 direct contradictions)
        prev_a2 = client_a.get(f"/api/research/{task_a2.id}/report-export/preview").json()
        assert prev_a2["company_overview"]["latest_stock_price"] == "INR 3,890.00"
        assert prev_a2["fundamental_analysis"]["net_profit_margin_percent"] == 14.2
        assert prev_a2["conflicting_findings"]["has_direct_contradictions"] is False
        assert prev_a2["conflicting_findings"]["has_cross_discipline_divergences"] is True
        assert len(prev_a2["conflicting_findings"]["divergences"]) == 1

        # User B cannot preview, check status, generate, or confirm User A's session
        client_b = make_client(user_b)
        assert client_b.get(f"/api/research/{task_a1.id}/report-export/status").status_code == 404
        assert client_b.get(f"/api/research/{task_a1.id}/report-export/preview").status_code == 404
        assert client_b.post(
            f"/api/research/{task_a1.id}/report-export/generate",
            json={"selected_findings": list(OPTIONAL_FINDING_KEYS), "export_format": "pdf"},
        ).status_code == 404


def test_module8_checklist_core_sections_pdf_markdown_parity_and_download_tracking(db_session, isolated_users, make_client):
    user_a, user_b = isolated_users
    task = _seed_tcs_session(db_session, user_a.id, price=4125.5, npm=19.8, with_conflict=False)
    client_a = make_client(user_a)

    # 1. Generate PDF with empty optional selection -> must STILL produce valid PDF containing Data Limitations and Uncertainty without removed sections or "Mandatory"!
    gen_empty = client_a.post(
        f"/api/research/{task.id}/report-export/generate",
        json={"selected_findings": [], "export_format": "pdf"},
    )
    assert gen_empty.status_code == 200
    assert gen_empty.content.startswith(b"%PDF")
    pdf_empty_txt = _decompress_pdf_streams(gen_empty.content)
    assert "Data Limitations and Uncertainty" in pdf_empty_txt
    assert "Supporting Sources" not in pdf_empty_txt
    assert "Calculation Methodology" not in pdf_empty_txt
    assert "Historical Annual Performance" not in pdf_empty_txt
    assert "Mandatory" not in pdf_empty_txt
    assert "Company Overview" not in pdf_empty_txt

    # Generation alone MUST NOT increment download_count or insert DB download rows!
    st_before = client_a.get(f"/api/research/{task.id}/report-export/status").json()
    assert st_before["download_count"] == 0
    assert db_session.query(ResearchReportDownload).filter_by(task_id=task.id).count() == 0

    # 2. Generate FULL PDF (all 7 optional findings) and confirm download -> persists row #1
    gen_pdf = client_a.post(
        f"/api/research/{task.id}/report-export/generate",
        json={"selected_findings": list(OPTIONAL_FINDING_KEYS), "export_format": "pdf"},
    )
    assert gen_pdf.status_code == 200
    tok_pdf = gen_pdf.headers.get("x-export-token")
    assert tok_pdf
    pdf_full_txt = _decompress_pdf_streams(gen_pdf.content)
    assert "Tata Consultancy Services Limited" in pdf_full_txt
    assert "Factual Data" in pdf_full_txt
    assert "Calculated Metric" in pdf_full_txt
    assert "AI-Generated Interpretation" in pdf_full_txt
    assert "Conflicting Findings" in pdf_full_txt
    assert "Page 1 of" in pdf_full_txt
    # Clickable source URI embedded cleanly in PDF annotations
    assert b"https://www.reuters.com/technology/tcs-digital-margins" in gen_pdf.content
    assert b"https://nsearchives.nseindia.com/corporate/TCS_deal.pdf" in gen_pdf.content

    # User B cannot hijack or confirm User A's export token
    client_b = make_client(user_b)
    assert client_b.post(f"/api/research/{task.id}/report-export/confirm", json={"export_token": tok_pdf}).status_code == 400

    client_a = make_client(user_a)
    conf_1 = client_a.post(f"/api/research/{task.id}/report-export/confirm", json={"export_token": tok_pdf})
    assert conf_1.status_code == 200
    c1_data = conf_1.json()
    assert c1_data["download_count"] == 1
    assert c1_data["last_export_format"] == "pdf"
    assert c1_data["last_selected_findings"] == list(OPTIONAL_FINDING_KEYS)
    assert c1_data["last_downloaded_at"] is not None

    # Idempotent repeat confirmation of the SAME token must NOT double-increment!
    conf_dup = client_a.post(f"/api/research/{task.id}/report-export/confirm", json={"export_token": tok_pdf})
    assert conf_dup.status_code == 200
    assert conf_dup.json()["download_count"] == 1

    # 3. Generate Markdown with subset including news_sentiment & confirm -> persists row #2 and remembers subset!
    subset = ["fundamental_analysis", "news_sentiment", "risk_assessment", "conflicting_findings"]
    gen_md = client_a.post(
        f"/api/research/{task.id}/report-export/generate",
        json={"selected_findings": subset, "export_format": "markdown"},
    )
    assert gen_md.status_code == 200
    md_text = gen_md.content.decode("utf-8")
    assert "## 1. Fundamental Analysis" in md_text
    assert "## 2. News and Sentiment Summary" in md_text
    assert "## 3. Risk Assessment" in md_text
    assert "## 4. Conflicting Findings" in md_text
    assert "## 5. Data Limitations and Uncertainty" in md_text
    assert "Company Overview" not in md_text
    assert "Supporting Sources" not in md_text
    assert "Calculation Methodology" not in md_text
    assert "Historical Annual Performance" not in md_text
    assert "Mandatory" not in md_text
    assert "[Reuters](https://www.reuters.com/technology/tcs-digital-margins)" in md_text
    assert "19.80%" in md_text and "21.5/100" in md_text
    # Headline must appear ONLY ONCE (never duplicated across sections)
    assert md_text.count("Tata Consultancy Services Reports Margin Expansion Across Digital Contracts") == 1

    tok_md = gen_md.headers.get("x-export-token")
    conf_2 = client_a.post(f"/api/research/{task.id}/report-export/confirm", json={"export_token": tok_md})
    assert conf_2.status_code == 200
    assert conf_2.json()["download_count"] == 2
    assert conf_2.json()["last_export_format"] == "markdown"
    assert conf_2.json()["last_selected_findings"] == subset

    # Verify DB table + bounded metadata (no unbounded history list stored in supervisor_metadata)
    db_rows = db_session.query(ResearchReportDownload).filter_by(task_id=task.id).all()
    assert len(db_rows) == 2
    db_session.refresh(task)
    mod8_meta = (task.supervisor_metadata or {}).get("module8_exports") or {}
    assert set(mod8_meta.keys()) == {"download_count", "last_downloaded_at", "last_selected_findings", "last_export_format"}
    assert mod8_meta["download_count"] == 2

    # Verify /api/research/history exposes download state cleanly
    hist_res = client_a.get("/api/research/history")
    assert hist_res.status_code == 200
    row = [r for r in hist_res.json() if r["id"] == task.id][0]
    assert row["report_download_count"] == 2
    assert row["last_report_format"] == "markdown"
    assert row["last_report_findings"] == subset


@pytest.mark.parametrize(
    "case",
    [
        "missing_fundamental",
        "missing_technical",
        "missing_news",
        "missing_risk",
        "running_technical",
        "failed_news",
        "cancelled_risk",
        "invalid_fundamental",
    ],
)
def test_module8_prerequisite_blocks_incomplete_sessions(db_session, isolated_users, make_client, case):
    """Enforce Part A prerequisite across status, preview, generate, and download without side effects."""
    user_a, _ = isolated_users
    task = _seed_tcs_session(db_session, user_a.id, price=4125.5, npm=19.8, with_conflict=False)
    execs = {
        e.agent_type: e
        for e in db_session.query(ResearchAgentExecution).filter(ResearchAgentExecution.task_id == task.id).all()
    }
    if case == "missing_fundamental":
        db_session.delete(execs["fundamental"])
    elif case == "missing_technical":
        db_session.delete(execs["technical"])
    elif case == "missing_news":
        db_session.delete(execs["news"])
    elif case == "missing_risk":
        db_session.delete(execs["risk"])
    elif case == "running_technical":
        execs["technical"].status = "running"
    elif case == "failed_news":
        execs["news"].status = "failed"
        execs["news"].error_message = "Feed timeout"
    elif case == "cancelled_risk":
        execs["risk"].status = "cancelled"
    elif case == "invalid_fundamental":
        execs["fundamental"].report_content = {"error": "Upstream timeout"}
    db_session.commit()

    client_a = make_client(user_a)
    st_res = client_a.get(f"/api/research/{task.id}/report-export/status")
    assert st_res.status_code == 200
    st_data = st_res.json()
    assert st_data["report_ready"] is False
    assert len(st_data["incomplete_analyses"]) >= 1

    prev_res = client_a.get(f"/api/research/{task.id}/report-export/preview")
    assert prev_res.status_code == 400
    assert prev_res.json()["detail"]["title"] == "Complete all analyses first"

    for ep in ("generate", "download"):
        dl_res = client_a.post(
            f"/api/research/{task.id}/report-export/{ep}",
            json={"selected_findings": list(OPTIONAL_FINDING_KEYS), "export_format": "pdf"},
        )
        assert dl_res.status_code == 400
        det = dl_res.json()["detail"]
        assert det["title"] == "Complete all analyses first"
        assert "Please run and successfully complete all four analyses" in det["message"]
        assert len(det["incomplete_analyses"]) >= 1

    assert db_session.query(ResearchReportDownload).filter_by(task_id=task.id).count() == 0


def test_module8_prerequisite_rejects_other_session_results(db_session, isolated_users):
    from app.services.research_report_generator import validate_module8_prerequisites
    user_a, _ = isolated_users
    complete_task = _seed_tcs_session(db_session, user_a.id, price=4125.5, npm=19.8, with_conflict=False)
    other_task = ResearchTask(
        user_id=user_a.id,
        company_name="Tata Consultancy Services Limited",
        ticker="TCS",
        market="NSE",
        analysis_period="1 Year",
        status="not_started",
    )
    db_session.add(other_task)
    db_session.commit()

    foreign_execs = db_session.query(ResearchAgentExecution).filter(ResearchAgentExecution.task_id == complete_task.id).all()
    ok, inc = validate_module8_prerequisites(other_task, foreign_execs)
    assert ok is False
    assert len(inc) == 4


def test_module8_ist_timestamps_real_payload_keys_and_volatility_reconciliation(db_session, isolated_users):
    user_a, _ = isolated_users
    now = datetime(2026, 12, 23, 10, 53, tzinfo=timezone.utc)  # 4:23 PM IST
    task = ResearchTask(
        user_id=user_a.id,
        company_name="Tata Consultancy Services Limited",
        ticker="TCS",
        market="NSE",
        analysis_period="1 Year",
        forecast_horizon=5,
        news_lookback_days=30,
        reporting_basis="annual",
        status="completed",
        created_at=now,
        completed_at=now,
    )
    db_session.add(task)
    db_session.flush()

    execs = [
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="fundamental",
            status="completed",
            report_content={
                "meta": {"reporting_basis": "annual", "latest_period_label": "2026", "latest_period_end_date": "2026-03-31", "financial_data_provider": "Yahoo Finance (yfinance)", "retrieved_at": "2026-12-23"},
                "company_overview": {"sector": "Technology", "industry": "Information Technology Services", "reporting_currency": "INR"},
                "revenue_and_earnings": {"trend": "consistently increasing", "unit": "INR Millions (except EPS)", "table": [{"year": 2026, "period_end_date": "2026-03-31", "revenue": 2670210.0, "revenue_yoy_growth_percent": 4.58, "gross_profit": 1204180.0, "net_income": 492100.0, "ebitda": 759400.0}]},
                "profitability_analysis": {"latest_metrics": {"gross_profit_margin_percent": 45.1, "net_profit_margin_percent": 18.43, "roe_percent": 45.89, "roa_percent": 26.98, "roi_percent": 42.17}},
                "debt_and_financial_stability": {"latest_metrics": {"current_ratio": 2.23, "debt_to_equity_ratio": 0.11, "operating_cash_flow": 520940.0}},
                "ml_financial_health_classification": {"predicted_class": "Healthy", "probability_interpretation": "Model Class Probability 100.0%."},
                "peer_comparison": {"status": "unavailable", "commentary": "12-company historical US dataset cannot match TCS."},
                "data_quality_audit": {"company_level": {"missing_core_values_count": 0, "missing_optional_count": 8}},
                "overall_fundamental_assessment": {"financial_health_status": "Healthy", "verdict": "Strong Fundamental Health", "synopsis": "Solid margins and low leverage."},
            },
        ),
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="technical",
            status="completed",
            report_content={
                "meta": {"provider_symbol": "TCS.NS", "exchange": "NSI", "currency": "INR", "latest_actual_price": 2502.0, "latest_trading_date": "2026-12-23", "retrieval_timestamp": "2026-12-23T08:55:51.606456+00:00"},
                "technical_signals": {"overall_trend": "Mixed Signals", "rsi_condition": "Neutral", "plain_language": {"summary": "Balanced indicators."}},
                "volatility": {"latest_annualized_volatility": 36.04, "classification": "Unstable / High Volatility", "measurement_period": "Trailing 20 trading days"},
                "forecast": {"status": "ready", "horizon": 5, "final_predicted_price": 2510.11, "expected_total_change_percent": 0.32, "final_predicted_date": "2026-12-31", "expected_direction": "Mixed (+0.32%)", "model_evaluation": {"summary": {"horizon_5d": {"samples": 150, "mape_percent": 3.03, "rmse_percent": 3.99, "directional_accuracy_percent": 50.0}}}},
                "historical_series": [{"date": "2026-12-23", "price": 2502.0, "volume": 1775659, "sma_20": 2586.9, "sma_50": 2496.9, "sma_200": 2327.0, "ema_12": 2553.7, "ema_26": 2539.5, "rsi_14": 50.18, "macd_line": 14.17, "macd_signal": 34.82, "macd_histogram": -20.65}],
            },
        ),
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="risk",
            status="completed",
            report_content={
                "meta": {"currency": "INR", "latest_trading_date": "2026-12-23", "source_timestamps": {"market_data": "2026-12-23T08:55:51+00:00"}},
                "overall_risk_assessment": {"category": "Moderate Risk", "normalized_risk_score": 46.0, "data_completeness_percent": 100.0, "components": [{"pillar": "Historical Volatility", "status": "evaluated", "earned_points": 15.0, "max_points": 25.0, "rating": "Moderate", "detail": "31.85% annualized."}]},
                "historical_volatility": {"annualized_volatility_percent": 31.85, "latest_rolling_20d_volatility": 36.04, "classification": "Moderate Volatility", "measurement_period": "247 trading days / 246 daily returns"},
                "maximum_drawdown": {"maximum_drawdown_percent": -38.35, "peak_date": "2025-12-24", "peak_price": 3181.68, "trough_date": "2026-07-01", "trough_price": 1961.36},
                "conflicting_findings": {"conflict_count": 0, "conflicts": [], "alignment_explanation": "No direct contradictions."},
                "alternative_scenarios": {"positive_scenario": {"conditions": ["Revenue resilience."]}, "neutral_scenario": {"conditions": ["Mixed signals."]}, "negative_scenario": {"conditions": ["Volatility expansion."]}},
            },
        ),
    ]
    for ex in execs:
        db_session.add(ex)
    db_session.commit()

    payload = build_module8_report_payload(task, execs, selected_findings=list(OPTIONAL_FINDING_KEYS))
    assert payload["company_overview"]["research_session_date"] == "23 Dec 2026, 4:23 PM IST"
    assert payload["company_overview"]["data_retrieval_timestamp"] == "23 Dec 2026, 2:25 PM IST"
    assert payload["fundamental_analysis"]["revenue_growth_percent"] == 4.58
    assert "12-company" not in payload["fundamental_analysis"]["peer_comparison"]["note"]
    assert payload["technical_analysis"]["macd"] == 14.17
    assert payload["technical_analysis"]["predicted_price"] == 2510.11
    assert payload["technical_analysis"]["directional_accuracy_percent"] == 50.0
    assert "trailing 20-trading-day annualized volatility (36.04%)" in payload["technical_analysis"]["volatility_reconciliation_note"]
    assert "full-window historical volatility (31.85%)" in payload["technical_analysis"]["volatility_reconciliation_note"]

    md = render_markdown_text(payload)
    pdf_bytes = render_pdf_bytes(payload)
    pdf_txt = _decompress_pdf_streams(pdf_bytes)
    # Note: Report Generated (IST) uses generation time, Data Retrieved (IST) uses retrieved time, and internal Session ID / ML / agent details are omitted
    assert "23 Dec 2026" in md and "2:25 PM IST" in md
    assert "23 Dec 2026" in pdf_txt and "2:25 PM IST" in pdf_txt
    assert "+00:00" not in md and "+00:00" not in pdf_txt
    assert "INR 520,940.0M" in md and "INR 520,940.0M" in pdf_txt
    assert "36.04%" in pdf_txt and "31.85%" in pdf_txt
    assert "Return on Long-Term Capital" in md and "Return on Long-Term" in pdf_txt and "Capital" in pdf_txt
    assert "Net Income divided by (Long-Term Debt + Shareholders' Equity)" in md
    assert "Net Income divided by" in pdf_txt and "(Long-Term Debt + Shareholders' Equity)" in pdf_txt
    assert "**Positive Scenario:**" in md and "**Neutral Scenario:**" in md and "**Negative Scenario:**" in md
    assert "Mandatory" not in md and "Mandatory" not in pdf_txt
    assert "Provider & Clickable URL" not in md and "Provider & Clickable URL" not in pdf_txt
    assert "Historical Annual Performance" not in md and "Historical Annual Performance" not in pdf_txt
    assert "Supporting Sources" not in md and "Supporting Sources" not in pdf_txt
    assert "Calculation Methodology" not in md and "Calculation Methodology" not in pdf_txt
    assert "Financial Meaning" in pdf_txt and "Yahoo Finance" in pdf_txt
    assert "Yahoo Finance (TCS.NS)" in pdf_txt
    assert "Yahoo Finance (Historical Price & Risk Metrics)" in pdf_txt
    import re
    from app.services.research_report_generator import _is_numeric_cell
    for forbidden_pat in (
        r"Session ID",
        r"Decision Tree",
        r"Model Class Probability",
        r"Extra Trees",
        r"Supervisor",
        r"Risk Engine",
        r"yfinance",
        r"\bagents?\b",
        r"stored output",
    ):
        assert re.search(forbidden_pat, md, re.I) is None, f"Forbidden internal pattern {forbidden_pat} leaked in Markdown"
        assert re.search(forbidden_pat, pdf_txt, re.I) is None, f"Forbidden internal pattern {forbidden_pat} leaked in PDF"
    assert _is_numeric_cell("4.58%") is True
    assert _is_numeric_cell("INR 520,940.0M") is True
    assert _is_numeric_cell("15.0/25.0") is True
    assert _is_numeric_cell("consistently increasing") is False
    assert _is_numeric_cell("Unavailable") is False
    assert _is_numeric_cell("Mixed / Near Current Price (+0.33%)") is False
    assert _is_numeric_cell("Evaluated") is False

    # Exchange normalization: raw yfinance code NSI / .NS must map cleanly to NSE, never expose raw NSI
    assert payload["company_overview"]["exchange"] == "NSE"
    assert "NSI" not in md and "NSI" not in pdf_txt
    assert "TCS · NSE" in md and "TCS" in pdf_txt
    assert "NSE · INR" in md
    assert "---:" not in md
    assert "analytical analytical" not in md.lower()
    assert "analytical analytical" not in pdf_txt.lower()


def test_exchange_display_resolution_nsi_and_bom():
    from app.services.research_report_generator import _resolve_display_exchange
    assert _resolve_display_exchange("NSI", "TCS.NS", "NSE") == "NSE"
    assert _resolve_display_exchange("BOM", "TCS.BO", "BSE") == "BSE"
    assert _resolve_display_exchange("BSE", "TCS.BO", "BSE") == "BSE"
    assert _resolve_display_exchange("NMS", "AAPL", "NASDAQ") == "NASDAQ"
    assert _resolve_display_exchange("NYQ", "KO", "NYSE") == "NYSE"
    assert _resolve_display_exchange(None, None, None) == "Exchange unavailable"


def test_pdf_all_table_cells_strictly_left_aligned(db_session, isolated_users, monkeypatch):
    from reportlab.lib.enums import TA_LEFT
    from reportlab.platypus import Paragraph, Table as RLTable
    from app.services import research_report_generator as gen_mod

    captured_tables = []

    class RecordingTable(RLTable):
        def __init__(self, data, *args, **kwargs):
            captured_tables.append(data)
            super().__init__(data, *args, **kwargs)

    monkeypatch.setattr(gen_mod, "Table", RecordingTable)

    user_a, _ = isolated_users
    task = _seed_tcs_session(db_session, user_a.id, price=4125.5, npm=19.8, with_conflict=True)
    execs = db_session.query(ResearchAgentExecution).filter(ResearchAgentExecution.task_id == task.id).all()
    payload = build_module8_report_payload(task, execs, selected_findings=OPTIONAL_FINDING_KEYS)
    pdf_bytes = render_pdf_bytes(payload)
    assert len(pdf_bytes) > 5000
    assert len(captured_tables) >= 6

    for t_idx, rows in enumerate(captured_tables):
        for r_idx, row in enumerate(rows):
            for c_idx, cell in enumerate(row):
                if isinstance(cell, Paragraph) and cell.style.name != "ELCallout":
                    assert cell.style.alignment == TA_LEFT, (
                        f"Table {t_idx} row {r_idx} col {c_idx} expected TA_LEFT, got {cell.style.alignment}"
                    )


def test_module8_aapl_accuracy_news_sources_roe_liquidity_and_conflicts(db_session, isolated_users, make_client):
    """Regression suite covering all documented AAPL defects: coverage, ROI label, ROE/CR nuance, 61.33% DA, news publishers, pseudo-conflicts, and scenarios."""
    user_a, _ = isolated_users
    now = datetime(2026, 12, 23, 8, 15, tzinfo=timezone.utc)
    task = ResearchTask(
        user_id=user_a.id,
        company_name="Apple Inc.",
        ticker="AAPL",
        market="NASDAQ",
        analysis_period="3 Months",
        forecast_horizon=21,
        news_lookback_days=30,
        reporting_basis="annual",
        status="completed",
        created_at=now - timedelta(minutes=2),
        completed_at=now,
    )
    db_session.add(task)
    db_session.flush()

    execs = [
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="fundamental",
            status="completed",
            report_content={
                "meta": {
                    "reporting_basis": "annual",
                    "latest_period_label": "2026",
                    "latest_period_end_date": "2026-09-30",
                    "historical_statement_coverage": "2023–2026 (4 annual period(s))",
                    "financial_data_provider": "Yahoo Finance (yfinance)",
                    "retrieved_at": "2026-12-23",
                },
                "company_overview": {"sector": "Technology", "industry": "Consumer Electronics", "reporting_currency": "USD"},
                "revenue_and_earnings": {"trend": "consistently increasing", "unit": "USD Millions (except EPS)", "table": [{"year": 2026, "revenue_yoy_growth_percent": 15.06}]},
                "profitability_analysis": {
                    "roi_definition": "ROI = Net Income / Invested Capital (Long-Term Debt + Shareholder Equity, %)",
                    "latest_metrics": {"gross_profit_margin_percent": 48.79, "net_profit_margin_percent": 27.60, "roe_percent": 117.92, "roa_percent": 32.67, "roi_percent": 73.31},
                },
                "debt_and_financial_stability": {
                    "latest_metrics": {"current_ratio": 1.0232, "debt_to_equity_ratio": 0.7147, "shareholder_equity": 112093.0, "operating_cash_flow": 145097.0, "financing_cash_flow": -127446.0}
                },
                "peer_comparison": {"status": "unavailable"},
                "data_quality_audit": {"company_level": {"missing_core_values_count": 0, "missing_optional_count": 8}},
                "overall_fundamental_assessment": {"financial_health_status": "Healthy", "verdict": "Strong Fundamental Health", "synopsis": "Resilient liquidity buffers."},
            },
        ),
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="technical",
            status="completed",
            report_content={
                "meta": {"provider_symbol": "AAPL", "exchange": "NMS", "currency": "USD", "latest_actual_price": 342.01, "latest_trading_date": "2026-12-21", "retrieval_timestamp": "2026-12-23T08:14:09+00:00"},
                "technical_signals": {"overall_trend": "Downward Trend", "rsi_condition": "Neutral", "plain_language": {"summary": "Negative momentum."}},
                "volatility": {"latest_annualized_volatility": 22.59, "classification": "Relatively Stable"},
                "forecast": {
                    "status": "ready",
                    "horizon": 21,
                    "final_predicted_price": 348.49,
                    "expected_total_change_percent": 1.90,
                    "final_predicted_date": "2027-01-22",
                    "expected_direction": "Upward Estimate (+1.90%)",
                    "model_evaluation": {
                        "summary": {"horizon_21d": {"samples": 150, "mape_percent": 6.09, "rmse_percent": 9.49, "directional_accuracy_percent": 61.33}},
                        "directional_reliability_note": "Directional accuracy near ~50% is comparable to a coin-flip baseline.",
                    },
                },
                "historical_series": [{"date": "2026-12-21", "price": 342.01, "volume": 39083800}],
            },
        ),
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="news",
            status="completed",
            report_content={
                "meta": {
                    "ticker": "AAPL",
                    "exchange": "NMS",
                    "retrieved_at": "2026-12-23T08:14:08+00:00",
                    "lookback_days": 30,
                    "source_diagnostics": [
                        {"source": "Yahoo Finance Search", "raw_retrieved_count": 14, "retained_count": 1},
                        {"source": "Google News RSS", "raw_retrieved_count": 25, "retained_count": 1},
                        {"source": "SEC EDGAR Filings", "raw_retrieved_count": 15, "retained_count": 0},
                    ],
                },
                "sentiment_overview": {
                    "overall_sentiment": "Neutral",
                    "net_sentiment_score": -0.5,
                    "retained_article_count": 2,
                    "unique_event_count": 2,
                    "counts": {"positive": 0, "neutral": 1, "negative": 1},
                    "percentages": {"positive": 0.0, "neutral": 50.0, "negative": 50.0},
                    "evidence_breakdown": {"full_article": 0, "snippet": 0, "headline_only": 2},
                },
                "official_announcements": [],
                "news_articles": [
                    {
                        "headline": "Apple (AAPL): iPhone, Wearables, and Mac Sales Beat Expectations Ahead of Major Launch Cycle",
                        "source_name": "Insider Monkey",
                        "source_url": "https://example.com/im",
                        "published_at": "2026-12-22T17:57:29+00:00",
                        "sentiment": "negative",
                        "evidence_level": "headline_only",
                        "summary": None,
                    },
                    {
                        "headline": "Micron Stock Jumps On $8.5 Billion Apple Supply Deal",
                        "source_name": "Investor's Business Daily",
                        "source_url": "https://example.com/ibd",
                        "published_at": "2026-12-16T21:21:00+00:00",
                        "sentiment": "neutral",
                        "evidence_level": "headline_only",
                        "summary": None,
                    },
                ],
                "conflicts_and_uncertainties": {
                    "conflict_count": 1,
                    "conflicts": [{
                        "conflict_type": "Potential factual discrepancy",
                        "exact_difference": "Reported figures differ across accounts ($8.5 Billion vs $8.5 billion).",
                        "factual_subject": "Reported financial figures",
                        "sources": [
                            {"claim": "Micron Stock Jumps On $8.5 Billion Apple Supply Deal", "sentiment": "neutral"},
                            {"claim": "3 reasons Apple's $8.5 billion Micron deal is great news", "sentiment": "neutral"},
                        ],
                    }],
                },
            },
        ),
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="risk",
            status="completed",
            report_content={
                "meta": {"currency": "USD", "latest_trading_date": "2026-12-21", "source_timestamps": {"market_data": "2026-12-23T08:14:09+00:00"}},
                "overall_risk_assessment": {
                    "category": "Moderate Risk",
                    "normalized_risk_score": 42.0,
                    "data_completeness_percent": 100.0,
                    "components": [{"pillar": "Historical Volatility", "status": "evaluated", "earned_points": 15.0, "max_points": 25.0, "rating": "Moderate", "detail": "22.14%"}],
                },
                "historical_volatility": {"annualized_volatility_percent": 22.14, "classification": "Moderate Volatility"},
                "maximum_drawdown": {"maximum_drawdown_percent": -8.92, "peak_date": "2026-11-27", "peak_price": 358.54, "trough_date": "2026-12-16", "trough_price": 326.57},
                "sector_and_business_risks": {
                    "risks": [
                        {"title": "Apple (AAPL): iPhone, Wearables, and Mac Sales Beat Expectations Ahead of Major Launch Cycle"},
                        {"title": "Apple (AAPL) Faces Trade Secret And Supplier Interference Countersuit"},
                    ]
                },
                "conflicting_findings": {
                    "conflict_count": 1,
                    "conflicts": [{"agents_involved": ["Fundamental Analysis Agent", "Technical Analysis Agent"], "agent_a_finding": "Healthy", "agent_b_finding": "Downward Trend"}],
                },
                "alternative_scenarios": {
                    "negative_scenario": {
                        "conditions": [
                            "Escalation of Business & Operational Risk (Apple (AAPL): iPhone, Wearables, and Mac Sales Beat Expectations Ahead of Major Launch Cycle).",
                            "Continuation of existing downward technical momentum and breakdown below support.",
                        ]
                    }
                },
            },
        ),
    ]
    for ex in execs:
        db_session.add(ex)
    db_session.commit()

    client_a = make_client(user_a)
    res = client_a.get(f"/api/research/{task.id}/report-export/preview")
    assert res.status_code == 200
    payload = res.json()

    assert payload["company_overview"]["exchange"] == "NASDAQ"
    assert payload["company_overview"]["fundamental_analysis_period"] == "FY 2023–2026 (4 annual periods)"
    assert payload["fundamental_analysis"]["roi_label"] == "Return on Long-Term Capital"
    justif = payload["fundamental_analysis"]["health_justification"]
    assert "limited short-term liquidity headroom" in justif
    assert "compact equity base" in justif
    assert "resilient liquidity" not in justif.lower()

    da_note = payload["technical_analysis"]["directional_reliability_note"]
    assert "61.33%" in da_note
    assert "150 historical rollouts" in da_note
    assert "coin-flip" not in da_note.lower()

    assert payload["news_sentiment"]["independent_source_count"] == 2
    assert "3 feeds queried" in payload["news_sentiment"]["source_coverage_summary"]
    assert payload["news_sentiment"]["significant_news"][0]["tone_evidence_display"] == "Uncertain (Stored: Negative) · Headline Only"

    cf = payload["conflicting_findings"]
    assert cf["has_direct_contradictions"] is False
    assert cf["has_cross_discipline_divergences"] is True
    assert len(cf["direct_contradictions"]) == 0

    neg_conds = " ".join(payload["risk_assessment"]["scenarios"]["negative_scenario"]["conditions"])
    assert "Sales Beat Expectations" not in neg_conds
    assert "breakdown below support" not in neg_conds.lower()
    assert "Countersuit" in neg_conds


def test_module8_infy_usd_statements_audit_roi_mirror_and_date_pseudo_conflict(db_session, isolated_users, make_client):
    """Generalized regression test verified via INFY: USD statement currency on NSE listing, audit classification, ROA==ROI guard, and date-format pseudo-conflict removal."""
    user_a, _ = isolated_users
    now = datetime(2026, 12, 22, 16, 32, tzinfo=timezone.utc)
    task = ResearchTask(
        user_id=user_a.id,
        company_name="Infosys Limited",
        ticker="INFY",
        market="NSE",
        analysis_period="1 Year",
        forecast_horizon=5,
        news_lookback_days=30,
        reporting_basis="annual",
        status="completed",
        created_at=now - timedelta(minutes=2),
        completed_at=now,
    )
    db_session.add(task)
    db_session.flush()

    execs = [
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="fundamental",
            status="completed",
            report_content={
                "meta": {"reporting_basis": "annual", "latest_period_label": "2026", "reporting_currency": "INR", "retrieved_at": "2026-12-22"},
                "company_overview": {"sector": "Technology", "industry": "Information Technology Services", "reporting_currency": "INR"},
                "revenue_and_earnings": {"trend": "consistently increasing", "unit": "USD Millions (except EPS)", "table": [{"year": 2026, "revenue": 20158.0, "revenue_yoy_growth_percent": 4.57}]},
                "profitability_analysis": {"unit": "Percentages (%) and USD Millions", "latest_metrics": {"gross_profit_margin_percent": 30.16, "net_profit_margin_percent": 16.44, "roe_percent": 33.85, "roa_percent": 20.1447, "roi_percent": 20.1447}},
                "debt_and_financial_stability": {"unit": "USD Millions (except ratios)", "latest_metrics": {"current_ratio": 1.98, "debt_to_equity_ratio": 0.10, "operating_cash_flow": 4039.0}},
                "peer_comparison": {"status": "unavailable", "commentary": "Target company is the sole designated representative for the Technology sector in this historical cohort; peer benchmark averages are unavailable."},
                "data_quality_audit": {
                    "quality_rating": "Caution: Data Inconsistencies Detected",
                    "company_level": {
                        "missing_values_count": 10,
                        "missing_values_details": [
                            {"field": "Market Cap(in B USD)", "year": 2026},
                            {"field": "Earning Per Share", "year": 2026},
                            {"field": "Free Cash Flow per Share", "year": 2026},
                            {"field": "Number of Employees", "year": 2026},
                            {"field": "Inflation Rate(in US)", "year": 2026},
                        ],
                    },
                },
                "overall_fundamental_assessment": {"financial_health_status": "Healthy", "verdict": "Strong Fundamental Health"},
            },
        ),
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="technical",
            status="completed",
            report_content={
                "meta": {"provider_symbol": "INFY.NS", "exchange": "NSI", "currency": "INR", "latest_actual_price": 1118.1, "latest_trading_date": "2026-12-22", "retrieval_timestamp": "2026-12-22T16:31:43+00:00"},
                "technical_signals": {"overall_trend": "Downward Trend", "rsi_condition": "Neutral", "plain_language": {"summary": "Bearish tilt."}},
                "volatility": {"latest_annualized_volatility": 37.58, "classification": "Unstable / High Volatility"},
                "forecast": {"status": "ready", "horizon": 5, "final_predicted_price": 1122.01, "expected_total_change_percent": 0.35, "final_predicted_date": "2026-12-30", "expected_direction": "Mixed (+0.35%)", "model_evaluation": {"summary": {"horizon_5d": {"samples": 150, "mape_percent": 3.03, "rmse_percent": 3.99, "directional_accuracy_percent": 50.0}}}},
                "historical_series": [{"date": "2026-12-22", "price": 1118.1, "volume": 7546780}],
            },
        ),
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="news",
            status="completed",
            report_content={
                "meta": {"ticker": "INFY", "exchange": "NSI", "retrieved_at": "2026-12-22T16:32:02+00:00", "lookback_days": 30},
                "sentiment_overview": {"overall_sentiment": "Positive", "net_sentiment_score": 0.5, "total_items_analyzed": 2, "counts": {"positive": 1, "neutral": 1, "negative": 0}, "percentages": {"positive": 50.0, "neutral": 50.0, "negative": 0.0}},
                "official_announcements": [
                    {"headline": "Infosys and TITAN Group Enter Strategic Collaboration", "source_name": "NSE India Official", "source_url": "https://nsearchives.nseindia.com/x.pdf", "published_at": "2026-12-08T15:27:54+00:00", "sentiment": "positive", "evidence_level": "official_filing"},
                ],
                "news_articles": [
                    {"headline": "Infosys and TITAN Group Sign Long-Term Agreement", "source_name": "InvestorsHub", "source_url": "https://example.com/ih", "published_at": "2026-12-08T12:00:50+00:00", "sentiment": "positive", "evidence_level": "headline_only"},
                ],
                "conflicts_and_uncertainties": {
                    "conflict_count": 1,
                    "conflicts": [{
                        "conflict_type": "Confirmed contradiction",
                        "exact_difference": "Reported timeline date differs (December 08, 2026 vs December 8, 2026).",
                        "sources": [
                            {"claim": "Infosys and TITAN announced collaboration December 08, 2026", "sentiment": "positive"},
                            {"claim": "Infosys and TITAN announced collaboration on December 8, 2026", "sentiment": "positive"},
                        ],
                    }],
                },
            },
        ),
        ResearchAgentExecution(
            task_id=task.id,
            user_id=user_a.id,
            agent_type="risk",
            status="completed",
            report_content={
                "meta": {"currency": "INR", "latest_trading_date": "2026-12-22", "source_timestamps": {"market_data": "2026-12-22T16:31:43+00:00"}},
                "overall_risk_assessment": {"category": "Moderate Risk", "normalized_risk_score": 58.5, "data_completeness_percent": 100.0, "components": [{"pillar": "Sector & Business Risk (News)", "status": "evaluated", "earned_points": 3.0, "max_points": 15.0, "rating": "Moderate", "detail": "Identified 1 sector/business risk signal."}]},
                "historical_volatility": {"annualized_volatility_percent": 32.95, "classification": "Moderate Volatility"},
                "maximum_drawdown": {"maximum_drawdown_percent": -40.43, "peak_date": "2026-01-16", "peak_price": 1616.97, "trough_date": "2026-07-01", "trough_price": 963.23},
                "sector_and_business_risks": {"risks": [{"title": "1 factual conflict group(s) within news sources"}]},
                "conflicting_findings": {"conflict_count": 0, "conflicts": []},
                "alternative_scenarios": {"negative_scenario": {"conditions": ["Persistence of Incomplete Financial Statement Metrics (Company Data Audit: 20 missing field(s))."]}},
            },
        ),
    ]
    for ex in execs:
        db_session.add(ex)
    db_session.commit()

    client_a = make_client(user_a)
    payload = client_a.get(f"/api/research/{task.id}/report-export/preview").json()
    fa = payload["fundamental_analysis"]
    assert fa["currency"] == "USD"
    assert fa["roi_percent"] is None
    assert fa["missing_core_count"] == 0
    assert fa["missing_optional_count"] == 2
    assert "sole designated representative" not in fa["peer_comparison"]["note"].lower()
    assert payload["conflicting_findings"]["has_direct_contradictions"] is False
    assert "1 headline-only record(s)" in payload["executive_summary"]["paragraph_2"]
    assert "analytical model interpretation" in fa["health_justification"]
    assert "0 missing core financial statement fields" in fa["health_justification"]
    assert "Distinct from that trailing indicator state, the forward" in payload["executive_summary"]["paragraph_1"]
    assert any(lim["area"] == "Headline-Only News Evidence" and "1 retained" in lim["detail"] for lim in payload["data_limitations"]["limitations"])

    md = render_markdown_text(payload)
    pdf_txt = _decompress_pdf_streams(render_pdf_bytes(payload))
    assert "USD 4,039.0M" in md and "USD 4,039.0M" in pdf_txt
    assert "INR 4,039.0M" not in md and "INR 4,039.0M" not in pdf_txt
    assert "Ended Unavailable" not in md and "Ended Unavailable" not in pdf_txt
    assert "Company Data Audit: 20 missing" not in md and "Company Data Audit: 20 missing" not in pdf_txt
    assert "Risk Assessment evaluates downside" in md
    assert "Statement Audit & Missing Financial Fields" in md


def test_pdf_all_paragraphs_and_bullets_justified_and_headings_left(db_session, isolated_users, monkeypatch):
    from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
    from reportlab.platypus import Paragraph, Table as RLTable
    from app.services import research_report_generator as gen_mod

    orig_build = gen_mod.SimpleDocTemplate.build
    captured_story = []

    def spy_build(self, flowables, **kwargs):
        captured_story.extend(flowables)
        return orig_build(self, flowables, **kwargs)

    monkeypatch.setattr(gen_mod.SimpleDocTemplate, "build", spy_build)

    user_a, _ = isolated_users
    task = _seed_tcs_session(db_session, user_a.id, price=4125.5, npm=19.8, with_conflict=True)
    execs = db_session.query(ResearchAgentExecution).filter(ResearchAgentExecution.task_id == task.id).all()
    payload = build_module8_report_payload(task, execs, selected_findings=OPTIONAL_FINDING_KEYS)
    pdf_bytes = render_pdf_bytes(payload)
    assert len(pdf_bytes) > 5000

    body_checked = 0
    heading_checked = 0
    for fl in captured_story:
        if isinstance(fl, Paragraph):
            sname = fl.style.name
            if sname in {"ELBody", "ELBullet", "ELCallout"}:
                assert fl.style.alignment == TA_JUSTIFY, f"{sname} must use TA_JUSTIFY"
                body_checked += 1
            elif sname in {"ELTitle", "ELCompany", "ELH2", "ELH3", "ELH3Split"}:
                assert fl.style.alignment == TA_LEFT, f"Heading {sname} must use TA_LEFT"
                heading_checked += 1
        elif isinstance(fl, gen_mod._SectionHeaderRule):
            assert fl.para.style.alignment == TA_LEFT
            heading_checked += 1
        elif isinstance(fl, RLTable):
            for r in getattr(fl, "_cellvalues", []):
                for cell in r:
                    if isinstance(cell, Paragraph) and cell.style.name != "ELCallout":
                        assert cell.style.alignment == TA_LEFT

    assert body_checked >= 15
    assert heading_checked >= 6
