from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.services.fundamental_analysis import FundamentalAnalysisAgent
from app.services.news_sentiment import NewsSentimentService, news_sentiment_service
from app.services.risk_analysis import RiskAnalysisService
from app.services.supervisor_graph import SupervisorGraphService, _is_permanent_error
from app.services.technical_analysis import TechnicalAnalysisService
from tests.test_module7_risk_analysis import (
    _healthy_fundamental,
    _make_price_frame,
    _news_report,
    _technical_report,
)
from tests.test_module8_langgraph_supervisor import _fake_fundamental, _fake_news, _fake_technical


# ---------------------------------------------------------------------------
# 1. Fundamental Analysis: Peer Isolation, Audit Separation, ROI vs ROA, Tree Path
# ---------------------------------------------------------------------------
def test_fundamental_non_dataset_excludes_unrelated_mixed_industry_peers():
    agent = FundamentalAnalysisAgent()
    live_df = pd.DataFrame([
        {
            "Year": 2025,
            "PeriodLabel": "2025",
            "PeriodOrder": 2025,
            "Company": "INFY",
            "Category": "Technology",
            "Revenue": 19200.0,
            "Gross Profit": 5800.0,
            "Net Income": 3100.0,
            "Earning Per Share": None,
            "EBITDA": 4500.0,
            "Share Holder Equity": 10500.0,
            "Cash Flow from Operating": 3600.0,
            "Cash Flow from Investing": -400.0,
            "Cash Flow from Financial Activities": -2200.0,
            "Current Ratio": 2.3,
            "Debt/Equity Ratio": 0.12,
            "ROE": 29.5,
            "ROA": 18.2,
            "ROI": 26.4,
            "Net Profit Margin": 16.1,
            "Market Cap(in B USD)": None,
            "Free Cash Flow per Share": None,
            "Number of Employees": None,
            "Inflation Rate(in US)": None,
        }
    ])

    peer_res = agent.analyze_peer_comparison("INFY", live_df, is_dataset=False)
    peer_names = {p["company"] for p in peer_res["peers"]}
    assert peer_res["status"] == "unavailable"
    assert peer_names == {"INFY"}
    assert "AIG" not in peer_names and "BCS" not in peer_names and "MCD" not in peer_names
    assert all(v is None for v in peer_res["benchmarks"].values())
    assert "unavailable" in peer_res["commentary"].lower()


def test_fundamental_audit_separates_core_from_optional_metadata_macro():
    agent = FundamentalAnalysisAgent()
    rows = []
    for yr in (2022, 2023, 2024, 2025):
        rows.append({
            "Year": yr,
            "Company": "INFY",
            "Category": "Technology",
            "Revenue": 18000.0,
            "Gross Profit": 5500.0,
            "Net Income": 3000.0,
            "EBITDA": 4200.0,
            "Share Holder Equity": 10000.0,
            "Cash Flow from Operating": 3400.0,
            "Cash Flow from Investing": -300.0,
            "Cash Flow from Financial Activities": -1800.0,
            "Current Ratio": 2.2,
            "Debt/Equity Ratio": 0.1,
            "ROE": 30.0,
            "ROA": 18.0,
            "Net Profit Margin": 16.6,
            # Optional/metadata/macro unavailable on Yahoo statements
            "Earning Per Share": None,
            "ROI": 26.0,
            "Free Cash Flow per Share": None,
            "Return on Tangible Equity": 30.0,
            "Market Cap(in B USD)": None,
            "Number of Employees": None,
            "Inflation Rate(in US)": None,
        })
    live_df = pd.DataFrame(rows)
    audit = agent.detect_missing_and_inconsistent_data(live_df, {"current_price": 18.5}, company_symbol="INFY", is_dataset=False)
    comp = audit["company_level"]
    assert comp["missing_core_values_count"] == 0
    assert comp["missing_values_count"] == 0
    assert comp["missing_optional_count"] == 8  # EPS + FCF/share across 4 yrs
    assert comp["missing_metadata_count"] == 8  # Market Cap + Employees across 4 yrs
    assert comp["missing_macro_count"] == 4     # US Inflation across 4 yrs
    assert comp["quality_rating"] == "High Data Integrity"


def test_fundamental_live_roi_not_duplicated_from_roa_and_tree_path_exact():
    agent = FundamentalAnalysisAgent()
    # Verify Yahoo extraction computes distinct ROI = Net Income / (LT Debt + Equity)
    cols = [pd.Timestamp("2025-03-31")]
    inc = pd.DataFrame({"2025": [1000e6, 250e6]}, index=["Total Revenue", "Net Income"])
    inc.columns = cols
    bs = pd.DataFrame({"2025": [1000e6, 2000e6, 500e6, 400e6, 200e6]}, index=[
        "Stockholders Equity", "Total Assets", "Total Debt", "Current Assets", "Current Liabilities"
    ])
    bs.columns = cols
    cf = pd.DataFrame({"2025": [300e6]}, index=["Operating Cash Flow"])
    cf.columns = cols

    fake_tkr = MagicMock()
    fake_tkr.financials = inc
    fake_tkr.balance_sheet = bs
    fake_tkr.cashflow = cf
    fake_tkr.info = {"sector": "Technology"}

    with patch("yfinance.Ticker", return_value=fake_tkr):
        df = agent._retrieve_live_financial_records("INFY", "NSE", quarterly=False)

    assert len(df) == 1
    row = df.iloc[0]
    assert row["ROA"] == 12.5       # 250 / 2000 * 100
    assert row["ROI"] == 16.6667    # 250 / (1000 + 500) * 100 != ROA!
    assert row["ROA"] != row["ROI"]

    ml = agent.predict_financial_health({
        "Net Profit Margin": 12.0,
        "ROE": 15.0,
        "ROA": 3.0,          # <= 4.33 branch
        "Current Ratio": 1.2, # > 1.02 branch
        "Debt/Equity Ratio": 0.5,  # <= 0.98 branch -> Moderate Risk
        "Cash Flow from Operating": 500.0,
    })
    assert ml["status"] == "success"
    assert ml["predicted_class"] == "Moderate Risk"
    assert "probability_interpretation" in ml
    assert any(r["feature"] == "Current Ratio" for r in ml["decision_path_rules"])


# ---------------------------------------------------------------------------
# 2. Technical Analysis: Trend Consistency & Mixed Forecast Threshold Transparency
# ---------------------------------------------------------------------------
def test_technical_downward_trend_does_not_claim_recent_trend_improving():
    row = pd.Series({
        "price": 1400.0,
        "sma_20": 1460.0,   # lagging SMA20 > SMA50
        "sma_50": 1450.0,
        "sma_200": 1520.0,
        "ema_12": 1420.0,
        "ema_26": 1440.0,
        "rsi_14": 42.0,
        "macd_line": -8.0,
        "macd_signal": -3.0,
        "macd_histogram": -5.0,
    })
    vol_info = {"latest_annualized_volatility": 22.0, "is_stable": True, "classification": "Relatively Stable"}
    sigs = TechnicalAnalysisService.identify_technical_signals(row, vol_info, {"latest_crossover": None})
    assert sigs["overall_trend"] == "Downward Trend"
    assert sigs["trend_direction"] == "Downward trend"
    assert "improving" not in sigs["plain_language"]["moving_average_trend"].lower()
    assert len(sigs["signal_breakdown"]) >= 6
    assert "scoring_rule_explanation" in sigs


def test_technical_small_positive_forecast_classified_mixed_with_threshold_note():
    svc = TechnicalAnalysisService()
    prices = [100.0 + (i * 0.02) for i in range(220)]
    vol_info = svc.classify_volatility_and_horizon(pd.Series([18.0]))
    assert vol_info["measurement_period"] == "Trailing 20 trading days"
    with patch.object(svc, "_predict_single_step", return_value=0.07):  # +0.35% over 5 days
        fc = svc.generate_recursive_forecast(
            prices=pd.Series(prices).to_numpy(dtype=float),
            latest_trading_date="2026-12-15",
            horizon=5,
            vol_info=vol_info,
            market="NSE",
        )
    assert fc["status"] == "ready"
    assert fc["forecast_outlook"] == "Mixed"
    assert "±0.75%" in fc["outlook_threshold_note"]


# ---------------------------------------------------------------------------
# 3. News & Sentiment: Equivalent Dates Normalization, Procedural Filings, Counts
# ---------------------------------------------------------------------------
def test_news_equivalent_date_formats_do_not_trigger_false_conflicts():
    svc = news_sentiment_service
    aliases = svc._build_company_aliases({"ticker": "INFY", "company_name": "Infosys Limited"})
    dt = datetime.now(timezone.utc) - timedelta(days=1)

    equiv_items = [
        {
            "headline": "Infosys board approves strategic AI delivery center opening",
            "description": "Infosys confirmed operations commence on December 08, 2026 at the new hub.",
            "source_name": "BSE India Official",
            "source_url": "https://example.com/bse1",
            "published_dt": dt,
            "published_display": "Yesterday",
            "item_type": "official_announcement",
            "event_category": "Official Disclosures",
            "sentiment": "positive",
            "evidence_level": "official_filing",
            "headline_only": False,
            "url_missing": False,
        },
        {
            "headline": "Infosys board approves strategic AI delivery center opening",
            "description": "Launch scheduled for December 8, 2026 according to exchange intimation.",
            "source_name": "Economic Times",
            "source_url": "https://example.com/et1",
            "published_dt": dt,
            "published_display": "Yesterday",
            "item_type": "official_announcement",
            "event_category": "Official Disclosures",
            "sentiment": "positive",
            "evidence_level": "snippet",
            "headline_only": False,
            "url_missing": False,
        },
    ]
    res_same = svc.detect_conflicts_and_uncertainties(equiv_items, [], aliases)
    assert res_same["conflict_count"] == 0

    # Genuine date discrepancy MUST still be flagged
    diff_items = [
        equiv_items[0],
        {
            **equiv_items[1],
            "description": "Launch scheduled for December 15, 2026 according to report.",
        },
    ]
    res_diff = svc.detect_conflicts_and_uncertainties(diff_items, [], aliases)
    assert res_diff["conflict_count"] == 1
    assert res_diff["conflicts"][0]["factual_subject"] == "Reported event / timeline date"


def test_news_routine_exchange_filings_not_labeled_regulatory_actions():
    svc = news_sentiment_service
    np_evt = svc.classify_corporate_event(
        "Newspaper Advertisement - Publication of Financial Results under Regulation 47 of SEBI (LODR)",
        "Copy of newspaper publication of Q3 financial statements.",
        item_type="official_announcement",
    )
    esop_evt = svc.classify_corporate_event(
        "Allotment of equity shares under ESOP under SEBI Regulations",
        "Routine allotment of shares to employees.",
        item_type="official_announcement",
    )
    assert np_evt["event_category"] == "Official Disclosures"
    assert np_evt["event_subtype"] == "Routine Statutory / Exchange Filing"
    assert esop_evt["event_category"] == "Official Disclosures"


# ---------------------------------------------------------------------------
# 4. Risk Analysis: Missing Audit Cells Never Inflate Score + Neutral Consistency
# ---------------------------------------------------------------------------
def test_risk_excludes_audit_missing_from_financial_score_and_fixes_neutral_text():
    svc = RiskAnalysisService()
    prices = [100.0 - i * 0.25 for i in range(30)]
    pp = {"frame": _make_price_frame(prices), "currency": "USD", "latest_trading_date": datetime.now(timezone.utc).strftime("%Y-%m-%d")}

    clean_fund = _healthy_fundamental()
    clean_fund["data_quality_audit"]["company_level"]["missing_values_count"] = 0

    gapped_fund = _healthy_fundamental()
    gapped_fund["data_quality_audit"]["company_level"]["missing_values_count"] = 20
    gapped_fund["data_quality_audit"]["company_level"]["missing_core_values_count"] = 0
    gapped_fund["data_quality_audit"]["company_level"]["missing_optional_count"] = 8

    rep_clean = svc.analyze_stock("INFY", "NSE", fundamental_report=clean_fund, technical_report=_technical_report("Downward Trend", "Mixed"), news_report=_news_report("Neutral"), price_payload=pp)
    rep_gapped = svc.analyze_stock("INFY", "NSE", fundamental_report=gapped_fund, technical_report=_technical_report("Downward Trend", "Mixed"), news_report=_news_report("Neutral"), price_payload=pp)

    assert all(r.get("key") != "audit_missing" for r in rep_gapped["financial_risks"]["risks"])
    assert rep_gapped["overall_risk_assessment"]["normalized_risk_score"] == rep_clean["overall_risk_assessment"]["normalized_risk_score"]
    assert rep_gapped["missing_or_outdated_info"]["has_metric_gaps"] is True
    neu_text = " ".join(rep_gapped["alternative_scenarios"]["neutral_scenario"]["conditions"])
    assert "Sideways price consolidation (Downward Trend)" not in neu_text


# ---------------------------------------------------------------------------
# 5. LangGraph Supervisor: Prerequisite Output Validation & Transient Error Retry
# ---------------------------------------------------------------------------
def test_supervisor_validates_prerequisites_before_risk_and_retries_broad_transient_errors():
    # Even if a pre-populated completed report exists with wrong ticker, planner rejects it -> Risk becomes unavailable
    risk_called = {"flag": False}
    svc = SupervisorGraphService(
        agent_runners={
            "risk": lambda st: risk_called.__setitem__("flag", True) or {},
        }
    )
    out = svc.run({
        "research_session_id": "bad-prereq",
        "user_id": "u1",
        "stock_symbol": "AAPL",
        "company_name": "Apple Inc",
        "exchange": "NASDAQ",
        "selected_agents": ["fundamental", "technical", "risk"],
        "agent_statuses": {"fundamental": "completed", "technical": "completed", "risk": "pending"},
        "agent_results": {
            "fundamental": _fake_fundamental("AAPL"),
            "technical": _fake_technical("WRONG"),  # invalid wrong ticker!
        },
        "retry_counts": {},
    })
    assert risk_called["flag"] is False
    assert out["agent_statuses"]["risk"] == "unavailable"

    # Overbroad keywords like 'empty' or 'not found' inside transient RuntimeError / TimeoutError MUST still retry!
    assert _is_permanent_error(RuntimeError("Upstream HTTP 503: response body empty")) is False
    assert _is_permanent_error(TimeoutError("Host not found during temporary DNS timeout")) is False
    assert _is_permanent_error(LookupError("Ticker XYZ not found")) is True

    calls = {"n": 0}

    def _flaky_empty_msg(st):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Upstream feed returned empty response during 503 blip")
        return _fake_news("AAPL")

    svc_retry = SupervisorGraphService(
        agent_runners={
            "fundamental": lambda st: _fake_fundamental("AAPL"),
            "news": _flaky_empty_msg,
        }
    )
    out_r = svc_retry.run({
        "research_session_id": "retry-empty",
        "user_id": "u1",
        "stock_symbol": "AAPL",
        "company_name": "Apple Inc",
        "exchange": "NASDAQ",
        "selected_agents": ["fundamental", "news"],
        "agent_statuses": {"fundamental": "pending", "news": "pending"},
        "retry_counts": {},
        "max_retries": 1,
    })
    assert calls["n"] == 2
    assert out_r["retry_counts"]["news"] == 1
    assert out_r["final_report_status"] == "completed"
    # Consolidated report exposes missing_or_unavailable_information.data_completeness_gaps cleanly
    assert "data_completeness_gaps" in out_r["final_report"]["missing_or_unavailable_information"]


# ---------------------------------------------------------------------------
# 6. Live-Data-Only Fundamental Analysis Architecture (AAPL, KO, INFY, TCS)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "company_name,ticker,market,expected_stmt_curr",
    [
        ("Apple Inc.", "AAPL", "NASDAQ", "USD"),
        ("The Coca-Cola Company", "KO", "NYSE", "USD"),
        ("Infosys Limited", "INFY", "NSE", "USD"),
        ("Tata Consultancy Services Limited", "TCS", "NSE", "INR"),
    ],
)
def test_fundamental_uses_live_data_only_across_dataset_and_non_dataset_stocks(
    company_name, ticker, market, expected_stmt_curr
):
    agent = FundamentalAnalysisAgent()

    with patch.object(
        agent,
        "get_company_records",
        side_effect=AssertionError("Training CSV get_company_records() MUST NOT be called during run_analysis()"),
    ):
        report = agent.run_analysis(
            company_name=company_name,
            ticker=ticker,
            market=market,
            reporting_basis="annual",
        )

    meta = report["meta"]
    assert meta["is_dataset_company"] is False
    assert "Yahoo Finance Live Annual Statements" == meta["dataset_source"]
    assert meta["financial_data_provider"] == "Yahoo Finance (yfinance)"
    assert meta["latest_financial_year"] >= 2024
    assert meta["latest_period_end_date"] is not None
    assert meta["retrieved_at"] is not None
    assert meta["reporting_currency"] == expected_stmt_curr
    assert meta["ml_live_features_calculated"] is True

    ml = report["ml_financial_health_classification"]
    assert ml["status"] == "success"
    assert ml["features_source"] == "Live Yahoo Finance Financial Statements"
    assert ml["live_features_calculated"] is True
    assert ml["period_end_date_used"] == meta["latest_period_end_date"]
    assert ml["predicted_class"] in {"Healthy", "Moderate Risk", "High Risk"}
    assert len(ml["input_features"]) == 6

    # Peer comparison must never inject unrelated CSV companies (AIG/BCS/MCD/PCG)
    peers = report["peer_comparison"]
    assert peers["status"] == "unavailable"
    assert {p["company"] for p in peers["peers"]} == {ticker}
    assert all(v is None for v in peers["benchmarks"].values())


def test_fundamental_live_failure_never_falls_back_to_training_csv():
    agent = FundamentalAnalysisAgent()

    with (
        patch.object(
            agent,
            "_retrieve_live_financial_records",
            side_effect=RuntimeError("Yahoo Finance live statements HTTP 503"),
        ),
        patch.object(
            agent,
            "get_company_records",
            side_effect=AssertionError("CSV fallback attempted on live retrieval failure!"),
        ),
    ):
        with pytest.raises(ValueError, match="Training-dataset fallback is disabled"):
            agent.run_analysis(
                company_name="Apple Inc.",
                ticker="AAPL",
                market="NASDAQ",
                reporting_basis="annual",
            )
