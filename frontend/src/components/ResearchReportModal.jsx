import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Download,
  FileCode2,
  FileText,
  LoaderCircle,
  Lock,
  Sparkles,
  X,
} from 'lucide-react';
import api from '../services/api';

const OPTIONAL_FINDINGS = [
  {
    key: 'company_overview',
    label: 'Company Overview',
    desc: 'Company metadata, exchange, sector, stock price, and session analysis windows.',
  },
  {
    key: 'executive_summary',
    label: 'Detailed AI Executive Summary',
    desc: 'Two-paragraph AI-generated synthesis covering fundamentals, technicals, sentiment, risk, and caveats.',
  },
  {
    key: 'fundamental_analysis',
    label: 'Fundamental Analysis',
    desc: 'Financial health classification, revenue trends, profitability, liquidity, leverage, and cash generation.',
  },
  {
    key: 'technical_analysis',
    label: 'Technical Analysis',
    desc: 'Trend classification, moving averages, RSI, MACD, volatility, and trading-day forecast.',
  },
  {
    key: 'news_sentiment',
    label: 'News and Sentiment Summary',
    desc: 'Positive, Negative, and Neutral sentiment distribution, net score, and key corporate developments.',
  },
  {
    key: 'risk_assessment',
    label: 'Risk Assessment',
    desc: 'Historical volatility, maximum drawdown, financial and sector risks, and scenario analysis.',
  },
  {
    key: 'conflicting_findings',
    label: 'Conflicting Findings',
    desc: 'Cross-discipline alignment review and source-level factual differences across stored session evidence.',
  },
];

const CORE_REPORT_SECTIONS = [
  'Data Limitations and Uncertainty',
  'Inline Source Links & IST Timestamps',
];

const ALL_FINDING_KEYS = OPTIONAL_FINDINGS.map((f) => f.key);

const fmtTs = (value) => {
  if (!value) return '—';
  const d = new Date(value);
  return isNaN(d.getTime())
    ? String(value)
    : d.toLocaleString(undefined, {
        day: '2-digit',
        month: 'short',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
};

const extractFilename = (headers, fallback) => {
  const explicit = headers?.['x-export-filename'] || headers?.['X-Export-Filename'];
  if (explicit) return String(explicit).trim();
  const disp = headers?.['content-disposition'] || headers?.['Content-Disposition'] || '';
  const match = /filename="?([^";]+)"?/i.exec(disp);
  return match?.[1] ? match[1].trim() : fallback;
};

export default function ResearchReportModal({ session, onClose, onDownloadConfirmed }) {
  const initialCount = Number(session?.report_download_count || 0);
  const initialFindings = Array.isArray(session?.last_report_findings)
    ? session.last_report_findings
    : ALL_FINDING_KEYS;
  const initialFormat = session?.last_report_format === 'markdown' ? 'markdown' : 'pdf';

  const [stage, setStage] = useState(initialCount > 0 ? 'confirm' : 'checklist');
  const [downloadCount, setDownloadCount] = useState(initialCount);
  const [lastDownloadedAt, setLastDownloadedAt] = useState(session?.last_report_downloaded_at || null);
  const [selectedFindings, setSelectedFindings] = useState(() => new Set(initialFindings));
  const [exportFormat, setExportFormat] = useState(initialFormat);
  const [userEdited, setUserEdited] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!session?.id) return;
    let active = true;
    api
      .get(`/research/${session.id}/report-export/status`)
      .then(({ data }) => {
        if (!active || !data) return;
        const cnt = Number(data.download_count || 0);
        setDownloadCount(cnt);
        setLastDownloadedAt(data.last_downloaded_at || null);
        if (!userEdited) {
          if (Array.isArray(data.last_selected_findings)) {
            setSelectedFindings(new Set(data.last_selected_findings));
          }
          if (data.last_export_format === 'markdown' || data.last_export_format === 'pdf') {
            setExportFormat(data.last_export_format);
          }
        }
      })
      .catch(() => {
        // Row metadata already provides fallback state
      });
    return () => {
      active = false;
    };
  }, [session?.id]);

  if (!session) return null;

  const toggleFinding = (key) => {
    setUserEdited(true);
    setError('');
    setSelectedFindings((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const orderedSelected = ALL_FINDING_KEYS.filter((k) => selectedFindings.has(k));

  const formatApiError = (detail, fallback) => {
    if (!detail) return fallback;
    if (typeof detail === 'string') return detail;
    if (typeof detail === 'object') {
      const baseMsg = detail.message || detail.title || fallback;
      const missing = Array.isArray(detail.incomplete_analyses)
        ? detail.incomplete_analyses.map((x) => `${x.label || x.agent} (${x.status})`).join(', ')
        : '';
      const heading = detail.title ? `${detail.title}: ` : '';
      return missing ? `${heading}${baseMsg} Incomplete: ${missing}.` : `${heading}${baseMsg}`;
    }
    return fallback;
  };

  const handleGenerateAndDownload = async (e) => {
    e.preventDefault();
    if (submitting) return;
    setSubmitting(true);
    setError('');

    try {
      const resp = await api.post(
        `/research/${session.id}/report-export/download`,
        {
          selected_findings: orderedSelected,
          export_format: exportFormat,
        },
        { responseType: 'blob' },
      );

      const blob = resp.data;
      if (!(blob instanceof Blob) || blob.size === 0) {
        throw new Error('Generated report file was empty.');
      }

      const exportToken = resp.headers?.['x-export-token'] || resp.headers?.['X-Export-Token'];
      if (!exportToken) {
        throw new Error('Export confirmation token was missing from server response.');
      }

      const ext = exportFormat === 'markdown' ? 'md' : 'pdf';
      const fallbackName = `EquityLens_${session.ticker || 'STOCK'}_Research_Report.${ext}`;
      const fileName = extractFilename(resp.headers, fallbackName);

      // Initiate browser download first; confirm tracking only after dispatch succeeds
      const blobUrl = window.URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = blobUrl;
      anchor.download = fileName;
      anchor.style.display = 'none';
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      window.setTimeout(() => window.URL.revokeObjectURL(blobUrl), 1500);

      const { data: confirmed } = await api.post(`/research/${session.id}/report-export/confirm`, {
        export_token: exportToken,
      });

      onDownloadConfirmed?.(confirmed);
      onClose();
    } catch (err) {
      let message = err?.message || 'Unable to generate research report right now.';
      if (err?.response?.data instanceof Blob) {
        try {
          const text = await err.response.data.text();
          const parsed = JSON.parse(text);
          if (parsed?.detail) message = formatApiError(parsed.detail, message);
        } catch {
          // Retain fallback error message
        }
      } else if (err?.response?.data?.detail) {
        message = formatApiError(err.response.data.detail, message);
      }
      setError(message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={() => !submitting && onClose()}>
      <div className="report-modal module8-report-modal" onClick={(e) => e.stopPropagation()}>
        <button
          type="button"
          className="modal-close"
          onClick={onClose}
          disabled={submitting}
          aria-label="Close"
        >
          <X size={20} />
        </button>

        <div className="eyebrow">MODULE 8 · RESEARCH REPORT EXPORT</div>
        <h2 style={{ margin: '6px 0 4px' }}>
          {stage === 'confirm' ? 'Report Already Downloaded' : 'Generate Research Report'}
        </h2>
        <p className="muted-caption" style={{ marginBottom: 14 }}>
          Session: <strong>{session.company_name || session.ticker}</strong> ({session.ticker} · {session.market})
        </p>

        {error && <div className="alert error">{error}</div>}

        {stage === 'confirm' ? (
          <div className="m8-confirm-box">
            <p className="m8-confirm-text">
              You have already downloaded a report for this research session. Would you like to generate and download another version?
            </p>
            <div className="m8-confirm-meta">
              <span>Downloads recorded: <strong>{downloadCount}</strong></span>
              <span>Last confirmed: <strong>{fmtTs(lastDownloadedAt)}</strong></span>
            </div>
            <div className="sr-modal-footer">
              <button type="button" className="subtle-btn" onClick={onClose}>
                No
              </button>
              <button
                type="button"
                className="primary-btn"
                onClick={() => setStage('checklist')}
              >
                Yes
              </button>
            </div>
          </div>
        ) : (
          <form onSubmit={handleGenerateAndDownload}>
            <div className="m8-section-head">
              <span className="sr-section-label">Optional Findings to Include ({orderedSelected.length}/7 selected)</span>
            </div>

            <div className="m8-checklist">
              {OPTIONAL_FINDINGS.map((item) => {
                const checked = selectedFindings.has(item.key);
                return (
                  <label
                    key={item.key}
                    className={`m8-check-item ${checked ? 'selected' : ''}`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleFinding(item.key)}
                    />
                    <div className="m8-check-copy">
                      <strong>{item.label}</strong>
                      <span>{item.desc}</span>
                    </div>
                  </label>
                );
              })}
            </div>

            <div className="m8-core-box">
              <div className="m8-core-title">
                <Lock size={13} /> Included in Every Report
              </div>
              <div className="m8-core-pills">
                {CORE_REPORT_SECTIONS.map((title) => (
                  <span key={title} className="m8-core-pill">
                    <CheckCircle2 size={12} /> {title}
                  </span>
                ))}
              </div>
            </div>

            <div className="m8-format-section">
              <span className="sr-section-label">Export Format</span>
              <div className="m8-format-options">
                <button
                  type="button"
                  className={`m8-format-card ${exportFormat === 'pdf' ? 'selected' : ''}`}
                  onClick={() => {
                    setUserEdited(true);
                    setExportFormat('pdf');
                  }}
                >
                  <FileText size={16} />
                  <div>
                    <strong>PDF Document (.pdf)</strong>
                    <span>Multi-page formatted research report</span>
                  </div>
                </button>
                <button
                  type="button"
                  className={`m8-format-card ${exportFormat === 'markdown' ? 'selected' : ''}`}
                  onClick={() => {
                    setUserEdited(true);
                    setExportFormat('markdown');
                  }}
                >
                  <FileCode2 size={16} />
                  <div>
                    <strong>Markdown (.md)</strong>
                    <span>Structured plain-text report</span>
                  </div>
                </button>
              </div>
            </div>

            <div className="sr-modal-footer">
              <button type="button" className="subtle-btn" onClick={onClose} disabled={submitting}>
                Cancel
              </button>
              <button type="submit" className="primary-btn" disabled={submitting}>
                {submitting ? (
                  <>
                    <LoaderCircle className="spin" size={16} /> Generating…
                  </>
                ) : (
                  <>
                    <Download size={16} /> Generate &amp; Download <Sparkles size={14} />
                  </>
                )}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
