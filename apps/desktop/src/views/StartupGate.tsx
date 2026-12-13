import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Download, Loader2, X } from "lucide-react";
import { Locale } from "../lib/i18n";
import {
  getModelStatus,
  isTauriEnv,
  onModelProgress,
  onModelsFinished,
  startModelDownload,
  type ModelProgress,
  type ModelStatusReport,
} from "../lib/platform";

const GB = 1e9;

function gb(bytes: number): string {
  return (bytes / GB).toFixed(2) + " GB";
}

function speed(bytesPerSecond: number): string {
  if (!bytesPerSecond) return "";
  return (bytesPerSecond / 1e6).toFixed(1) + " MB/s";
}

/**
 * First-run gate: blocks the workspace until the required model components are
 * on disk, with a live download progress bar fed by `models:progress` events.
 * Renders children untouched as soon as provisioning is complete (or in a
 * plain browser, where the Tauri backend does not exist).
 */
export function StartupGate({
  locale,
  children,
}: {
  locale: Locale;
  children: ReactNode;
}) {
  const zh = locale === "zh";
  const [status, setStatus] = useState<ModelStatusReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<ModelProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [skipped, setSkipped] = useState(false);

  const refresh = useCallback(async () => {
    const next = await getModelStatus();
    setStatus(next);
    setLoading(false);
  }, []);

  useEffect(() => {
    if (!isTauriEnv()) {
      setLoading(false);
      setSkipped(true);
      return;
    }
    void refresh();
    let stopProgress: (() => void) | undefined;
    let stopFinished: (() => void) | undefined;
    void onModelProgress((p) => setProgress(p)).then((fn) => {
      stopProgress = fn;
    });
    void onModelsFinished((r) => {
      setBusy(false);
      if (!r.ok && r.error) setError(r.error);
      void refresh();
    }).then((fn) => {
      stopFinished = fn;
    });
    return () => {
      stopProgress?.();
      stopFinished?.();
    };
  }, [refresh]);

  const missing = (status?.components ?? []).filter((c) => c.required && !c.ready);
  const missingBytes = missing.reduce((sum, c) => sum + c.size_bytes, 0);
  const percent =
    progress && progress.total_bytes > 0
      ? Math.min(100, (progress.downloaded_bytes / progress.total_bytes) * 100)
      : 0;

  const begin = async () => {
    if (!status) return;
    setError(null);
    setBusy(true);
    try {
      await startModelDownload(
        status.components.filter((c) => c.required).map((c) => c.id),
      );
    } catch (e) {
      setBusy(false);
      setError(String(e));
    }
  };

  if (shouldPassThrough(skipped, loading, status)) return <>{children}</>;

  return (
    <div className="startup-gate">
      <div className="startup-card">
        <div className="startup-head">
          <span className="startup-mark">
            <Download size={18} />
          </span>
          <div className="startup-titles">
            <div className="startup-title">
              {zh ? "需要下载模型" : "Model download required"}
            </div>
            <div className="startup-sub">
              {zh
                ? `${missing.length} 个组件 · ${gb(missingBytes)}`
                : `${missing.length} components · ${gb(missingBytes)}`}
            </div>
          </div>
          <button
            type="button"
            className="lc-icon-btn"
            title={zh ? "稍后设置" : "Later"}
            onClick={() => setSkipped(true)}
          >
            <X size={14} />
          </button>
        </div>

        <div className="startup-list">
          {(status?.components ?? [])
            .filter((c) => c.required)
            .map((c) => (
              <div className="startup-row" key={c.id}>
                <span
                  className={`startup-dot ${c.ready ? "is-ready" : "is-missing"}`}
                />
                <span className="startup-row-name">{c.label}</span>
                <span className="startup-row-size">
                  {c.ready ? "✓" : gb(c.size_bytes)}
                </span>
              </div>
            ))}
        </div>

        {busy ? (
          <div className="startup-progress">
            <div className="startup-bar">
              <div className="startup-bar-fill" style={{ width: `${percent}%` }} />
            </div>
            <div className="startup-progress-meta">
              <span>{progress ? `${percent.toFixed(0)}%` : "…"}</span>
              <span>
                {progress
                  ? `${gb(progress.downloaded_bytes)} / ${gb(progress.total_bytes)}`
                  : ""}
              </span>
              <span>{progress ? speed(progress.bytes_per_second) : ""}</span>
            </div>
            <div className="startup-file">
              {progress?.phase === "verify"
                ? zh
                  ? `校验 ${progress.file}`
                  : `Verifying ${progress.file}`
                : progress?.file ?? ""}
            </div>
          </div>
        ) : null}

        {error ? <div className="startup-error">{error}</div> : null}

        <div className="startup-actions">
          <button
            type="button"
            className="lc-btn-secondary"
            onClick={() => setSkipped(true)}
          >
            {zh ? "稍后" : "Later"}
          </button>
          <button
            type="button"
            className="lc-btn-primary"
            onClick={() => void begin()}
            disabled={busy}
          >
            {busy ? <Loader2 size={14} className="spin" /> : null}
            {busy
              ? zh
                ? "下载中…"
                : "Downloading…"
              : zh
                ? "开始下载"
                : "Download"}
          </button>
        </div>
      </div>
    </div>
  );
}

function shouldPassThrough(
  skipped: boolean,
  loading: boolean,
  status: ModelStatusReport | null,
): boolean {
  return skipped || loading || status === null || status.ready;
}
