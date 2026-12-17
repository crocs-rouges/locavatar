import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Download, Loader2, X } from "lucide-react";
import { Locale } from "../lib/i18n";
import {
  cancelModelDownload,
  getModelStatus,
  getPlatformInfo,
  isTauriEnv,
  onModelProgress,
  onModelsFinished,
  startModelDownload,
  type ModelProgress,
  type ModelStatusReport,
  type PlatformInfo,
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
  onRequiredModelsReady,
  onVideoEngineAvailable,
}: {
  locale: Locale;
  children: ReactNode;
  onRequiredModelsReady: (ready: boolean) => void;
  onVideoEngineAvailable: (available: boolean) => void;
}) {
  const zh = locale === "zh";
  const [status, setStatus] = useState<ModelStatusReport | null>(null);
  const [platform, setPlatform] = useState<PlatformInfo | null>(null);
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
    void getPlatformInfo().then(setPlatform);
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

  // Require only models that have an installed engine capable of using them.
  // Video must not block audio-only startup or trigger a 41 GB download.
  const engineReady = !isTauriEnv() || status?.engine_available === true;
  const blockedByEngine = (id: string) => id === "core_video" && !engineReady;
  const required = (status?.components ?? []).filter((c) => c.required && !blockedByEngine(c.id));
  const missing = required.filter((c) => !c.ready);
  const engineBlocked = (status?.components ?? []).filter(
    (c) => c.required && !c.ready && blockedByEngine(c.id),
  );
  const requiredReady = !loading && required.length > 0 && missing.length === 0;
  useEffect(() => {
    onRequiredModelsReady(requiredReady);
    onVideoEngineAvailable(engineReady);
  }, [onRequiredModelsReady, onVideoEngineAvailable, requiredReady, engineReady]);
  const missingBytes = missing.reduce((sum, c) => sum + Math.max(0, c.size_bytes - c.present_bytes), 0);
  const percent =
    progress && progress.total_bytes > 0
      ? Math.min(100, (progress.downloaded_bytes / progress.total_bytes) * 100)
      : 0;

  const firstRun = (status?.present_bytes ?? 0) === 0;
  const diskFree = platform?.disk_free_bytes ?? 0;
  const diskOk = diskFree === 0 || diskFree >= missingBytes;
  const hardwareText = platform
    ? `${platform.gpu_summary || "GPU ?"} · ${gb(diskFree)} ${zh ? "可用" : "free"}`
    : "…";

  const begin = async () => {
    if (!status || busy || !missing.length) return;
    setProgress(null);
    setError(null);
    setBusy(true);
    try {
      await startModelDownload(missing.map((c) => c.id));
    } catch (e) {
      setBusy(false);
      setError(String(e));
    }
  };

  if (!isTauriEnv() || requiredReady) return <>{children}</>;
  if (skipped) {
    return (
      <div className="deferred-shell">
        <div className="deferred-models">
          <span>{zh ? "模型检查未完成" : "Model setup incomplete"}</span>
          <button type="button" className="lc-btn-secondary" onClick={() => {
            setSkipped(false);
            setLoading(true);
            void refresh();
          }}>
            {zh ? "继续检查" : "Resume setup"}
          </button>
        </div>
        {children}
      </div>
    );
  }
  if (loading || !status || required.length === 0) {
    return (
      <div className="startup-gate">
        <div className="startup-card" role={loading ? "status" : "alert"}>
          <div className="startup-title">
            {loading
              ? (zh ? "正在检查模型文件…" : "Checking model files…")
              : (zh ? "无法读取模型清单" : "Cannot read the model manifest")}
          </div>
          {!loading && (
            <div className="startup-actions">
              <button type="button" className="lc-btn-secondary" onClick={() => setSkipped(true)}>
                {zh ? "稍后" : "Later"}
              </button>
              <button type="button" data-retry-scan className="lc-btn-primary" onClick={() => {
                setLoading(true);
                void refresh();
              }}>
                {zh ? "重新检查" : "Retry scan"}
              </button>
            </div>
          )}
        </div>
      </div>
    );
  }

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
            disabled={busy}
            title={zh ? "稍后设置" : "Later"}
            onClick={() => setSkipped(true)}
          >
            <X size={14} />
          </button>
        </div>

        <div className="startup-list">
          <div className="startup-row">
            <span className={`startup-dot ${firstRun ? "is-missing" : "is-ready"}`} />
            <span className="startup-row-name">{zh ? "初始化" : "Initialisation"}</span>
            <span className="startup-row-size">
              {firstRun
                ? zh
                  ? "首次运行"
                  : "First run"
                : zh
                  ? "已配置"
                  : "Configured"}
            </span>
          </div>
          <div className="startup-row">
            <span className={`startup-dot ${diskOk ? "is-ready" : "is-missing"}`} />
            <span className="startup-row-name">{zh ? "硬件" : "Hardware"}</span>
            <span className="startup-row-size">{hardwareText}</span>
          </div>
          <div className="startup-row">
            <span className={`startup-dot ${missing.length === 0 ? "is-ready" : "is-missing"}`} />
            <span className="startup-row-name">{zh ? "模型" : "Models"}</span>
            <span className="startup-row-size">
              {missing.length === 0
                ? zh
                  ? "已就绪"
                  : "Ready"
                : zh
                  ? `${missing.length} 个组件 · ${gb(missingBytes)}`
                  : `${missing.length} components · ${gb(missingBytes)}`}
            </span>
          </div>
        </div>

        <div className="startup-list">
          {required.map((c) => (
              <div className="startup-row" key={c.id}>
                <span
                  className={`startup-dot ${c.ready ? "is-ready" : "is-missing"}`}
                />
                <span className="startup-row-name">{c.label}</span>
                <span className="startup-row-size">
                  {c.ready ? "✓" : gb(Math.max(0, c.size_bytes - c.present_bytes))}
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
              {progress
                ? `${progress.message ? progress.message + " · " : ""}${progress.file}`
                : ""}
            </div>
          </div>
        ) : null}

        {engineBlocked.length > 0 ? (
          <div className="startup-file">
            {zh
              ? `视频组件 ${gb(engineBlocked.reduce((s, c) => s + c.size_bytes, 0))} 需要先装推理引擎，暂不下载`
              : `Video weights (${gb(engineBlocked.reduce((s, c) => s + c.size_bytes, 0))}) need the inference engine; not downloaded yet`}
          </div>
        ) : null}

        {error ? <div className="startup-error">{error}</div> : null}

        <div className="startup-actions">
          <button
            type="button"
            className="lc-btn-secondary"
            disabled={busy}
            onClick={() => setSkipped(true)}
          >
            {zh ? "稍后" : "Later"}
          </button>
          {busy ? (
            <button
              type="button"
              className="lc-btn-secondary"
              onClick={() => {
                void cancelModelDownload().catch((e) => setError(String(e)));
              }}
            >
              {zh ? "取消" : "Cancel"}
            </button>
          ) : null}
          {!busy && (
            <button type="button" className="lc-btn-secondary" data-retry-scan onClick={() => {
              setError(null);
              setLoading(true);
              void refresh();
            }}>
              {zh ? "重新检查" : "Rescan"}
            </button>
          )}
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
