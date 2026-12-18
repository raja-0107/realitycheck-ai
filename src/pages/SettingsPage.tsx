import { useCallback, useEffect, useState } from 'react';
import {
  Cpu,
  Database,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { apiClient } from '../services/apiClient';
import { ErrorBanner, StatusIndicator } from '../components/StatusIndicator';
import type { HealthResponse } from '../types/analysis';

export function SettingsPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadHealth = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiClient.getHealth();
      setHealth(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to fetch backend readiness.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  const modelEntries = health
    ? [
        health.models.efficientnet,
        health.models.manipulation_classifier,
        health.models.unet,
        health.models.audio_detector,
      ].filter((m): m is NonNullable<typeof m> => Boolean(m))
    : [];

  return (
    <div className="max-w-4xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">System &amp; Model Settings</h1>
          <p className="text-sm text-slate-600 mt-1">
            Inspect live machine-learning model availability, media decoders, SQLite persistence, and Gemini backend configuration.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadHealth()}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-slate-700 bg-white border border-[#E8E5F5] rounded-xl hover:bg-purple-50/40"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          <span>Refresh Readiness</span>
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Live Model & Backend Services Readiness */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-5">
        <div className="flex items-center gap-2.5">
          <Cpu className="w-5 h-5 text-purple-700" aria-hidden="true" />
          <h2 className="text-base font-bold text-slate-900">ML Models &amp; Forensic Services</h2>
        </div>

        {loading && !health ? (
          <p className="text-sm text-slate-500">Checking model checkpoints and backend services...</p>
        ) : health ? (
          <div className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {modelEntries.map((model) => (
                <div
                  key={model.name}
                  className="p-4 rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] flex items-start justify-between gap-3"
                >
                  <div className="space-y-1 min-w-0">
                    <div className="text-sm font-semibold text-slate-900 truncate">{model.name}</div>
                    <div className="text-xs text-slate-600">
                      {model.loaded
                        ? 'Checkpoint loaded in backend memory'
                        : model.reason || 'Trained weights not present on disk'}
                    </div>
                  </div>
                  <StatusIndicator
                    label={model.loaded ? 'Loaded' : model.optional ? 'Optional' : 'Unavailable'}
                    tone={model.loaded ? 'nominal' : 'unavailable'}
                  />
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2 border-t border-slate-100 text-xs">
              <div className="p-3.5 rounded-xl border border-[#E8E5F5] bg-white flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
                  <ShieldCheck className="w-4 h-4 text-purple-700" aria-hidden="true" />
                  FFmpeg Media Decoder
                </span>
                <StatusIndicator
                  label={health.ffmpeg_available ? 'Ready' : 'Missing'}
                  tone={health.ffmpeg_available ? 'nominal' : 'unavailable'}
                />
              </div>

              <div className="p-3.5 rounded-xl border border-[#E8E5F5] bg-white flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
                  <Database className="w-4 h-4 text-purple-700" aria-hidden="true" />
                  SQLite Persistence
                </span>
                <StatusIndicator
                  label={health.database_ready ? 'Connected' : 'Error'}
                  tone={health.database_ready ? 'nominal' : 'suspicious'}
                />
              </div>

              <div className="p-3.5 rounded-xl border border-[#E8E5F5] bg-white flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
                  <Sparkles className="w-4 h-4 text-purple-700" aria-hidden="true" />
                  Gemini Backend Key
                </span>
                <StatusIndicator
                  label={health.gemini_configured ? 'Configured' : 'Unconfigured'}
                  tone={health.gemini_configured ? 'nominal' : 'unavailable'}
                />
              </div>
            </div>

            <p className="text-xs text-slate-500">
              For security, API keys remain exclusively in backend environment variables and are never transmitted to or editable in the browser.
            </p>
          </div>
        ) : null}
      </section>
    </div>
  );
}
