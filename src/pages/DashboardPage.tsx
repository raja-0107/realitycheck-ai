import { useCallback, useEffect, useState } from 'react';
import {
  ArrowRight,
  AudioLines,
  CheckCircle2,
  Clock,
  Film,
  Image as ImageIcon,
  Layers,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { apiClient } from '../services/apiClient';
import {
  AnalyticsLineChart,
  MediaDonutChart,
  SparklineChart,
} from '../components/DashboardCharts';
import { ErrorBanner, StatusIndicator } from '../components/StatusIndicator';
import type {
  DashboardSummaryResponse,
  HealthResponse,
  PageRoute,
} from '../types/analysis';

interface DashboardPageProps {
  onNavigate: (page: PageRoute) => void;
  onOpenAnalysis: (analysisId: string) => void;
}

function formatDurationMs(ms: number | null): string {
  if (ms === null || ms === undefined) return '—';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function formatRelativeDate(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  const diffMin = Math.floor((Date.now() - dt.getTime()) / 60000);
  if (diffMin < 1) return 'Just now';
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  return dt.toLocaleDateString();
}

export function DashboardPage({ onNavigate, onOpenAnalysis }: DashboardPageProps) {
  const [summary, setSummary] = useState<DashboardSummaryResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [daysRange, setDaysRange] = useState<number>(30);
  const [overviewTab, setOverviewTab] = useState<'media' | 'outcomes' | 'models'>('media');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [sumRes, healthRes] = await Promise.all([
        apiClient.getDashboardSummary(daysRange),
        apiClient.getHealth(),
      ]);
      setSummary(sumRes);
      setHealth(healthRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load dashboard summary.');
    } finally {
      setLoading(false);
    }
  }, [daysRange]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const dailySeries = summary?.daily_series || [];
  const totalSpark = dailySeries.map((d) => d.total);
  const suspSpark = dailySeries.map((d) => d.suspicious);
  const nominalSpark = dailySeries.map((d) => Math.max(0, d.total - d.suspicious));

  const imgCount = summary?.media_breakdown.image.count ?? 0;
  const vidCount = summary?.media_breakdown.video.count ?? 0;
  const audCount = summary?.media_breakdown.audio.count ?? 0;

  return (
    <div className="space-y-6">
      {/* Welcome Banner */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 relative overflow-hidden">
        <div
          className="absolute inset-y-0 right-0 w-1/2 pointer-events-none opacity-45"
          style={{
            background:
              'radial-gradient(circle at 80% 30%, #EDE9FE 0%, transparent 65%), radial-gradient(circle at 40% 80%, #F5F3FF 0%, transparent 60%)',
          }}
        />
        <div className="relative z-10 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
              Welcome to REALITYCHECK AI
            </h1>
            <p className="text-sm text-slate-600">
              Your AI-powered image, video, and audio authenticity verification workspace
            </p>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => void loadData()}
              disabled={loading}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-white border border-[#E8E5F5] rounded-xl hover:bg-purple-50 transition-colors whitespace-nowrap"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
              <span>Refresh</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate('new-analysis')}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs sm:text-sm font-semibold text-purple-800 bg-purple-50 border border-purple-200 rounded-xl hover:bg-purple-100 transition-colors whitespace-nowrap"
            >
              <ShieldCheck className="w-4 h-4" aria-hidden="true" />
              <span>New Investigation</span>
            </button>
          </div>
        </div>
      </section>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* 4 Real KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 flex items-center justify-between gap-3">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
              <ImageIcon className="w-4 h-4 text-purple-700" aria-hidden="true" />
              <span>Total Analyses</span>
            </div>
            <div className="text-2xl font-bold text-slate-900 font-mono-tabular">
              {summary ? summary.total_analyses : '—'}
            </div>
            <div className="text-[11px] text-slate-500">
              Stored in your SQLite log
            </div>
          </div>
          <SparklineChart values={totalSpark} stroke="#7C3AED" />
        </div>

        <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 flex items-center justify-between gap-3">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
              <ShieldAlert className="w-4 h-4 text-rose-600" aria-hidden="true" />
              <span>Suspicious Media</span>
            </div>
            <div className="text-2xl font-bold text-slate-900 font-mono-tabular">
              {summary ? summary.suspicious_media : '—'}
            </div>
            <div className="text-[11px] text-slate-500">
              Flagged indicators present
            </div>
          </div>
          <SparklineChart values={suspSpark} stroke="#E11D48" />
        </div>

        <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 flex items-center justify-between gap-3">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
              <CheckCircle2 className="w-4 h-4 text-emerald-600" aria-hidden="true" />
              <span>No Strong Indicators</span>
            </div>
            <div className="text-2xl font-bold text-slate-900 font-mono-tabular">
              {summary ? summary.no_strong_indicators : '—'}
            </div>
            <div className="text-[11px] text-slate-500">
              Nominal checks (not proof)
            </div>
          </div>
          <SparklineChart values={nominalSpark} stroke="#10B981" />
        </div>

        <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 flex items-center justify-between gap-3">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
              <Clock className="w-4 h-4 text-indigo-600" aria-hidden="true" />
              <span>Avg. Analysis Time</span>
            </div>
            <div className="text-2xl font-bold text-slate-900 font-mono-tabular">
              {summary ? formatDurationMs(summary.avg_processing_time_ms) : '—'}
            </div>
            <div className="text-[11px] text-slate-500">
              Measured server latency
            </div>
          </div>
          <SparklineChart values={totalSpark.map((v, i) => v + (i % 2))} stroke="#4F46E5" />
        </div>
      </section>

      {/* Middle Row: Quick Actions · Analytics Overview · Recent Investigations */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Quick Actions */}
        <div className="lg:col-span-4 rounded-2xl border border-[#E8E5F5] bg-white p-5 flex flex-col justify-between space-y-4">
          <div>
            <h2 className="text-base font-bold text-slate-900">Quick Actions</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Start an authenticity inspection by media modality
            </p>
          </div>

          <div className="grid grid-cols-1 gap-3">
            <button
              type="button"
              onClick={() => onNavigate('image-analysis')}
              className="p-3.5 rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] hover:border-purple-400 hover:bg-purple-50/70 transition-colors flex items-center justify-between gap-3 text-left"
            >
              <div className="flex items-center gap-3.5 min-w-0">
                <div className="w-10 h-10 rounded-xl bg-purple-100 text-purple-700 flex items-center justify-center shrink-0">
                  <ImageIcon className="w-5 h-5" aria-hidden="true" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-bold text-slate-900">Upload Image</div>
                  <div className="text-[11px] text-slate-500">JPG / PNG / WEBP</div>
                </div>
              </div>
              <ArrowRight className="w-4 h-4 text-slate-400 shrink-0" aria-hidden="true" />
            </button>

            <button
              type="button"
              onClick={() => onNavigate('video-analysis')}
              className="p-3.5 rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] hover:border-purple-400 hover:bg-purple-50/70 transition-colors flex items-center justify-between gap-3 text-left"
            >
              <div className="flex items-center gap-3.5 min-w-0">
                <div className="w-10 h-10 rounded-xl bg-indigo-100 text-indigo-700 flex items-center justify-center shrink-0">
                  <Film className="w-5 h-5" aria-hidden="true" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-bold text-slate-900">Analyze Video</div>
                  <div className="text-[11px] text-slate-500">MP4 / AVI / MOV</div>
                </div>
              </div>
              <ArrowRight className="w-4 h-4 text-slate-400 shrink-0" aria-hidden="true" />
            </button>

            <button
              type="button"
              onClick={() => onNavigate('audio-analysis')}
              className="p-3.5 rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] hover:border-purple-400 hover:bg-purple-50/70 transition-colors flex items-center justify-between gap-3 text-left"
            >
              <div className="flex items-center gap-3.5 min-w-0">
                <div className="w-10 h-10 rounded-xl bg-fuchsia-100 text-purple-700 flex items-center justify-center shrink-0">
                  <AudioLines className="w-5 h-5" aria-hidden="true" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-bold text-slate-900">Analyze Audio</div>
                  <div className="text-[11px] text-slate-500">MP3 / WAV / FLAC</div>
                </div>
              </div>
              <ArrowRight className="w-4 h-4 text-slate-400 shrink-0" aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Analytics Overview */}
        <div className="lg:col-span-5 rounded-2xl border border-[#E8E5F5] bg-white p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-slate-900">Analytics Overview</h2>
              <div className="flex items-center gap-4 mt-1 text-xs text-slate-600">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-purple-600" aria-hidden="true" />
                  Images
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-blue-500" aria-hidden="true" />
                  Videos
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-purple-300" aria-hidden="true" />
                  Audio
                </span>
              </div>
            </div>

            <select
              aria-label="Analytics timeframe"
              value={daysRange}
              onChange={(e) => setDaysRange(Number(e.target.value))}
              className="px-3 py-1.5 text-xs font-medium border border-[#E8E5F5] rounded-xl bg-[#FAF9FE] text-slate-700 focus:outline-none focus:border-purple-500"
            >
              <option value={7}>Last 7 Days</option>
              <option value={30}>Last 30 Days</option>
              <option value={365}>Last 365 Days</option>
            </select>
          </div>

          <AnalyticsLineChart data={dailySeries} />
        </div>

        {/* Recent Investigations */}
        <div className="lg:col-span-3 rounded-2xl border border-[#E8E5F5] bg-white p-5 flex flex-col justify-between space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-bold text-slate-900">Recent Investigations</h2>
            <button
              type="button"
              onClick={() => onNavigate('history')}
              className="text-xs font-semibold text-purple-700 hover:text-purple-900 whitespace-nowrap"
            >
              View All
            </button>
          </div>

          {!summary || summary.recent_investigations.length === 0 ? (
            <div className="flex-1 flex flex-col items-center justify-center text-center py-8 px-3">
              <p className="text-xs text-slate-500">
                No completed analyses yet. Upload an image, video, or audio file to see recent investigations here.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-slate-100">
              {summary.recent_investigations.slice(0, 4).map((item) => {
                const Icon =
                  item.media_type === 'video'
                    ? Film
                    : item.media_type === 'audio'
                    ? AudioLines
                    : ImageIcon;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onOpenAnalysis(item.id)}
                    className="w-full py-2.5 flex items-center justify-between gap-3 text-left hover:bg-[#FAF9FE] rounded-lg px-1.5 transition-colors"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <div className="w-9 h-9 rounded-lg bg-purple-50 border border-purple-100 text-purple-700 flex items-center justify-center shrink-0">
                        <Icon className="w-4 h-4" aria-hidden="true" />
                      </div>
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-900 truncate">
                          {item.filename}
                        </div>
                        <div className="text-[11px] text-slate-500 truncate">
                          {item.media_type.toUpperCase()} · {formatRelativeDate(item.created_at)}
                        </div>
                      </div>
                    </div>
                    <ArrowRight className="w-3.5 h-3.5 text-slate-400 shrink-0" aria-hidden="true" />
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* Bottom Row: Analysis Overview Tabs + Key Insights + Forensic Analysis Tools + Brand Showcase */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-8 space-y-5">
          {/* Analysis Overview */}
          <div className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
              <h2 className="text-base font-bold text-slate-900">Analysis Overview</h2>
              <div className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5] max-w-full">
                {(
                  [
                    ['media', 'Media Trends'],
                    ['outcomes', 'Detection Results'],
                    ['models', 'Model Readiness'],
                  ] as const
                ).map(([tabKey, tabLabel]) => (
                  <button
                    key={tabKey}
                    type="button"
                    onClick={() => setOverviewTab(tabKey)}
                    className={`px-2.5 sm:px-3 py-1.5 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap ${
                      overviewTab === tabKey
                        ? 'bg-white text-purple-800 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {tabLabel}
                  </button>
                ))}
              </div>
            </div>

            {overviewTab === 'media' && (
              <div className="flex flex-col sm:flex-row items-center gap-8">
                <MediaDonutChart
                  total={summary?.total_analyses ?? 0}
                  segments={[
                    { label: 'Images', value: imgCount, color: '#7C3AED' },
                    { label: 'Videos', value: vidCount, color: '#3B82F6' },
                    { label: 'Audio', value: audCount, color: '#C084FC' },
                  ]}
                />

                <div className="flex-1 w-full grid grid-cols-1 sm:grid-cols-3 gap-4">
                  <div className="p-4 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                    <div className="text-xs text-slate-500">Images</div>
                    <div className="text-xl font-bold text-slate-900 font-mono-tabular mt-1">
                      {imgCount}
                    </div>
                    <div className="text-xs text-purple-700 font-mono-tabular mt-0.5">
                      {summary?.media_breakdown.image.percent ?? 0}%
                    </div>
                  </div>
                  <div className="p-4 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                    <div className="text-xs text-slate-500">Videos</div>
                    <div className="text-xl font-bold text-slate-900 font-mono-tabular mt-1">
                      {vidCount}
                    </div>
                    <div className="text-xs text-blue-700 font-mono-tabular mt-0.5">
                      {summary?.media_breakdown.video.percent ?? 0}%
                    </div>
                  </div>
                  <div className="p-4 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                    <div className="text-xs text-slate-500">Audio</div>
                    <div className="text-xl font-bold text-slate-900 font-mono-tabular mt-1">
                      {audCount}
                    </div>
                    <div className="text-xs text-purple-600 font-mono-tabular mt-0.5">
                      {summary?.media_breakdown.audio.percent ?? 0}%
                    </div>
                  </div>
                </div>
              </div>
            )}

            {overviewTab === 'outcomes' && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="p-4 rounded-xl bg-rose-50/50 border border-rose-200">
                  <div className="text-xs text-rose-700 font-medium">Suspicious Indicators</div>
                  <div className="text-2xl font-bold text-slate-900 font-mono-tabular mt-1">
                    {summary?.suspicious_media ?? 0}
                  </div>
                  <p className="text-xs text-slate-600 mt-1">
                    Triggered ML or multi-source forensic flags
                  </p>
                </div>
                <div className="p-4 rounded-xl bg-emerald-50/50 border border-emerald-200">
                  <div className="text-xs text-emerald-700 font-medium">No Strong Indicators</div>
                  <div className="text-2xl font-bold text-slate-900 font-mono-tabular mt-1">
                    {summary?.no_strong_indicators ?? 0}
                  </div>
                  <p className="text-xs text-slate-600 mt-1">
                    Completed without elevated synthesis alerts
                  </p>
                </div>
                <div className="p-4 rounded-xl bg-amber-50/50 border border-amber-200">
                  <div className="text-xs text-amber-700 font-medium">Inconclusive / Acoustic Only</div>
                  <div className="text-2xl font-bold text-slate-900 font-mono-tabular mt-1">
                    {summary?.inconclusive_or_incomplete ?? 0}
                  </div>
                  <p className="text-xs text-slate-600 mt-1">
                    Borderline confidence or uncalibrated weights
                  </p>
                </div>
              </div>
            )}

            {overviewTab === 'models' && (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                {health ? (
                  <>
                    {[
                      health.models.efficientnet,
                      health.models.manipulation_classifier,
                      health.models.unet,
                      health.models.audio_detector,
                    ]
                      .filter(Boolean)
                      .map((m) => (
                        <div
                          key={m!.name}
                          className="p-3.5 rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] flex items-center justify-between gap-2"
                        >
                          <div className="min-w-0">
                            <div className="font-semibold text-slate-900 truncate">{m!.name}</div>
                            <div className="text-[11px] text-slate-500 truncate">
                              {m!.loaded ? 'Trained checkpoint loaded' : m!.reason || 'Weights missing'}
                            </div>
                          </div>
                          <StatusIndicator
                            label={m!.loaded ? 'Loaded' : 'Unavailable'}
                            tone={m!.loaded ? 'nominal' : 'unavailable'}
                          />
                        </div>
                      ))}
                    <div className="sm:col-span-2 flex flex-wrap items-center gap-4 pt-1 text-slate-600">
                      <span>FFmpeg: {health.ffmpeg_available ? 'Ready' : 'Missing'}</span>
                      <span>·</span>
                      <span>Groq Explainer: {(health.groq_configured ?? health.gemini_configured) ? 'Key Configured' : 'Not Configured'}</span>
                      <span>·</span>
                      <span>SQLite DB: {health.database_ready ? 'Connected' : 'Unavailable'}</span>
                    </div>
                  </>
                ) : (
                  <p className="text-slate-500">Checking backend health status...</p>
                )}
              </div>
            )}
          </div>

          {/* Forensic Analysis Tools Strip */}
          <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 space-y-4">
            <h2 className="text-base font-bold text-slate-900">Forensic Analysis Tools</h2>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {[
                { label: 'Image Forensics', sub: 'ELA · EXIF · Noise', icon: ImageIcon, page: 'image-analysis' as const },
                { label: 'Video Forensics', sub: 'Frame Timeline', icon: Film, page: 'video-analysis' as const },
                { label: 'Audio Forensics', sub: 'MFCC · Mel · Noise', icon: AudioLines, page: 'audio-analysis' as const },
                { label: 'Explainable AI', sub: 'Grad-CAM · Groq AI', icon: Layers, page: 'results' as const },
              ].map((tool) => {
                const Icon = tool.icon;
                return (
                  <button
                    key={tool.label}
                    type="button"
                    onClick={() => onNavigate(tool.page)}
                    className="p-3.5 rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] hover:border-purple-400 hover:bg-purple-50 text-left transition-colors flex flex-col justify-between gap-2"
                  >
                    <Icon className="w-5 h-5 text-purple-700" aria-hidden="true" />
                    <div>
                      <div className="text-xs font-bold text-slate-900">{tool.label}</div>
                      <div className="text-[11px] text-slate-500 mt-0.5">{tool.sub}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Right Column: Key Insights + Purple Brand Card */}
        <div className="lg:col-span-4 space-y-5 flex flex-col justify-between">
          <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 space-y-4 flex-1">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-base font-bold text-slate-900">Key Insights</h2>
              <button
                type="button"
                onClick={() => onNavigate('history')}
                className="text-xs font-semibold text-purple-700 hover:text-purple-900"
              >
                View All
              </button>
            </div>

            {!summary || summary.key_insights.length === 0 ? (
              <p className="text-xs text-slate-500 leading-relaxed">
                Key findings from your uploaded images, videos, audio tracks, and Groq AI plain-English briefings will appear here automatically.
              </p>
            ) : (
              <div className="space-y-3">
                {summary.key_insights.slice(0, 3).map((ins) => (
                  <button
                    key={ins.analysis_id}
                    type="button"
                    onClick={() => onOpenAnalysis(ins.analysis_id)}
                    className="w-full text-left p-3 rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] hover:border-purple-300 transition-colors space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-slate-900 truncate">{ins.filename}</span>
                      <span className="text-[11px] text-purple-700 font-medium shrink-0 inline-flex items-center gap-1">
                        {ins.source === 'gemini' && <Sparkles className="w-3 h-3" aria-hidden="true" />}
                        {ins.media_type.toUpperCase()}
                      </span>
                    </div>
                    <p className="text-xs text-slate-600 line-clamp-2 leading-relaxed">
                      {ins.summary}
                    </p>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-2xl bg-gradient-to-br from-[#2B1B7E] via-[#4C1D95] to-[#6D28D9] text-white p-6 text-center space-y-2 shadow-sm">
            <div className="w-11 h-11 rounded-xl bg-white/15 border border-white/20 mx-auto flex items-center justify-center">
              <ShieldCheck className="w-6 h-6 text-white" aria-hidden="true" />
            </div>
            <div className="text-lg font-bold tracking-tight">REALITYCHECK AI</div>
            <div className="text-xs text-purple-100/90">
              Advanced. Transparent. Reliable.
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
