import { useMemo, useState } from 'react';
import { ArrowLeft, Film, ShieldCheck } from 'lucide-react';
import { artifactUrl } from '../services/apiClient';
import { AuthorizedImage } from '../components/AuthorizedImage';
import { StatusIndicator } from '../components/StatusIndicator';
import type { AnyAnalysisResponse, PageRoute, TimelineItem, VideoFrameResult } from '../types/analysis';

interface VideoTimelinePageProps {
  result: AnyAnalysisResponse | null;
  selectedFrameNumber: number | null;
  onSelectFrame: (frameNumber: number) => void;
  onNavigate: (page: PageRoute) => void;
}

function formatConf(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return 'N/A';
  return `${(val * 100).toFixed(1)}%`;
}

export function VideoTimelinePage({
  result,
  selectedFrameNumber,
  onSelectFrame,
  onNavigate,
}: VideoTimelinePageProps) {
  const [filterMode, setFilterMode] = useState<'all' | 'flagged'>('all');

  const isVideo = result?.media_type === 'video';
  const timeline: TimelineItem[] = useMemo(() => {
    if (!result || result.media_type !== 'video') return [];
    if (result.video_timeline && result.video_timeline.length > 0) {
      return result.video_timeline;
    }
    return result.frame_results.map((fr) => ({
      frame_number: fr.frame_number,
      timestamp_seconds: fr.timestamp_seconds,
      timestamp_formatted: fr.timestamp_formatted,
      preview_path: fr.preview_path ?? fr.explainability?.original_preview_path ?? null,
      ai_predicted_class: fr.ai_detection?.predicted_class ?? null,
      ai_confidence: fr.ai_detection?.confidence ?? null,
      manipulation_predicted_class: fr.manipulation_detection?.predicted_class ?? null,
      manipulation_confidence: fr.manipulation_detection?.confidence ?? null,
      ela_indicator: (fr.forensic_findings?.ela?.indicator_level as string | undefined) ?? null,
      noise_indicator:
        (fr.forensic_findings?.noise_analysis?.indicator_level as string | undefined) ?? null,
      suspicious_indicator: Boolean(fr.suspicious_indicator),
      status: fr.status,
    }));
  }, [result]);

  if (!result || !isVideo) {
    return (
      <div className="max-w-3xl p-8 rounded-2xl border border-[#E8E5F5] bg-white space-y-4">
        <h1 className="text-xl font-bold text-slate-900">Video Timeline Unavailable</h1>
        <p className="text-sm text-slate-600">
          Open a completed video investigation to inspect sampled frame thumbnails, timestamps, and per-frame findings.
        </p>
        <div className="flex gap-3">
          <button
            type="button"
            onClick={() => onNavigate('video-analysis')}
            className="px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800"
          >
            Analyze Video
          </button>
          <button
            type="button"
            onClick={() => onNavigate('history')}
            className="px-4 py-2 text-sm font-medium text-slate-700 border border-[#E8E5F5] rounded-xl hover:bg-slate-50"
          >
            Open History
          </button>
        </div>
      </div>
    );
  }

  const visibleItems =
    filterMode === 'flagged' ? timeline.filter((t) => t.suspicious_indicator) : timeline;

  const activeFrameNum =
    selectedFrameNumber ??
    visibleItems[0]?.frame_number ??
    timeline[0]?.frame_number ??
    null;

  const inspectedFrame: VideoFrameResult | undefined = result.frame_results.find(
    (f) => f.frame_number === activeFrameNum
  );
  const inspectedTimeline = timeline.find((t) => t.frame_number === activeFrameNum);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <button
            type="button"
            onClick={() => onNavigate('results')}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-purple-700 hover:text-purple-900 mb-2"
          >
            <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Back to Results</span>
          </button>
          <h1 className="text-2xl font-bold text-slate-900">Video Frame Timeline</h1>
          <p className="text-xs text-slate-500 font-mono-tabular mt-1">
            {result.video_information.filename} · {result.analysis_summary.frames_analyzed} analyzed ·{' '}
            {result.analysis_summary.suspicious_frames} flagged
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setFilterMode('all')}
            className={`px-3.5 py-2 text-xs font-semibold rounded-xl border transition-colors ${
              filterMode === 'all'
                ? 'bg-purple-700 text-white border-purple-700'
                : 'bg-white text-slate-700 border-[#E8E5F5] hover:bg-slate-50'
            }`}
          >
            All Frames ({timeline.length})
          </button>
          <button
            type="button"
            onClick={() => setFilterMode('flagged')}
            className={`px-3.5 py-2 text-xs font-semibold rounded-xl border transition-colors ${
              filterMode === 'flagged'
                ? 'bg-purple-700 text-white border-purple-700'
                : 'bg-white text-slate-700 border-[#E8E5F5] hover:bg-slate-50'
            }`}
          >
            Flagged Only ({timeline.filter((t) => t.suspicious_indicator).length})
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Timeline List */}
        <div className="lg:col-span-7 space-y-3">
          {visibleItems.length === 0 ? (
            <div className="p-8 rounded-2xl border border-[#E8E5F5] bg-white text-center text-sm text-slate-500">
              No frames matched the selected filter.
            </div>
          ) : (
            visibleItems.map((item) => {
              const thumbUrl = artifactUrl(result.analysis_id, item.preview_path);
              const isSelected = item.frame_number === activeFrameNum;
              return (
                <button
                  key={item.frame_number}
                  type="button"
                  onClick={() => onSelectFrame(item.frame_number)}
                  className={`w-full text-left p-4 rounded-2xl border transition-colors flex flex-col sm:flex-row items-start sm:items-center gap-4 ${
                    isSelected
                      ? 'border-purple-500 bg-purple-50/40'
                      : 'border-[#E8E5F5] bg-white hover:border-purple-300'
                  }`}
                >
                  <div className="w-28 h-16 rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] overflow-hidden shrink-0 flex items-center justify-center">
                    {thumbUrl ? (
                      <AuthorizedImage
                        src={thumbUrl}
                        alt={`Frame ${item.frame_number}`}
                        className="w-full h-full object-cover"
                      />
                    ) : (
                      <Film className="w-5 h-5 text-slate-400" aria-hidden="true" />
                    )}
                  </div>

                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-slate-900 font-mono-tabular">
                        Frame #{item.frame_number} ·{' '}
                        {item.timestamp_formatted || `${item.timestamp_seconds.toFixed(2)}s`}
                      </span>
                      <StatusIndicator
                        label={
                          item.status !== 'completed'
                            ? item.status
                            : item.suspicious_indicator
                              ? 'Suspicious Indicator'
                              : 'Nominal'
                        }
                        tone={
                          item.status !== 'completed'
                            ? 'unavailable'
                            : item.suspicious_indicator
                              ? 'suspicious'
                              : 'nominal'
                        }
                      />
                    </div>

                    <div className="text-xs text-slate-600 flex flex-wrap gap-x-3 gap-y-1">
                      <span>
                        AI: {item.ai_predicted_class || 'Unavailable'} (
                        {formatConf(item.ai_confidence)})
                      </span>
                      <span>·</span>
                      <span>
                        Manip: {item.manipulation_predicted_class || 'Unavailable'} (
                        {formatConf(item.manipulation_confidence)})
                      </span>
                      {item.ela_indicator && (
                        <>
                          <span>·</span>
                          <span>ELA: {item.ela_indicator}</span>
                        </>
                      )}
                    </div>
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Selected Frame Inspector */}
        <div className="lg:col-span-5">
          {inspectedFrame ? (
            <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white space-y-5 sticky top-24">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-semibold text-slate-900 font-mono-tabular">
                    Frame #{inspectedFrame.frame_number} Inspector
                  </h2>
                  <p className="text-xs text-slate-500 font-mono-tabular mt-0.5">
                    Timestamp:{' '}
                    {inspectedFrame.timestamp_formatted ||
                      `${inspectedFrame.timestamp_seconds.toFixed(3)}s`}
                  </p>
                </div>
                <StatusIndicator
                  label={
                    inspectedFrame.overall_assessment?.label ||
                    (inspectedFrame.suspicious_indicator ? 'Suspicious Indicator' : 'Nominal')
                  }
                />
              </div>

              {inspectedTimeline?.preview_path && (
                <div className="rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] p-2 flex justify-center">
                  <AuthorizedImage
                    src={artifactUrl(result.analysis_id, inspectedTimeline.preview_path)}
                    alt={`Selected Frame ${inspectedFrame.frame_number}`}
                    className="max-h-56 object-contain rounded"
                  />
                </div>
              )}

              <dl className="divide-y divide-slate-100 text-xs">
                <div className="py-2 flex justify-between gap-4">
                  <dt className="text-slate-500">AI Detection</dt>
                  <dd className="font-medium text-slate-900 font-mono-tabular">
                    {inspectedFrame.ai_detection.predicted_class || 'Unavailable'} (
                    {formatConf(inspectedFrame.ai_detection.confidence)})
                  </dd>
                </div>
                <div className="py-2 flex justify-between gap-4">
                  <dt className="text-slate-500">Manipulation Detection</dt>
                  <dd className="font-medium text-slate-900 font-mono-tabular">
                    {inspectedFrame.manipulation_detection.predicted_class || 'Unavailable'} (
                    {formatConf(inspectedFrame.manipulation_detection.confidence)})
                  </dd>
                </div>
                <div className="py-2 flex justify-between gap-4">
                  <dt className="text-slate-500">ELA Indicator</dt>
                  <dd className="font-medium text-slate-900">
                    {String(inspectedFrame.forensic_findings?.ela?.indicator_level ?? 'N/A')}
                  </dd>
                </div>
                <div className="py-2 flex justify-between gap-4">
                  <dt className="text-slate-500">Noise Indicator</dt>
                  <dd className="font-medium text-slate-900">
                    {String(
                      inspectedFrame.forensic_findings?.noise_analysis?.indicator_level ?? 'N/A'
                    )}
                  </dd>
                </div>
              </dl>

              {inspectedFrame.error && (
                <p className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-xl p-3">
                  {inspectedFrame.error}
                </p>
              )}

              <button
                type="button"
                onClick={() => {
                  onSelectFrame(inspectedFrame.frame_number);
                  onNavigate('explainability');
                }}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800"
              >
                <ShieldCheck className="w-4 h-4" aria-hidden="true" />
                <span>Inspect Frame Explainability</span>
              </button>
            </div>
          ) : (
            <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white text-sm text-slate-500">
              Select a sampled frame from the timeline to inspect frame-level predictions and forensics.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
