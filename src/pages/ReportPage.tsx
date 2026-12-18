import { useState } from 'react';
import { ArrowLeft, Download, FileText, Loader2 } from 'lucide-react';
import { apiClient } from '../services/apiClient';
import { ErrorBanner, StatusIndicator } from '../components/StatusIndicator';
import type { AnyAnalysisResponse, PageRoute, ReportGenerateResponse } from '../types/analysis';

interface ReportPageProps {
  result: AnyAnalysisResponse | null;
  onNavigate: (page: PageRoute) => void;
}

const MANDATORY_DISCLAIMER =
  'This report contains automated model predictions and digital forensic indicators. ' +
  'It does not constitute definitive proof of authenticity or manipulation. ' +
  'Results should be interpreted with appropriate technical context and, where necessary, independent expert review.';

export function ReportPage({ result, onNavigate }: ReportPageProps) {
  const [generating, setGenerating] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [reportInfo, setReportInfo] = useState<ReportGenerateResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!result) {
    return (
      <div className="max-w-3xl p-8 rounded-2xl border border-[#E8E5F5] bg-white space-y-4">
        <h1 className="text-xl font-bold text-slate-900">No Investigation Selected</h1>
        <p className="text-sm text-slate-600">
          Run a new image, video, or audio analysis or open a stored investigation from History to generate and download a PDF report.
        </p>
        <div className="flex gap-3">
          <button
            type="button"
            onClick={() => onNavigate('new-analysis')}
            className="px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800"
          >
            Start Analysis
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

  const isVideo = result.media_type === 'video';
  const isAudio = result.media_type === 'audio';

  const filename = isVideo
    ? result.video_information.filename
    : isAudio
    ? result.audio_metadata.filename
    : result.file_information.filename;

  const overallLabel = isVideo
    ? result.overall_assessment?.label || result.analysis_summary.overall_assessment
    : result.overall_assessment.label;

  const overallExplanation = isVideo
    ? result.overall_assessment?.explanation ||
      `Analyzed ${result.analysis_summary.frames_analyzed} frames (${result.analysis_summary.suspicious_frames} flagged).`
    : result.overall_assessment.explanation;

  const repFrame = isVideo
    ? result.frame_results.find((f) => f.status === 'completed') || null
    : null;
  const aiDet = isVideo ? repFrame?.ai_detection : isAudio ? result.synthetic_audio_detection : result.ai_detection;
  const manipDet = isVideo ? repFrame?.manipulation_detection : isAudio ? null : result.manipulation_detection;
  const forensics = isVideo ? repFrame?.forensic_findings : isAudio ? null : result.forensic_analysis;
  const xai = isVideo ? repFrame?.explainability : isAudio ? null : result.explainability;

  const handleGenerate = async () => {
    setGenerating(true);
    setError(null);
    try {
      const res = await apiClient.generateReport(result.analysis_id);
      setReportInfo(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PDF report generation failed.');
    } finally {
      setGenerating(false);
    }
  };

  const handleDownload = async () => {
    setDownloading(true);
    setError(null);
    try {
      if (!reportInfo && !result.report_available) {
        const res = await apiClient.generateReport(result.analysis_id);
        setReportInfo(res);
      }
      await apiClient.downloadReport(result.analysis_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PDF download failed.');
    } finally {
      setDownloading(false);
    }
  };

  const readyToDownload = Boolean(reportInfo || result.report_available);

  return (
    <div className="max-w-4xl space-y-6">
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
          <h1 className="text-2xl font-bold text-slate-900">PDF Investigation Report</h1>
          <p className="text-xs text-slate-500 font-mono-tabular mt-1">
            Analysis ID: {result.analysis_id} · {filename}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => void handleGenerate()}
            disabled={generating || downloading}
            className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 disabled:opacity-60"
          >
            {generating ? (
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
            ) : (
              <FileText className="w-4 h-4" aria-hidden="true" />
            )}
            <span>{generating ? 'Generating PDF...' : readyToDownload ? 'Regenerate PDF' : 'Generate PDF'}</span>
          </button>

          <button
            type="button"
            onClick={() => void handleDownload()}
            disabled={generating || downloading}
            className={`inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold rounded-xl border transition-colors ${
              readyToDownload
                ? 'text-purple-800 bg-purple-50 border-purple-300 hover:bg-purple-100'
                : 'text-slate-700 bg-white border-[#E8E5F5] hover:bg-slate-50'
            }`}
          >
            {downloading ? (
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
            ) : (
              <Download className="w-4 h-4" aria-hidden="true" />
            )}
            <span>{downloading ? 'Downloading...' : 'Download PDF'}</span>
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {reportInfo && (
        <div className="p-4 rounded-xl border border-emerald-200 bg-emerald-50 flex flex-wrap items-center justify-between gap-3 text-sm text-emerald-900">
          <span>PDF investigation report generated and ready for download.</span>
          <StatusIndicator label="PDF Ready" tone="nominal" />
        </div>
      )}

      {/* Structured Report Preview */}
      <div className="rounded-2xl border border-[#E8E5F5] bg-white divide-y divide-slate-200">
        <div className="p-6 space-y-2">
          <div className="text-xs font-bold tracking-wider text-purple-700 uppercase">
            Section 1 · Report Cover
          </div>
          <h2 className="text-lg font-bold text-slate-900">
            REALITYCHECK AI — Authenticity &amp; Forensic Investigation Report
          </h2>
          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600 font-mono-tabular">
            <span>Report ID: {result.analysis_id}</span>
            <span>·</span>
            <span>Media: {result.media_type.toUpperCase()}</span>
            <span>·</span>
            <StatusIndicator label={overallLabel} />
          </div>
        </div>

        <div className="p-6 space-y-2">
          <div className="text-xs font-bold tracking-wider text-purple-700 uppercase">
            Section 2 · Media Information
          </div>
          <p className="text-sm text-slate-700 font-mono-tabular">
            {isVideo
              ? `${filename} · ${result.video_information.resolution} · ${result.video_information.duration_seconds}s @ ${result.video_information.fps} fps · ${result.video_information.total_frames} frames`
              : isAudio
              ? `${filename} · ${result.audio_metadata.audio_format} · ${result.audio_metadata.duration_seconds}s · ${result.audio_metadata.sample_rate} Hz · ${result.audio_metadata.channels} ch`
              : `${filename} · ${result.file_information.format} · ${result.file_information.width} × ${result.file_information.height} px`}
          </p>
        </div>

        <div className="p-6 grid grid-cols-1 sm:grid-cols-2 gap-6">
          <div className="space-y-1.5">
            <div className="text-xs font-bold tracking-wider text-purple-700 uppercase">
              Section 3 · {isAudio ? 'Synthetic Audio Detection' : 'AI Detection'}
            </div>
            <p className="text-sm font-medium text-slate-900">
              {aiDet?.predicted_class || 'Unavailable'}
              {aiDet?.confidence != null ? ` (${(aiDet.confidence * 100).toFixed(2)}%)` : ''}
            </p>
            <p className="text-xs text-slate-500">Status: {aiDet?.status || 'unavailable'}</p>
          </div>

          <div className="space-y-1.5">
            <div className="text-xs font-bold tracking-wider text-purple-700 uppercase">
              Section 4 · {isAudio ? 'Acoustic Signal Summary' : 'Manipulation Detection'}
            </div>
            {isAudio ? (
              <p className="text-xs text-slate-700 font-mono-tabular">
                Noise Floor: {result.noise_analysis.noise_floor_dbfs} dBFS · SNR:{' '}
                {result.noise_analysis.snr_estimate_db} dB ·{' '}
                {result.spectral_features.n_mfcc} MFCC bands
              </p>
            ) : (
              <>
                <p className="text-sm font-medium text-slate-900">
                  {manipDet?.predicted_class || 'Unavailable'}
                  {manipDet?.confidence != null ? ` (${(manipDet.confidence * 100).toFixed(2)}%)` : ''}
                </p>
                <p className="text-xs text-slate-500">Status: {manipDet?.status || 'unavailable'}</p>
              </>
            )}
          </div>
        </div>

        {!isAudio && (
          <div className="p-6 space-y-2">
            <div className="text-xs font-bold tracking-wider text-purple-700 uppercase">
              Section 5 · Digital Forensic Analysis
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="p-3 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                <div className="text-slate-500">ELA Indicator</div>
                <div className="font-semibold text-slate-900 mt-0.5">
                  {String(forensics?.ela?.indicator_level ?? 'N/A')}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                <div className="text-slate-500">EXIF Present</div>
                <div className="font-semibold text-slate-900 mt-0.5">
                  {forensics?.exif?.exif_present ? 'Yes' : 'No'}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                <div className="text-slate-500">Noise Indicator</div>
                <div className="font-semibold text-slate-900 mt-0.5">
                  {String(forensics?.noise_analysis?.indicator_level ?? 'N/A')}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                <div className="text-slate-500">JPEG Blockiness</div>
                <div className="font-semibold text-slate-900 mt-0.5 font-mono-tabular">
                  {String(forensics?.jpeg_analysis?.blockiness_8x8_ratio ?? 'N/A')}
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="p-6 space-y-2">
          <div className="text-xs font-bold tracking-wider text-purple-700 uppercase">
            Section 6 &amp; 7 · Visual Evidence &amp; Timeline / Segments
          </div>
          <p className="text-xs text-slate-600">
            {isAudio
              ? `Waveform, Spectrogram, Mel Spectrogram, and MFCC PNGs plus ${result.segments.length} timestamped acoustic segments are embedded directly into the exported PDF.`
              : isVideo
              ? `Grad-CAM: ${xai?.gradcam_available ? 'Included' : 'Unavailable'} · Frames extracted: ${result.analysis_summary.frames_extracted} · Timeline table and key frame thumbnails embedded in PDF.`
              : `Grad-CAM: ${xai?.gradcam_available ? 'Included in PDF' : 'Unavailable'} · ELA & Noise Maps: ${xai?.ela_map_path || xai?.noise_map_path ? 'Included in PDF' : 'Not saved'} · U-Net: ${xai?.unet_available ? 'Included' : 'Unavailable'}.`}
          </p>
        </div>

        <div className="p-6 space-y-2">
          <div className="text-xs font-bold tracking-wider text-purple-700 uppercase">
            Section 8 · Overall Assessment &amp; Limitations
          </div>
          <p className="text-sm text-slate-700">{overallExplanation}</p>
        </div>

        <div className="p-6 bg-purple-50/50 space-y-2">
          <div className="text-xs font-bold tracking-wider text-purple-700 uppercase">
            Section 9 · Mandatory Disclaimer
          </div>
          <p className="text-xs text-slate-700 leading-relaxed">{MANDATORY_DISCLAIMER}</p>
        </div>
      </div>
    </div>
  );
}
