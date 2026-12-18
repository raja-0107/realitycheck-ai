import { ArrowLeft, Info } from 'lucide-react';
import { artifactUrl } from '../services/apiClient';
import { AuthorizedImage } from '../components/AuthorizedImage';
import { StatusIndicator } from '../components/StatusIndicator';
import type { AnyAnalysisResponse, ExplainabilityOutput, PageRoute } from '../types/analysis';

interface ExplainabilityPageProps {
  result: AnyAnalysisResponse | null;
  selectedFrameNumber: number | null;
  onSelectFrame: (frameNumber: number) => void;
  onNavigate: (page: PageRoute) => void;
}

interface VisualPanelProps {
  title: string;
  subtitle: string;
  imageUrl: string | null;
  unavailableText: string;
}

function VisualPanel({ title, subtitle, imageUrl, unavailableText }: VisualPanelProps) {
  return (
    <div className="p-5 rounded-2xl border border-[#E8E5F5] bg-white space-y-3">
      <div>
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>
      </div>

      {imageUrl ? (
        <div className="rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] p-2 flex items-center justify-center min-h-[220px]">
          <AuthorizedImage src={imageUrl} alt={title} className="max-h-72 object-contain rounded" />
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-purple-200 bg-[#FAF9FE] p-6 min-h-[220px] flex flex-col items-center justify-center text-center gap-2">
          <Info className="w-5 h-5 text-slate-400" aria-hidden="true" />
          <p className="text-xs text-slate-500 max-w-xs">{unavailableText}</p>
        </div>
      )}
    </div>
  );
}

export function ExplainabilityPage({
  result,
  selectedFrameNumber,
  onSelectFrame,
  onNavigate,
}: ExplainabilityPageProps) {
  if (!result || result.media_type === 'audio') {
    return (
      <div className="max-w-3xl p-8 rounded-2xl border border-[#E8E5F5] bg-white space-y-4">
        <h1 className="text-xl font-bold text-slate-900">Visual Explainability Unavailable</h1>
        <p className="text-sm text-slate-600">
          {result?.media_type === 'audio'
            ? 'Audio spectrogram, Mel, waveform, and MFCC visualizations are displayed directly on the Audio Results view.'
            : 'Analyze an image or video or select a record from History to inspect Grad-CAM heatmaps, ELA maps, and noise visualizations.'}
        </p>
        <button
          type="button"
          onClick={() => onNavigate(result ? 'results' : 'image-analysis')}
          className="px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800"
        >
          {result ? 'Back to Results' : 'Analyze Image'}
        </button>
      </div>
    );
  }

  const isVideo = result.media_type === 'video';
  const completedFrames = isVideo
    ? result.frame_results.filter((f) => f.status === 'completed')
    : [];

  const activeFrame = isVideo
    ? completedFrames.find((f) => f.frame_number === selectedFrameNumber) ||
      completedFrames.find((f) => f.suspicious_indicator) ||
      completedFrames[0] ||
      null
    : null;

  const xai: ExplainabilityOutput | null = isVideo
    ? activeFrame?.explainability || null
    : result.explainability;

  const explanationEntries = xai?.explanations ? Object.entries(xai.explanations) : [];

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
          <h1 className="text-2xl font-bold text-slate-900">Explainable AI &amp; Visual Evidence</h1>
          <p className="text-xs text-slate-500 font-mono-tabular mt-1">
            Analysis ID: {result.analysis_id}
            {isVideo && activeFrame ? ` · Frame #${activeFrame.frame_number}` : ''}
          </p>
        </div>

        {isVideo && completedFrames.length > 0 && (
          <label className="text-xs font-medium text-slate-700 flex items-center gap-2">
            <span>Inspect Frame</span>
            <select
              value={activeFrame?.frame_number ?? ''}
              onChange={(e) => onSelectFrame(Number(e.target.value))}
              className="px-3 py-2 text-sm border border-[#E8E5F5] rounded-xl bg-white text-slate-900 font-mono-tabular"
            >
              {completedFrames.map((f) => (
                <option key={f.frame_number} value={f.frame_number}>
                  Frame #{f.frame_number} · {f.timestamp_formatted || `${f.timestamp_seconds}s`}
                  {f.suspicious_indicator ? ' (Flagged)' : ''}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {!xai ? (
        <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white text-sm text-slate-600">
          No completed frame explainability artifacts are available for this video.
        </div>
      ) : (
        <>
          <div className="p-5 rounded-2xl border border-[#E8E5F5] bg-purple-50/50 flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1 text-xs text-slate-700">
              <div className="font-semibold text-slate-900 text-sm">Model Attribution Status</div>
              <p>
                {xai.gradcam_available
                  ? `Grad-CAM computed from ${xai.target_model || 'EfficientNet-B0'} layer ${xai.target_layer || 'conv'}.`
                  : xai.reason ||
                    'Grad-CAM requires loaded TensorFlow/Keras classifier weights. Forensic visualizations remain available below.'}
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <StatusIndicator
                label={xai.gradcam_available ? 'Grad-CAM Ready' : 'Grad-CAM Unavailable'}
                tone={xai.gradcam_available ? 'nominal' : 'unavailable'}
              />
              <StatusIndicator
                label={xai.unet_available ? 'U-Net Mask Ready' : 'U-Net Unavailable'}
                tone={xai.unet_available ? 'nominal' : 'unavailable'}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            <VisualPanel
              title="Original Preview"
              subtitle="Decoded RGB media input"
              imageUrl={artifactUrl(result.analysis_id, xai.original_preview_path)}
              unavailableText="Original preview artifact is not stored for this entry."
            />

            <VisualPanel
              title="Grad-CAM Heatmap"
              subtitle="Gradient-weighted class activation map"
              imageUrl={
                xai.gradcam_available ? artifactUrl(result.analysis_id, xai.heatmap_path) : null
              }
              unavailableText={
                xai.reason || 'Grad-CAM heatmap unavailable because model weights are not loaded.'
              }
            />

            <VisualPanel
              title="Grad-CAM Overlay"
              subtitle="Heatmap blended onto the original image"
              imageUrl={
                xai.gradcam_available ? artifactUrl(result.analysis_id, xai.overlay_path) : null
              }
              unavailableText={
                xai.reason || 'Grad-CAM overlay unavailable because model weights are not loaded.'
              }
            />

            <VisualPanel
              title="Error Level Analysis (ELA)"
              subtitle="JPEG recompression difference intensity"
              imageUrl={artifactUrl(result.analysis_id, xai.ela_map_path)}
              unavailableText="ELA map was not saved for this analysis."
            />

            <VisualPanel
              title="Noise Residual Map"
              subtitle="3×3 median filter residual distribution"
              imageUrl={artifactUrl(result.analysis_id, xai.noise_map_path)}
              unavailableText="Noise residual map was not saved for this analysis."
            />

            <VisualPanel
              title="U-Net Localization Overlay"
              subtitle={
                xai.unet_available && xai.suspicious_area_ratio != null
                  ? `Estimated highlighted area: ${(xai.suspicious_area_ratio * 100).toFixed(2)}%`
                  : 'Optional region segmentation mask'
              }
              imageUrl={
                xai.unet_available
                  ? artifactUrl(result.analysis_id, xai.unet_overlay_path || xai.mask_path)
                  : null
              }
              unavailableText="Optional U-Net segmentation weights are not loaded; no fabricated localization mask is shown."
            />

            {(xai.manipulation_heatmap_path || xai.manipulation_overlay_path) && (
              <VisualPanel
                title="Manipulation Classifier Grad-CAM"
                subtitle={`Layer: ${xai.secondary_layer || 'conv'}`}
                imageUrl={artifactUrl(
                  result.analysis_id,
                  xai.manipulation_overlay_path || xai.manipulation_heatmap_path
                )}
                unavailableText="Manipulation Grad-CAM unavailable."
              />
            )}

            <VisualPanel
              title="2D FFT Frequency Spectrum"
              subtitle="Log-magnitude frequency transform for synthetic upsampling grid peaks"
              imageUrl={artifactUrl(result.analysis_id, xai.fft_map_path)}
              unavailableText="2D FFT frequency spectrum was not generated for this analysis."
            />

            <VisualPanel
              title="JPEG Double-Compression Ghost Map"
              subtitle="Multi-quality recompression dip map for spliced regions"
              imageUrl={artifactUrl(result.analysis_id, xai.jpeg_ghost_map_path)}
              unavailableText="JPEG ghost map is generated for full image forensic inspections."
            />

            <VisualPanel
              title="Copy-Move Clone Detection Overlay"
              subtitle="ORB self-matching keypoint displacement clusters"
              imageUrl={artifactUrl(result.analysis_id, xai.copy_move_map_path)}
              unavailableText="Copy-move clone overlay is generated for full image forensic inspections."
            />
          </div>

          {explanationEntries.length > 0 && (
            <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white space-y-3">
              <h2 className="text-base font-semibold text-slate-900">How to Read These Visuals</h2>
              <dl className="divide-y divide-slate-100 text-xs">
                {explanationEntries.map(([key, text]) => (
                  <div key={key} className="py-2.5 space-y-1">
                    <dt className="font-semibold text-slate-800 uppercase">{key}</dt>
                    <dd className="text-slate-600 leading-relaxed">{text}</dd>
                  </div>
                ))}
              </dl>
            </div>
          )}

          {xai.limitations && xai.limitations.length > 0 && (
            <div className="p-5 rounded-2xl border border-[#E8E5F5] bg-white space-y-2">
              <h2 className="text-sm font-semibold text-slate-900">Visual Evidence Limitations</h2>
              <ul className="space-y-1 text-xs text-slate-600 list-disc pl-5">
                {xai.limitations.map((lim, idx) => (
                  <li key={idx}>{lim}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </div>
  );
}
