import { useRef, useState } from 'react';
import {
  ArrowLeftRight,
  Columns2,
  Loader2,
  Search,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
} from 'lucide-react';
import { ErrorBanner, StatusIndicator } from '../components/StatusIndicator';
import { apiClient } from '../services/apiClient';
import type { MediaCompareResponse } from '../types/lab';

const ACCEPT_MEDIA =
  '.jpg,.jpeg,.png,.webp,.mp3,.wav,.flac,.m4a,.aac,.ogg,.mp4,.avi,.mov,.mkv,.webm';

function formatBytes(bytes?: number | null): string {
  if (bytes === undefined || bytes === null || Number.isNaN(bytes)) return 'N/A';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function MediaDiffLabPage() {
  const leftInputRef = useRef<HTMLInputElement | null>(null);
  const rightInputRef = useRef<HTMLInputElement | null>(null);

  const [leftFile, setLeftFile] = useState<File | null>(null);
  const [rightFile, setRightFile] = useState<File | null>(null);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [diffResult, setDiffResult] = useState<MediaCompareResponse | null>(null);

  const [visualMode, setVisualMode] = useState<'side-by-side' | 'pixel-diff' | 'ela-delta'>(
    'side-by-side'
  );
  const [metaFilter, setMetaFilter] = useState<'all' | 'removed' | 'modified' | 'added'>('all');
  const [metaSearch, setMetaSearch] = useState('');

  const handleSwapFiles = () => {
    setLeftFile(rightFile);
    setRightFile(leftFile);
    setDiffResult(null);
  };

  const handleRunCompare = async () => {
    if (!leftFile || !rightFile) {
      setError('Select both a Left (Reference) file and a Right (Comparison) file.');
      return;
    }
    setComparing(true);
    setError(null);
    try {
      const res = await apiClient.compareMedia(leftFile, rightFile);
      setDiffResult(res);
      setVisualMode('side-by-side');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Media comparison failed.');
    } finally {
      setComparing(false);
    }
  };

  const q = metaSearch.trim().toLowerCase();
  const filteredRemoved = (diffResult?.metadata_diff.removed || []).filter(
    (item) => !q || item.key.toLowerCase().includes(q) || item.value.toLowerCase().includes(q)
  );
  const filteredAdded = (diffResult?.metadata_diff.added || []).filter(
    (item) => !q || item.key.toLowerCase().includes(q) || item.value.toLowerCase().includes(q)
  );
  const filteredModified = (diffResult?.metadata_diff.modified || []).filter(
    (item) =>
      !q ||
      item.key.toLowerCase().includes(q) ||
      item.left_value.toLowerCase().includes(q) ||
      item.right_value.toLowerCase().includes(q)
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">
          Side-by-Side Media &amp; Metadata Diff Lab
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Compare two images, audio tracks, or videos across SHA-256 identity, stripped EXIF/XMP/ID3/C2PA
          tags, structural similarity (SSIM/PSNR), amplified Pixel Diff heatmaps, and ELA deltas.
        </p>
      </div>

      {/* Dual File Selector Panel */}
      <div className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-5">
        {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

        <div className="grid grid-cols-1 lg:grid-cols-11 gap-4 items-stretch">
          <div
            role="button"
            tabIndex={0}
            onClick={() => leftInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') leftInputRef.current?.click();
            }}
            className="lg:col-span-5 rounded-xl border-2 border-dashed border-purple-200 bg-[#FAF9FE] hover:border-[#6C4AE2] p-5 cursor-pointer flex flex-col justify-center text-center transition-colors"
          >
            <input
              ref={leftInputRef}
              type="file"
              accept={ACCEPT_MEDIA}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) {
                  setLeftFile(f);
                  setError(null);
                }
              }}
            />
            <UploadCloud className="w-7 h-7 text-[#6C4AE2] mx-auto mb-2" aria-hidden="true" />
            <div className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
              Left · Reference Asset
            </div>
            {leftFile ? (
              <div className="mt-2 space-y-0.5">
                <div className="text-sm font-bold text-slate-900 break-all">{leftFile.name}</div>
                <div className="text-xs text-slate-600 font-mono-tabular">
                  {formatBytes(leftFile.size)}
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500 mt-1">
                Click to select original or baseline Image / Audio / Video
              </p>
            )}
          </div>

          <div className="lg:col-span-1 flex items-center justify-center">
            <button
              type="button"
              onClick={handleSwapFiles}
              aria-label="Swap left and right files"
              className="p-2.5 rounded-xl border border-[#E8E5F5] bg-white hover:bg-[#F5F2FF] text-[#6C4AE2] transition-colors"
            >
              <ArrowLeftRight className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          <div
            role="button"
            tabIndex={0}
            onClick={() => rightInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') rightInputRef.current?.click();
            }}
            className="lg:col-span-5 rounded-xl border-2 border-dashed border-purple-200 bg-[#FAF9FE] hover:border-[#6C4AE2] p-5 cursor-pointer flex flex-col justify-center text-center transition-colors"
          >
            <input
              ref={rightInputRef}
              type="file"
              accept={ACCEPT_MEDIA}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) {
                  setRightFile(f);
                  setError(null);
                }
              }}
            />
            <UploadCloud className="w-7 h-7 text-[#6C4AE2] mx-auto mb-2" aria-hidden="true" />
            <div className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
              Right · Comparison Asset
            </div>
            {rightFile ? (
              <div className="mt-2 space-y-0.5">
                <div className="text-sm font-bold text-slate-900 break-all">{rightFile.name}</div>
                <div className="text-xs text-slate-600 font-mono-tabular">
                  {formatBytes(rightFile.size)}
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500 mt-1">
                Click to select edited, re-encoded, or suspect asset
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-100">
          <span className="text-xs text-slate-500">
            Compares full cryptographic hashes, EXIF/XMP/PNG/ID3/RIFF/Vorbis/Container fields, C2PA
            provenance, and pixel/spectral deltas.
          </span>
          <button
            type="button"
            disabled={comparing || !leftFile || !rightFile}
            onClick={handleRunCompare}
            className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-[#6C4AE2] rounded-xl hover:bg-purple-800 disabled:opacity-60 transition-colors"
          >
            {comparing ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                <span>Computing Forensic Diff...</span>
              </>
            ) : (
              <>
                <Columns2 className="w-4 h-4" aria-hidden="true" />
                <span>Compare Assets Side-by-Side</span>
              </>
            )}
          </button>
        </div>
      </div>

      {diffResult && (
        <div className="space-y-6">
          {/* Top Summary Strip */}
          <div className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                {diffResult.identical_bytes ? (
                  <ShieldCheck className="w-5 h-5 text-emerald-600" aria-hidden="true" />
                ) : (
                  <ShieldAlert className="w-5 h-5 text-[#6C4AE2]" aria-hidden="true" />
                )}
                <div>
                  <h2 className="text-base font-bold text-slate-900">
                    {diffResult.identical_bytes
                      ? 'Bit-for-Bit Identical Assets'
                      : 'Asset Differences Detected'}
                  </h2>
                  <p className="text-xs text-slate-500 font-mono-tabular">
                    {diffResult.left.format} ({formatBytes(diffResult.left.file_size_bytes)}) vs.{' '}
                    {diffResult.right.format} ({formatBytes(diffResult.right.file_size_bytes)}) ·
                    Size Delta: {diffResult.file_size_delta_bytes >= 0 ? '+' : ''}
                    {diffResult.file_size_delta_bytes} B
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <StatusIndicator
                  label={diffResult.identical_bytes ? 'SHA-256 Match' : 'SHA-256 Diverged'}
                  tone={diffResult.identical_bytes ? 'nominal' : 'warning'}
                />
                {diffResult.provenance_diff.c2pa_stripped && (
                  <StatusIndicator label="C2PA Stripped in Right" tone="suspicious" />
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono-tabular pt-2 border-t border-slate-100">
              <div className="p-3 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5] space-y-1">
                <div className="font-sans font-semibold text-slate-800">
                  Left: {diffResult.left.filename}
                </div>
                <div className="text-slate-600 break-all">SHA-256: {diffResult.left.sha256}</div>
                <div className="text-slate-700">
                  C2PA: {diffResult.left.c2pa_status} · AI Tool: {diffResult.left.ai_tool} (
                  {diffResult.left.ai_tool_status}) · Editor: {diffResult.left.editing_app}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5] space-y-1">
                <div className="font-sans font-semibold text-slate-800">
                  Right: {diffResult.right.filename}
                </div>
                <div className="text-slate-600 break-all">SHA-256: {diffResult.right.sha256}</div>
                <div className="text-slate-700">
                  C2PA: {diffResult.right.c2pa_status} · AI Tool: {diffResult.right.ai_tool} (
                  {diffResult.right.ai_tool_status}) · Editor: {diffResult.right.editing_app}
                </div>
              </div>
            </div>

            <ul className="space-y-1 text-xs text-slate-700 list-disc pl-5">
              {diffResult.diff_summary_notes.map((n, idx) => (
                <li key={idx}>{n}</li>
              ))}
            </ul>
          </div>

          {/* Visual Pixel & ELA Diff Section (Images) */}
          {diffResult.visual_diff?.available && (
            <div className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
                <div>
                  <h2 className="text-base font-bold text-slate-900">
                    Visual Pixel &amp; ELA Difference Lab
                  </h2>
                  <p className="text-xs text-slate-500 font-mono-tabular">
                    SSIM: {diffResult.visual_diff.ssim?.toFixed(4)} · PSNR:{' '}
                    {diffResult.visual_diff.psnr_db?.toFixed(2)} dB · MAE:{' '}
                    {diffResult.visual_diff.mae?.toFixed(3)} · Changed Pixels:{' '}
                    {((diffResult.visual_diff.changed_pixel_ratio || 0) * 100).toFixed(2)}%
                    {diffResult.visual_diff.ela_mean_delta !== null &&
                    diffResult.visual_diff.ela_mean_delta !== undefined
                      ? ` · ELA Mean Delta: ${diffResult.visual_diff.ela_mean_delta}`
                      : ''}
                  </p>
                </div>

                <div className="flex items-center gap-1 p-1 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                  <button
                    type="button"
                    onClick={() => setVisualMode('side-by-side')}
                    className={`px-3 py-1.5 text-xs font-semibold rounded-lg ${
                      visualMode === 'side-by-side' ? 'bg-[#6C4AE2] text-white' : 'text-slate-600'
                    }`}
                  >
                    Side-by-Side
                  </button>
                  <button
                    type="button"
                    onClick={() => setVisualMode('pixel-diff')}
                    className={`px-3 py-1.5 text-xs font-semibold rounded-lg ${
                      visualMode === 'pixel-diff' ? 'bg-[#6C4AE2] text-white' : 'text-slate-600'
                    }`}
                  >
                    Pixel Diff Heatmap
                  </button>
                  {diffResult.visual_diff.ela_delta_data_url && (
                    <button
                      type="button"
                      onClick={() => setVisualMode('ela-delta')}
                      className={`px-3 py-1.5 text-xs font-semibold rounded-lg ${
                        visualMode === 'ela-delta' ? 'bg-[#6C4AE2] text-white' : 'text-slate-600'
                      }`}
                    >
                      ELA Residual Delta
                    </button>
                  )}
                </div>
              </div>

              {visualMode === 'side-by-side' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                  <div className="space-y-2">
                    <div className="text-xs font-semibold text-slate-700 font-mono-tabular">
                      Left ({diffResult.visual_diff.left_dimensions})
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-2 flex items-center justify-center min-h-[240px]">
                      {diffResult.visual_diff.left_preview_data_url && (
                        <img
                          src={diffResult.visual_diff.left_preview_data_url}
                          alt="Left comparison asset"
                          className="max-h-80 object-contain rounded"
                        />
                      )}
                    </div>
                  </div>
                  <div className="space-y-2">
                    <div className="text-xs font-semibold text-slate-700 font-mono-tabular">
                      Right ({diffResult.visual_diff.right_dimensions})
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-2 flex items-center justify-center min-h-[240px]">
                      {diffResult.visual_diff.right_preview_data_url && (
                        <img
                          src={diffResult.visual_diff.right_preview_data_url}
                          alt="Right comparison asset"
                          className="max-h-80 object-contain rounded"
                        />
                      )}
                    </div>
                  </div>
                </div>
              )}

              {visualMode === 'pixel-diff' &&
                diffResult.visual_diff.pixel_diff_heatmap_data_url && (
                  <div className="space-y-2">
                    <p className="text-xs text-slate-500">
                      Bright inferno hotspots reveal exact pixel modifications or crop/compression
                      shifts (4.5× amplified absolute difference).
                    </p>
                    <div className="rounded-xl border border-slate-200 bg-slate-950 p-3 flex items-center justify-center">
                      <img
                        src={diffResult.visual_diff.pixel_diff_heatmap_data_url}
                        alt="Amplified pixel difference heatmap"
                        className="max-h-96 object-contain rounded"
                      />
                    </div>
                  </div>
                )}

              {visualMode === 'ela-delta' && diffResult.visual_diff.ela_delta_data_url && (
                <div className="space-y-2">
                  <p className="text-xs text-slate-500">
                    Absolute shift in Error Level Analysis (ELA) residuals between Left and Right
                    versions, isolating pasted regions or re-saved layers.
                  </p>
                  <div className="rounded-xl border border-slate-200 bg-slate-950 p-3 flex items-center justify-center">
                    <img
                      src={diffResult.visual_diff.ela_delta_data_url}
                      alt="ELA residual delta map"
                      className="max-h-96 object-contain rounded"
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Audio Diff Section */}
          {diffResult.audio_diff?.available && (
            <div className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-4">
              <h2 className="text-base font-bold text-slate-900">Audio Stream &amp; Spectral Diff</h2>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs font-mono-tabular">
                <div className="p-3.5 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                  <div className="font-sans text-slate-500">Duration Delta</div>
                  <div className="text-base font-bold text-slate-900 mt-0.5">
                    {diffResult.audio_diff.duration_delta_seconds !== null &&
                    diffResult.audio_diff.duration_delta_seconds !== undefined
                      ? `${diffResult.audio_diff.duration_delta_seconds}s`
                      : 'N/A'}
                  </div>
                </div>
                <div className="p-3.5 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                  <div className="font-sans text-slate-500">Spectral Centroid (L vs R)</div>
                  <div className="text-base font-bold text-slate-900 mt-0.5">
                    {diffResult.audio_diff.dsp_available
                      ? `${diffResult.audio_diff.left_centroid_hz} Hz vs ${diffResult.audio_diff.right_centroid_hz} Hz`
                      : 'Audio DSP Unavailable'}
                  </div>
                </div>
                <div className="p-3.5 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                  <div className="font-sans text-slate-500">Estimated SNR (L vs R)</div>
                  <div className="text-base font-bold text-slate-900 mt-0.5">
                    {diffResult.audio_diff.dsp_available
                      ? `${diffResult.audio_diff.left_snr_db ?? '—'} dB vs ${diffResult.audio_diff.right_snr_db ?? '—'} dB`
                      : 'N/A'}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Structured Metadata Tag Diff */}
          <div className="rounded-2xl border border-[#E8E5F5] bg-white overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-bold text-slate-900">
                  Metadata Tag Diff ({diffResult.metadata_diff.total_left_tags} Left ·{' '}
                  {diffResult.metadata_diff.total_right_tags} Right ·{' '}
                  {diffResult.metadata_diff.unchanged_count} Unchanged)
                </h2>
                <p className="text-xs text-slate-500 font-mono-tabular">
                  Removed: {diffResult.metadata_diff.removed.length} · Modified:{' '}
                  {diffResult.metadata_diff.modified.length} · Added:{' '}
                  {diffResult.metadata_diff.added.length}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <div className="relative">
                  <Search
                    className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2"
                    aria-hidden="true"
                  />
                  <input
                    type="search"
                    value={metaSearch}
                    onChange={(e) => setMetaSearch(e.target.value)}
                    placeholder="Filter tag keys or values..."
                    className="pl-8 pr-3 py-1.5 text-xs rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] focus:outline-none focus:border-[#6C4AE2] focus:bg-white"
                  />
                </div>

                <div className="flex items-center gap-1 p-1 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                  {(
                    [
                      ['all', 'All'],
                      ['removed', `Removed (${diffResult.metadata_diff.removed.length})`],
                      ['modified', `Modified (${diffResult.metadata_diff.modified.length})`],
                      ['added', `Added (${diffResult.metadata_diff.added.length})`],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setMetaFilter(id)}
                      className={`px-2.5 py-1 text-xs font-semibold rounded-lg ${
                        metaFilter === id ? 'bg-[#6C4AE2] text-white' : 'text-slate-600'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="divide-y divide-slate-100">
              {(metaFilter === 'all' || metaFilter === 'removed') && filteredRemoved.length > 0 && (
                <div className="p-5 space-y-2">
                  <div className="text-xs font-bold text-rose-700">
                    Removed / Stripped in Right Asset ({filteredRemoved.length})
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left font-mono-tabular">
                      <tbody className="divide-y divide-slate-100">
                        {filteredRemoved.map((item) => (
                          <tr key={item.key}>
                            <td className="py-2 pr-4 font-semibold text-slate-800 w-1/3">
                              {item.key}
                            </td>
                            <td className="py-2 text-rose-700 break-all">- {item.value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {(metaFilter === 'all' || metaFilter === 'modified') && filteredModified.length > 0 && (
                <div className="p-5 space-y-2">
                  <div className="text-xs font-bold text-amber-700">
                    Modified Values ({filteredModified.length})
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left font-mono-tabular">
                      <thead className="text-slate-500 border-b border-slate-200">
                        <tr>
                          <th className="pb-2 pr-4">Tag Key</th>
                          <th className="pb-2 pr-4">Left Value</th>
                          <th className="pb-2">Right Value</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {filteredModified.map((item) => (
                          <tr key={item.key}>
                            <td className="py-2 pr-4 font-semibold text-slate-800">{item.key}</td>
                            <td className="py-2 pr-4 text-slate-600 break-all">
                              {item.left_value}
                            </td>
                            <td className="py-2 text-amber-800 break-all">{item.right_value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {(metaFilter === 'all' || metaFilter === 'added') && filteredAdded.length > 0 && (
                <div className="p-5 space-y-2">
                  <div className="text-xs font-bold text-emerald-700">
                    Added in Right Asset ({filteredAdded.length})
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left font-mono-tabular">
                      <tbody className="divide-y divide-slate-100">
                        {filteredAdded.map((item) => (
                          <tr key={item.key}>
                            <td className="py-2 pr-4 font-semibold text-slate-800 w-1/3">
                              {item.key}
                            </td>
                            <td className="py-2 text-emerald-700 break-all">+ {item.value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {filteredRemoved.length === 0 &&
                filteredModified.length === 0 &&
                filteredAdded.length === 0 && (
                  <div className="p-6 text-center text-xs text-slate-500">
                    No metadata tag differences match the current filter.
                  </div>
                )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
