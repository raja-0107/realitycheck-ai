import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AudioLines,
  Film,
  Fingerprint,
  Image as ImageIcon,
  Loader2,
  Search,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { AttributionResultsView } from '../components/AttributionResultsView';
import { ErrorBanner } from '../components/StatusIndicator';
import { apiClient } from '../services/apiClient';
import type {
  AttributionHistoryItem,
  AttributionMediaType,
  AttributionResponse,
} from '../types/attribution';

const MEDIA_SPECS: Record<
  AttributionMediaType,
  {
    label: string;
    extensions: string[];
    accept: string;
    maxMb: number;
    description: string;
  }
> = {
  image: {
    label: 'Image',
    extensions: ['.jpg', '.jpeg', '.png', '.webp'],
    accept: '.jpg,.jpeg,.png,.webp',
    maxMb: 20,
    description: 'EXIF, XMP, IPTC, PNG generation chunks, C2PA Content Credentials, and Keras models.',
  },
  video: {
    label: 'Video',
    extensions: ['.mp4', '.avi', '.mov', '.mkv', '.webm'],
    accept: '.mp4,.avi,.mov,.mkv,.webm',
    maxMb: 200,
    description: 'FFprobe container & separate video/audio streams, XMP, C2PA, and frame AI detection.',
  },
  audio: {
    label: 'Audio',
    extensions: ['.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg'],
    accept: '.mp3,.wav,.flac,.m4a,.aac,.ogg',
    maxMb: 50,
    description: 'ID3v1/v2, RIFF INFO/bext, Vorbis comments, FFprobe codecs, XMP, and C2PA verification.',
  },
};

function statusTextColor(status: string): string {
  const s = (status || '').toUpperCase();
  if (s === 'VERIFIED') return 'text-emerald-700';
  if (s === 'METADATA MATCH' || s === 'POSSIBLE MATCH') return 'text-amber-700';
  return 'text-slate-500';
}

export function MediaOriginIntelligencePage() {
  const inputRef = useRef<HTMLInputElement | null>(null);

  const [mediaType, setMediaType] = useState<AttributionMediaType>('image');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [includeGroq, setIncludeGroq] = useState(true);
  const [sampleInterval, setSampleInterval] = useState(1.0);
  const [segmentSeconds, setSegmentSeconds] = useState(2.0);
  const [dragActive, setDragActive] = useState(false);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [loadingRecord, setLoadingRecord] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeResult, setActiveResult] = useState<AttributionResponse | null>(null);

  const [history, setHistory] = useState<AttributionHistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [historySearch, setHistorySearch] = useState('');
  const [historyTypeFilter, setHistoryTypeFilter] = useState<'all' | AttributionMediaType>('all');

  const spec = MEDIA_SPECS[mediaType];

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const items = await apiClient.getAttributionHistory();
      setHistory(Array.isArray(items) ? items : []);
    } catch {
      // Backend attribution history route may be empty or pending initialization
      setHistory([]);
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleSelectMediaType = (nextType: AttributionMediaType) => {
    if (nextType === mediaType) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setMediaType(nextType);
    setSelectedFile(null);
    setPreviewUrl(null);
    setError(null);
  };

  const handleFile = (file: File) => {
    setError(null);
    const dotIdx = file.name.lastIndexOf('.');
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : '';
    if (!spec.extensions.includes(ext)) {
      setError(
        `Unsupported ${spec.label.toLowerCase()} format '${ext || 'unknown'}'. Allowed: ${spec.extensions.join(', ').toUpperCase()}.`
      );
      return;
    }
    if (file.size <= 0) {
      setError('Selected file is empty.');
      return;
    }
    if (file.size > spec.maxMb * 1024 * 1024) {
      setError(`${spec.label} file exceeds the ${spec.maxMb} MB maximum upload size.`);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleRunAttribution = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setError(null);
    try {
      let res: AttributionResponse;
      if (mediaType === 'image') {
        res = await apiClient.attributeImage(selectedFile, includeGroq);
      } else if (mediaType === 'video') {
        res = await apiClient.attributeVideo(selectedFile, sampleInterval, includeGroq);
      } else {
        res = await apiClient.attributeAudio(selectedFile, segmentSeconds, includeGroq);
      }
      setActiveResult(res);
      void loadHistory();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Media origin attribution could not be completed.'
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleOpenInvestigation = async (investigationId: string) => {
    setLoadingRecord(true);
    setError(null);
    try {
      const res = await apiClient.getAttributionResult(investigationId);
      setActiveResult(res);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Unable to load saved attribution record.'
      );
    } finally {
      setLoadingRecord(false);
    }
  };

  const handleRequestExplanation = async (investigationId: string) => {
    const updated = await apiClient.explainAttribution(investigationId);
    setActiveResult(updated);
  };

  if (activeResult) {
    return (
      <AttributionResultsView
        result={activeResult}
        onStartNew={() => {
          setActiveResult(null);
          setSelectedFile(null);
          if (previewUrl) URL.revokeObjectURL(previewUrl);
          setPreviewUrl(null);
          setError(null);
        }}
        onDownloadReport={(id) => apiClient.downloadAttributionReport(id)}
        onRequestExplanation={handleRequestExplanation}
      />
    );
  }

  const filteredHistory = history.filter((item) => {
    if (historyTypeFilter !== 'all' && item.media_type !== historyTypeFilter) return false;
    if (historySearch.trim()) {
      const q = historySearch.toLowerCase();
      return (
        item.filename.toLowerCase().includes(q) ||
        item.ai_tool.toLowerCase().includes(q) ||
        item.editing_app.toLowerCase().includes(q) ||
        item.classification.toLowerCase().includes(q)
      );
    }
    return true;
  });

  return (
    <div className="max-w-5xl space-y-7">
      {/* Page Title & Purpose */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-xs font-semibold text-purple-800 uppercase tracking-wider mb-1">
            <Fingerprint className="w-4 h-4" aria-hidden="true" />
            <span>Media Origin &amp; Tool Attribution Intelligence</span>
          </div>
          <h1 className="text-2xl font-bold text-slate-900">
            Identify AI Generators &amp; Editing Applications
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-3xl">
            Investigates C2PA Content Credentials, EXIF/XMP/PNG/ID3/FFprobe metadata, and existing ML model predictions across images, videos, and audio without guessing missing tools.
          </p>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Upload & Investigation Panel */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-5">
        {/* Media Type Selector */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div
            role="tablist"
            aria-label="Select media type for origin attribution"
            className="inline-flex items-center gap-1 p-1 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]"
          >
            {(
              [
                ['image', ImageIcon, 'Image'],
                ['video', Film, 'Video'],
                ['audio', AudioLines, 'Audio'],
              ] as const
            ).map(([typeKey, Icon, label]) => {
              const active = mediaType === typeKey;
              return (
                <button
                  key={typeKey}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => handleSelectMediaType(typeKey)}
                  className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-purple-700 text-white'
                      : 'text-slate-700 hover:bg-purple-50 hover:text-purple-900'
                  }`}
                >
                  <Icon className="w-4 h-4" aria-hidden="true" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>

          <span className="text-xs text-slate-500">{spec.description}</span>
        </div>

        {/* Drag & Drop Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const file = e.dataTransfer.files?.[0];
            if (file) handleFile(file);
          }}
          onClick={() => inputRef.current?.click()}
          className={`border-2 border-dashed rounded-2xl p-9 text-center cursor-pointer transition-colors ${
            dragActive
              ? 'border-purple-600 bg-purple-50'
              : 'border-purple-200 bg-[#FAF9FE]/60 hover:border-purple-400 hover:bg-purple-50/40'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept={spec.accept}
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFile(file);
            }}
          />
          <UploadCloud className="w-10 h-10 mx-auto text-purple-700 mb-3" aria-hidden="true" />
          <p className="text-sm font-semibold text-slate-900">
            Drag and drop a {spec.label.toLowerCase()} file here, or click to browse
          </p>
          <p className="text-xs text-slate-500 mt-1 font-mono-tabular">
            Supported: {spec.extensions.map((e) => e.replace('.', '').toUpperCase()).join(', ')} · Max {spec.maxMb} MB
          </p>
        </div>

        {/* Selected File Preview & Launch Controls */}
        {selectedFile && previewUrl && (
          <div className="pt-4 border-t border-slate-100 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-900 break-all">
                  {selectedFile.name}
                </h2>
                <p className="text-xs text-slate-500 font-mono-tabular mt-0.5">
                  {(selectedFile.size / (1024 * 1024) >= 1
                    ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB`
                    : `${(selectedFile.size / 1024).toFixed(1)} KB`)}{' '}
                  · {spec.label}
                </p>
              </div>

              <button
                type="button"
                onClick={() => void handleRunAttribution()}
                disabled={isAnalyzing}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 disabled:opacity-60 whitespace-nowrap"
              >
                {isAnalyzing && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
                <span>
                  {isAnalyzing
                    ? `Investigating ${spec.label} Origin...`
                    : `Run ${spec.label} Origin Attribution`}
                </span>
              </button>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 flex justify-center">
              {mediaType === 'image' && (
                <img
                  src={previewUrl}
                  alt={selectedFile.name}
                  className="max-h-72 object-contain rounded-lg"
                />
              )}
              {mediaType === 'video' && (
                <video src={previewUrl} controls className="max-h-72 rounded-lg w-full max-w-xl" />
              )}
              {mediaType === 'audio' && (
                <audio src={previewUrl} controls className="w-full max-w-xl" />
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-slate-700">
              <label className="flex items-center gap-2 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={includeGroq}
                  disabled={isAnalyzing}
                  onChange={(e) => setIncludeGroq(e.target.checked)}
                  className="rounded border-slate-300 text-purple-700 focus:ring-purple-600"
                />
                <Sparkles className="w-3.5 h-3.5 text-purple-700" aria-hidden="true" />
                <span>Include plain-English Groq AI origin explanation</span>
              </label>

              {mediaType === 'video' && (
                <label className="flex items-center gap-2">
                  <span className="text-slate-600">Frame sampling interval (sec):</span>
                  <select
                    value={sampleInterval}
                    disabled={isAnalyzing}
                    onChange={(e) => setSampleInterval(Number(e.target.value))}
                    className="px-2.5 py-1 rounded-lg border border-slate-300 bg-white font-mono-tabular"
                  >
                    <option value={0.5}>0.5s</option>
                    <option value={1}>1.0s</option>
                    <option value={2}>2.0s</option>
                    <option value={5}>5.0s</option>
                  </select>
                </label>
              )}

              {mediaType === 'audio' && (
                <label className="flex items-center gap-2">
                  <span className="text-slate-600">Audio segment window (sec):</span>
                  <select
                    value={segmentSeconds}
                    disabled={isAnalyzing}
                    onChange={(e) => setSegmentSeconds(Number(e.target.value))}
                    className="px-2.5 py-1 rounded-lg border border-slate-300 bg-white font-mono-tabular"
                  >
                    <option value={1}>1.0s</option>
                    <option value={2}>2.0s</option>
                    <option value={5}>5.0s</option>
                  </select>
                </label>
              )}
            </div>
          </div>
        )}
      </section>

      {/* Recent Origin Attribution Investigations Table */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Recent Origin Attribution Investigations
            </h2>
            <p className="text-xs text-slate-500">
              Inspect past Image, Video, and Audio tool attribution investigations stored in SQLite.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search
                className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2"
                aria-hidden="true"
              />
              <input
                type="search"
                value={historySearch}
                onChange={(e) => setHistorySearch(e.target.value)}
                placeholder="Filter by file or tool..."
                className="pl-8 pr-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white text-slate-900 w-48 focus:outline-none focus:border-purple-600"
              />
            </div>

            <select
              value={historyTypeFilter}
              onChange={(e) =>
                setHistoryTypeFilter(e.target.value as 'all' | AttributionMediaType)
              }
              aria-label="Filter origin history by media type"
              className="px-2.5 py-1.5 text-xs rounded-lg border border-slate-300 bg-white text-slate-800"
            >
              <option value="all">All Media</option>
              <option value="image">Images</option>
              <option value="video">Videos</option>
              <option value="audio">Audio</option>
            </select>
          </div>
        </div>

        {loadingRecord && (
          <div className="px-6 py-3 bg-purple-50 text-xs text-purple-900 font-medium border-b border-purple-100">
            Loading attribution investigation record...
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="px-6 py-3 font-semibold">Filename</th>
                <th className="px-4 py-3 font-semibold">Media</th>
                <th className="px-4 py-3 font-semibold">Classification</th>
                <th className="px-4 py-3 font-semibold">AI Generation Tool</th>
                <th className="px-4 py-3 font-semibold">Editing Application</th>
                <th className="px-4 py-3 font-semibold text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {historyLoading ? (
                <tr>
                  <td colSpan={6} className="px-6 py-8 text-center text-slate-500">
                    Loading origin attribution records...
                  </td>
                </tr>
              ) : filteredHistory.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-6 py-8 text-center text-slate-500">
                    No origin attribution investigations found yet. Upload an image, video, or audio file above to inspect provenance and tool signatures.
                  </td>
                </tr>
              ) : (
                filteredHistory.map((item) => (
                  <tr key={item.investigation_id} className="hover:bg-purple-50/30">
                    <td className="px-6 py-3 font-medium text-slate-900 break-all">
                      {item.filename}
                    </td>
                    <td className="px-4 py-3 uppercase font-mono-tabular text-slate-600">
                      {item.media_type}
                    </td>
                    <td className="px-4 py-3 text-slate-800">{item.classification}</td>
                    <td className="px-4 py-3">
                      <span className="font-semibold text-slate-900">{item.ai_tool}</span>{' '}
                      <span
                        className={`text-[11px] font-mono-tabular font-semibold ${statusTextColor(
                          item.ai_tool_status
                        )}`}
                      >
                        ({item.ai_tool_status})
                      </span>
                    </td>
                    <td className="px-4 py-3">
                      <span className="font-semibold text-slate-900">{item.editing_app}</span>{' '}
                      <span
                        className={`text-[11px] font-mono-tabular font-semibold ${statusTextColor(
                          item.editing_app_status
                        )}`}
                      >
                        ({item.editing_app_status})
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={() => void handleOpenInvestigation(item.investigation_id)}
                        className="text-purple-700 hover:text-purple-900 font-semibold"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
