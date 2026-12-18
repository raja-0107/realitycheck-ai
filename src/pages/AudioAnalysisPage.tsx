import { useRef, useState } from 'react';
import { AudioLines, Loader2, Sparkles } from 'lucide-react';
import { apiClient } from '../services/apiClient';
import { ErrorBanner } from '../components/StatusIndicator';
import type { AudioAnalysisResponse } from '../types/analysis';

interface AudioAnalysisPageProps {
  onAnalysisComplete: (result: AudioAnalysisResponse) => void;
}

const ALLOWED_AUDIO_EXTS = ['.mp3', '.wav', '.m4a', '.flac', '.ogg'];
const MAX_AUDIO_BYTES = 50 * 1024 * 1024;

export function AudioAnalysisPage({ onAnalysisComplete }: AudioAnalysisPageProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [segmentSeconds, setSegmentSeconds] = useState<number>(2.0);
  const [includeGemini, setIncludeGemini] = useState<boolean>(true);
  const [dragActive, setDragActive] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = (file: File) => {
    setError(null);
    const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
    if (!ALLOWED_AUDIO_EXTS.includes(ext)) {
      setError(
        'Unsupported audio format. Please choose an MP3, WAV, M4A, FLAC, or OGG file.'
      );
      return;
    }
    if (file.size <= 0) {
      setError('Selected audio file is empty.');
      return;
    }
    if (file.size > MAX_AUDIO_BYTES) {
      setError('Audio file exceeds the 50 MB maximum upload limit.');
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setError(null);
    try {
      const result = await apiClient.analyzeAudio(
        selectedFile,
        segmentSeconds,
        includeGemini
      );
      onAnalysisComplete(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Audio analysis failed.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="max-w-4xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Audio Authenticity &amp; Origin Analysis</h1>
        <p className="text-sm text-slate-600 mt-1">
          Upload an audio recording (MP3, WAV, M4A, FLAC, OGG) for ID3/container origin attribution, waveform, STFT &amp; Mel spectrograms, 13-band MFCCs, noise floor estimation, and synthetic speech checks.
        </p>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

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
        className={`border-2 border-dashed rounded-2xl p-10 text-center cursor-pointer transition-colors ${
          dragActive
            ? 'border-purple-600 bg-purple-50'
            : 'border-purple-200 bg-white hover:border-purple-400 hover:bg-purple-50/40'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".mp3,.wav,.m4a,.flac,.ogg,audio/*"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) handleFile(file);
          }}
        />
        <AudioLines className="w-10 h-10 mx-auto text-purple-700 mb-3" aria-hidden="true" />
        <p className="text-sm font-semibold text-slate-900">
          Drag and drop an audio clip here, or click to browse
        </p>
        <p className="text-xs text-slate-500 mt-1">
          Supported formats: MP3, WAV, M4A, FLAC, OGG · Max size: 50 MB
        </p>
      </div>

      {selectedFile && previewUrl && (
        <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white space-y-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">{selectedFile.name}</h2>
              <p className="text-xs text-slate-500 font-mono-tabular mt-1">
                {(selectedFile.size / 1024).toFixed(1)} KB
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <label className="text-xs font-medium text-slate-700 flex items-center gap-2">
                <span>Segment Window</span>
                <select
                  value={segmentSeconds}
                  disabled={isAnalyzing}
                  onChange={(e) => setSegmentSeconds(Number(e.target.value))}
                  className="px-3 py-2 text-xs font-medium border border-[#E8E5F5] rounded-xl bg-[#FAF9FE] text-slate-900"
                >
                  <option value={1.0}>1.0s segments</option>
                  <option value={2.0}>2.0s segments</option>
                  <option value={5.0}>5.0s segments</option>
                </select>
              </label>

              <button
                type="button"
                onClick={() => void handleAnalyze()}
                disabled={isAnalyzing}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 disabled:opacity-60 transition-colors"
              >
                {isAnalyzing && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
                <span>{isAnalyzing ? 'Analyzing Audio...' : 'Analyse Audio'}</span>
              </button>
            </div>
          </div>

          <div className="rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] p-4">
            <audio src={previewUrl} controls className="w-full" />
          </div>

          <label className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={includeGemini}
              disabled={isAnalyzing}
              onChange={(e) => setIncludeGemini(e.target.checked)}
              className="rounded border-slate-300 text-purple-700 focus:ring-purple-600"
            />
            <Sparkles className="w-3.5 h-3.5 text-purple-700" aria-hidden="true" />
            <span>
              Automatically generate a beginner-friendly Groq AI explanation after audio analysis finishes
            </span>
          </label>

          {isAnalyzing && (
            <div className="space-y-2">
              <div className="h-2 w-full bg-purple-100 rounded-full overflow-hidden">
                <div className="h-full bg-purple-700 w-2/3 animate-pulse rounded-full" />
              </div>
              <p className="text-xs text-slate-600">
                Decoding PCM audio via FFmpeg, extracting Mel spectrograms and MFCCs, computing noise &amp; segment transitions, and checking synthetic speech indicators...
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
