import { useEffect, useRef, useState } from 'react';
import { Film, Loader2, Sparkles } from 'lucide-react';
import { apiClient } from '../services/apiClient';
import { ErrorBanner } from '../components/StatusIndicator';
import type { JobStatusResponse, VideoAnalysisResponse } from '../types/analysis';

interface VideoAnalysisPageProps {
  onAnalysisComplete: (result: VideoAnalysisResponse) => void;
}

const ALLOWED_VIDEO_EXTS = ['.mp4', '.avi', '.mov'];
const MAX_VIDEO_BYTES = 150 * 1024 * 1024;

export function VideoAnalysisPage({ onAnalysisComplete }: VideoAnalysisPageProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [sampleInterval, setSampleInterval] = useState<number>(1.0);
  const [includeGemini, setIncludeGemini] = useState<boolean>(true);
  const [videoDuration, setVideoDuration] = useState<number | null>(null);
  const [videoRes, setVideoRes] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<JobStatusResponse | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!jobStatus || jobStatus.status === 'completed' || jobStatus.status === 'failed') {
      return;
    }

    const timer = window.setInterval(async () => {
      try {
        const updated = await apiClient.getJobStatus(jobStatus.job_id);
        setJobStatus(updated);
        if (updated.status === 'completed' && updated.result) {
          window.clearInterval(timer);
          onAnalysisComplete(updated.result);
        } else if (updated.status === 'failed') {
          window.clearInterval(timer);
          setError(updated.error || 'Video analysis job failed.');
        }
      } catch (err) {
        window.clearInterval(timer);
        setError(err instanceof Error ? err.message : 'Lost connection while polling job.');
      }
    }, 1500);

    return () => window.clearInterval(timer);
  }, [jobStatus, onAnalysisComplete]);

  const handleFile = (file: File) => {
    setError(null);
    setJobStatus(null);
    const dotIdx = file.name.lastIndexOf('.');
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : '';
    if (!ALLOWED_VIDEO_EXTS.includes(ext)) {
      setError('Unsupported video format. Please upload an MP4, AVI, or MOV file.');
      return;
    }
    if (file.size <= 0) {
      setError('Selected video file is empty.');
      return;
    }
    if (file.size > MAX_VIDEO_BYTES) {
      setError('Video exceeds the 150 MB maximum upload size.');
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setVideoDuration(null);
    setVideoRes(null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsSubmitting(true);
    setError(null);
    try {
      const job = await apiClient.analyzeVideo(selectedFile, sampleInterval, includeGemini);
      setJobStatus(job);
      if (job.status === 'completed' && job.result) {
        onAnalysisComplete(job.result);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start video analysis.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const isProcessing =
    isSubmitting ||
    jobStatus?.status === 'queued' ||
    jobStatus?.status === 'processing';

  return (
    <div className="max-w-4xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Video Authenticity &amp; Origin Investigation</h1>
        <p className="text-sm text-slate-600 mt-1">
          Upload an MP4, AVI, or MOV file. Sampled frames are processed through detection, C2PA/container origin attribution, and forensic pipelines with timestamp tracking.
        </p>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      <div
        onClick={() => inputRef.current?.click()}
        className="border-2 border-dashed border-purple-200 bg-white hover:border-purple-400 hover:bg-purple-50/40 rounded-2xl p-10 text-center cursor-pointer transition-colors"
      >
        <input
          ref={inputRef}
          type="file"
          accept=".mp4,.avi,.mov,video/mp4,video/x-msvideo,video/quicktime"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) handleFile(file);
          }}
        />
        <Film className="w-10 h-10 mx-auto text-purple-700 mb-3" aria-hidden="true" />
        <p className="text-sm font-semibold text-slate-900">Select a video file to inspect</p>
        <p className="text-xs text-slate-500 mt-1">
          Supported formats: MP4, AVI, MOV · Max size: 150 MB
        </p>
      </div>

      {selectedFile && previewUrl && (
        <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white space-y-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">{selectedFile.name}</h2>
              <p className="text-xs text-slate-500 font-mono-tabular mt-1">
                {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                {videoRes ? ` · ${videoRes}` : ''}
                {videoDuration !== null ? ` · ${videoDuration.toFixed(1)}s` : ''}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <label className="text-xs font-medium text-slate-700 flex items-center gap-2">
                <span>Sample Interval</span>
                <select
                  value={sampleInterval}
                  disabled={isProcessing}
                  onChange={(e) => setSampleInterval(Number(e.target.value))}
                  className="px-3 py-2 text-xs font-medium border border-[#E8E5F5] rounded-xl bg-[#FAF9FE] text-slate-900"
                >
                  <option value={0.5}>Every 0.5s</option>
                  <option value={1.0}>Every 1.0s</option>
                  <option value={2.0}>Every 2.0s</option>
                  <option value={5.0}>Every 5.0s</option>
                </select>
              </label>

              <button
                type="button"
                onClick={() => void handleAnalyze()}
                disabled={isProcessing}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 disabled:opacity-60 transition-colors"
              >
                {isProcessing && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
                <span>{isProcessing ? 'Processing Video...' : 'Analyse Video'}</span>
              </button>
            </div>
          </div>

          <div className="rounded-xl border border-[#E8E5F5] bg-slate-950 overflow-hidden flex justify-center">
            <video
              src={previewUrl}
              controls
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                setVideoDuration(v.duration);
                setVideoRes(`${v.videoWidth}x${v.videoHeight}`);
              }}
              className="max-h-80 w-full object-contain"
            />
          </div>

          <label className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={includeGemini}
              disabled={isProcessing}
              onChange={(e) => setIncludeGemini(e.target.checked)}
              className="rounded border-slate-300 text-purple-700 focus:ring-purple-600"
            />
            <Sparkles className="w-3.5 h-3.5 text-purple-700" aria-hidden="true" />
            <span>
              Automatically generate a beginner-friendly Groq AI explanation after video analysis completes
            </span>
          </label>

          {jobStatus && (
            <div className="p-4 rounded-xl border border-purple-200 bg-purple-50/60 space-y-2">
              <div className="flex items-center justify-between text-xs font-semibold text-purple-900">
                <span>Job Status: {jobStatus.status.toUpperCase()}</span>
                <span className="font-mono-tabular">
                  {jobStatus.frames_processed} / {jobStatus.total_frames || '?'} frames ({jobStatus.progress_percent}%)
                </span>
              </div>
              <div className="h-2 w-full bg-purple-200 rounded-full overflow-hidden">
                <div
                  className="h-full bg-purple-700 transition-all duration-300 rounded-full"
                  style={{ width: `${Math.max(6, jobStatus.progress_percent)}%` }}
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
