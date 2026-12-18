import { useRef, useState } from 'react';
import { Loader2, Sparkles, UploadCloud } from 'lucide-react';
import { apiClient } from '../services/apiClient';
import { ErrorBanner } from '../components/StatusIndicator';
import type { ImageAnalysisResponse } from '../types/analysis';

interface ImageAnalysisPageProps {
  onAnalysisComplete: (result: ImageAnalysisResponse) => void;
}

const ALLOWED_EXTS = ['.jpg', '.jpeg', '.png', '.webp'];
const MAX_SIZE_BYTES = 20 * 1024 * 1024;

export function ImageAnalysisPage({ onAnalysisComplete }: ImageAnalysisPageProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dimensions, setDimensions] = useState<{ w: number; h: number } | null>(null);
  const [includeGemini, setIncludeGemini] = useState<boolean>(true);
  const [dragActive, setDragActive] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = (file: File) => {
    setError(null);
    const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
    if (!ALLOWED_EXTS.includes(ext)) {
      setError('Unsupported image format. Please choose a JPG, JPEG, PNG, or WEBP file.');
      return;
    }
    if (file.size <= 0) {
      setError('Selected file is empty.');
      return;
    }
    if (file.size > MAX_SIZE_BYTES) {
      setError('Image exceeds the 20 MB maximum upload limit.');
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(url);
    setDimensions(null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setError(null);
    try {
      const result = await apiClient.analyzeImage(selectedFile, includeGemini);
      onAnalysisComplete(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Image analysis failed.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="max-w-4xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Image Authenticity &amp; Origin Analysis</h1>
        <p className="text-sm text-slate-600 mt-1">
          Upload an image (JPG, JPEG, PNG, WEBP) for AI-generation detection, manipulation classification, C2PA/metadata origin &amp; tool prediction, digital forensics (ELA, FFT, double-compression, copy-move), and Grad-CAM explanation.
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
          accept=".jpg,.jpeg,.png,.webp"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) handleFile(file);
          }}
        />
        <UploadCloud className="w-10 h-10 mx-auto text-purple-700 mb-3" aria-hidden="true" />
        <p className="text-sm font-semibold text-slate-900">
          Drag and drop an image here, or click to browse
        </p>
        <p className="text-xs text-slate-500 mt-1">
          Supported formats: JPG, JPEG, PNG, WEBP · Max size: 20 MB
        </p>
      </div>

      {selectedFile && previewUrl && (
        <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white space-y-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">{selectedFile.name}</h2>
              <p className="text-xs text-slate-500 font-mono-tabular mt-1">
                {(selectedFile.size / 1024).toFixed(1)} KB
                {dimensions ? ` · ${dimensions.w} × ${dimensions.h} px` : ''}
              </p>
            </div>
            <button
              type="button"
              onClick={() => void handleAnalyze()}
              disabled={isAnalyzing}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 disabled:opacity-60 transition-colors"
            >
              {isAnalyzing && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
              <span>{isAnalyzing ? 'Analyzing Image...' : 'Analyse Image'}</span>
            </button>
          </div>

          <div className="rounded-xl border border-[#E8E5F5] bg-[#FAF9FE] p-3 flex justify-center">
            <img
              src={previewUrl}
              alt={selectedFile.name}
              onLoad={(e) => {
                const target = e.currentTarget;
                setDimensions({ w: target.naturalWidth, h: target.naturalHeight });
              }}
              className="max-h-96 object-contain rounded-lg"
            />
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
              Automatically generate a beginner-friendly Groq AI explanation after image analysis finishes
            </span>
          </label>

          {isAnalyzing && (
            <div className="space-y-2">
              <div className="h-2 w-full bg-purple-100 rounded-full overflow-hidden">
                <div className="h-full bg-purple-700 w-2/3 animate-pulse rounded-full" />
              </div>
              <p className="text-xs text-slate-600">
                Validating image decoding, running loaded Keras models, computing ELA/EXIF/Noise/JPEG forensics, and generating Grad-CAM...
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
