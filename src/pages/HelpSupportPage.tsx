import { AudioLines, BookOpen, Film, Image as ImageIcon, ShieldAlert, Sparkles } from 'lucide-react';
import type { PageRoute } from '../types/analysis';

interface HelpSupportPageProps {
  onNavigate: (page: PageRoute) => void;
}

export function HelpSupportPage({ onNavigate }: HelpSupportPageProps) {
  return (
    <div className="max-w-4xl space-y-6">
      <div className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-2">
        <div className="inline-flex items-center gap-2 text-xs font-semibold text-purple-700">
          <BookOpen className="w-4 h-4" aria-hidden="true" />
          <span>Investigator Reference Guide</span>
        </div>
        <h1 className="text-2xl font-bold text-slate-900">Help &amp; Forensic Guide</h1>
        <p className="text-sm text-slate-600 leading-relaxed">
          Learn how REALITYCHECK AI inspects images, videos, and audio recordings, how to interpret forensic signals safely, and what limitations apply to automated verification tools.
        </p>
      </div>

      {/* Supported Formats */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 space-y-2.5">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <ImageIcon className="w-4 h-4 text-purple-700" aria-hidden="true" />
            <span>Image Forensics</span>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Accepts JPG, PNG, and WEBP files up to 20 MB. Combines EfficientNet-B0 AI detection, manipulation classification, ELA, EXIF metadata checks, noise residual variance, 8×8 JPEG blockiness, Grad-CAM heatmaps, and U-Net masks.
          </p>
          <button
            type="button"
            onClick={() => onNavigate('image-analysis')}
            className="text-xs font-semibold text-purple-700 hover:text-purple-900"
          >
            Open Image Analysis →
          </button>
        </div>

        <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 space-y-2.5">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Film className="w-4 h-4 text-purple-700" aria-hidden="true" />
            <span>Video Forensics</span>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Accepts MP4, AVI, and MOV files up to 150 MB. Extracts keyframes at configurable intervals, evaluates each sampled frame independently, tracks suspicious frame ratios, and builds an interactive timeline.
          </p>
          <button
            type="button"
            onClick={() => onNavigate('video-analysis')}
            className="text-xs font-semibold text-purple-700 hover:text-purple-900"
          >
            Open Video Analysis →
          </button>
        </div>

        <div className="rounded-2xl border border-[#E8E5F5] bg-white p-5 space-y-2.5">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <AudioLines className="w-4 h-4 text-purple-700" aria-hidden="true" />
            <span>Audio Forensics</span>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Accepts MP3, WAV, M4A, FLAC, and OGG files up to 50 MB. Extracts container metadata, waveform envelope, STFT &amp; Mel spectrograms, 13 MFCC coefficients, SNR/noise floor estimates, timestamped segments, and optional synthetic speech checks.
          </p>
          <button
            type="button"
            onClick={() => onNavigate('audio-analysis')}
            className="text-xs font-semibold text-purple-700 hover:text-purple-900"
          >
            Open Audio Analysis →
          </button>
        </div>
      </div>

      {/* Groq AI Plain-English Explanation Policy */}
      <div className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-3">
        <div className="flex items-center gap-2 text-base font-bold text-slate-900">
          <Sparkles className="w-4 h-4 text-purple-700" aria-hidden="true" />
          <span>How Plain-English Groq AI Summaries Work</span>
        </div>
        <p className="text-sm text-slate-600 leading-relaxed">
          When enabled, the backend sends the completed structured results produced by REALITYCHECK AI&apos;s neural networks and forensic modules to Groq AI. Groq translates metrics such as ELA variance, MFCC distributions, Grad-CAM attention, and confidence scores into clear, beginner-friendly English without altering or inventing detection verdicts.
        </p>
      </div>

      {/* Limitations & Disclaimer */}
      <div className="rounded-2xl border border-amber-200 bg-amber-50/60 p-6 space-y-2.5">
        <div className="flex items-center gap-2 text-base font-bold text-amber-900">
          <ShieldAlert className="w-4 h-4 text-amber-700" aria-hidden="true" />
          <span>Important Limitations</span>
        </div>
        <ul className="space-y-1.5 text-xs text-amber-900/90 list-disc pl-5 leading-relaxed">
          <li>
            Social media re-encoding, messaging app compression, cropping, and screenshot re-saving routinely alter EXIF metadata, noise floors, and JPEG quantization tables even in genuine media.
          </li>
          <li>
            High model confidence reflects statistical similarity to training datasets and is not mathematical or legal certainty.
          </li>
          <li>
            Always cross-check flagged indicators against original source provenance, chain of custody, and contextual evidence before reaching conclusions.
          </li>
        </ul>
      </div>
    </div>
  );
}
