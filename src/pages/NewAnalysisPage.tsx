import { useState } from 'react';
import { AudioLines, Film, Image as ImageIcon } from 'lucide-react';
import { ImageAnalysisPage } from './ImageAnalysisPage';
import { VideoAnalysisPage } from './VideoAnalysisPage';
import { AudioAnalysisPage } from './AudioAnalysisPage';
import type { AnyAnalysisResponse } from '../types/analysis';

interface NewAnalysisPageProps {
  onAnalysisComplete: (result: AnyAnalysisResponse) => void;
}

export function NewAnalysisPage({ onAnalysisComplete }: NewAnalysisPageProps) {
  const [mode, setMode] = useState<'image' | 'video' | 'audio'>('image');

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#E8E5F5] bg-white p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">New Media Investigation</h1>
          <p className="text-sm text-slate-600 mt-1">
            Select a media modality below to run deep learning, digital forensics, or acoustic analysis.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
          <button
            type="button"
            onClick={() => setMode('image')}
            className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap ${
              mode === 'image'
                ? 'bg-purple-700 text-white shadow-xs'
                : 'text-slate-700 hover:text-purple-800'
            }`}
          >
            <ImageIcon className="w-4 h-4" aria-hidden="true" />
            <span>Image</span>
          </button>
          <button
            type="button"
            onClick={() => setMode('video')}
            className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap ${
              mode === 'video'
                ? 'bg-purple-700 text-white shadow-xs'
                : 'text-slate-700 hover:text-purple-800'
            }`}
          >
            <Film className="w-4 h-4" aria-hidden="true" />
            <span>Video</span>
          </button>
          <button
            type="button"
            onClick={() => setMode('audio')}
            className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap ${
              mode === 'audio'
                ? 'bg-purple-700 text-white shadow-xs'
                : 'text-slate-700 hover:text-purple-800'
            }`}
          >
            <AudioLines className="w-4 h-4" aria-hidden="true" />
            <span>Audio</span>
          </button>
        </div>
      </div>

      {mode === 'image' && <ImageAnalysisPage onAnalysisComplete={onAnalysisComplete} />}
      {mode === 'video' && <VideoAnalysisPage onAnalysisComplete={onAnalysisComplete} />}
      {mode === 'audio' && <AudioAnalysisPage onAnalysisComplete={onAnalysisComplete} />}
    </div>
  );
}
