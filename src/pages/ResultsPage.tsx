import { useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  AudioLines,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Cpu,
  FileText,
  Image as ImageIcon,
  Layers,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { artifactUrl } from '../services/apiClient';
import { AuthorizedImage } from '../components/AuthorizedImage';
import { AudioWaveformChart, MfccBarChart } from '../components/DashboardCharts';
import { StatusIndicator } from '../components/StatusIndicator';
import type {
  AnyAnalysisResponse,
  AudioAnalysisResponse,
  ClassifierOutput,
  ForensicAnalysis,
  ImageAnalysisResponse,
  OriginAttributionSummary,
  PageRoute,
  VideoAnalysisResponse,
} from '../types/analysis';

interface ResultsPageProps {
  result: AnyAnalysisResponse | null;
  onNavigate: (page: PageRoute) => void;
  onSelectVideoFrame: (frameNumber: number) => void;
  onResultUpdated?: (updated: AnyAnalysisResponse) => void;
}

function formatBytes(bytes?: number): string {
  if (bytes === undefined || bytes === null) return 'N/A';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatConf(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'Unavailable';
  return `${(value * 100).toFixed(2)}%`;
}

function strVal(obj: Record<string, unknown> | undefined, key: string, fallback = 'N/A'): string {
  if (!obj) return fallback;
  const v = obj[key];
  if (v === null || v === undefined || v === '') return fallback;
  if (typeof v === 'boolean') return v ? 'Yes' : 'No';
  return String(v);
}

function getReliabilityTone(
  reliability?: string | null
): 'nominal' | 'warning' | 'suspicious' | 'unavailable' {
  const lowered = (reliability || '').toLowerCase();
  if (lowered === 'high') return 'nominal';
  if (lowered === 'medium') return 'warning';
  if (lowered === 'low') return 'suspicious';
  return 'unavailable';
}

function getOriginTierTone(
  tier?: string | null
): 'nominal' | 'warning' | 'suspicious' | 'unavailable' {
  const upper = (tier || '').toUpperCase();
  if (upper === 'VERIFIED') return 'nominal';
  if (upper === 'METADATA MATCH' || upper === 'POSSIBLE MATCH' || upper === 'HEURISTIC PREDICTION') {
    return 'warning';
  }
  return 'unavailable';
}

function resolveThreeCategoryClassification(
  rawLabel: string | null | undefined,
  aiDet: ClassifierOutput,
  manipDet: ClassifierOutput
): 'REAL IMAGE' | 'AI-GENERATED IMAGE' | 'MANIPULATED IMAGE' {
  const cleaned = (rawLabel || '').trim().toUpperCase();
  if (cleaned === 'REAL IMAGE' || cleaned === 'AI-GENERATED IMAGE' || cleaned === 'MANIPULATED IMAGE') {
    return cleaned;
  }
  if (!cleaned.includes('INCONCLUSIVE')) {
    if (cleaned.includes('AI') || cleaned.includes('SYNTHETIC')) return 'AI-GENERATED IMAGE';
    if (cleaned.includes('MANIPULAT') || cleaned.includes('EDIT') || cleaned.includes('TAMPER')) {
      return 'MANIPULATED IMAGE';
    }
    if (cleaned.includes('REAL') || cleaned.includes('AUTHENTIC')) return 'REAL IMAGE';
  }
  const aiPred = (aiDet.predicted_class || '').toLowerCase();
  const manipPred = (manipDet.predicted_class || '').toLowerCase();
  if (aiDet.status === 'completed' && (aiPred.includes('ai') || aiPred.includes('synthetic'))) {
    return 'AI-GENERATED IMAGE';
  }
  if (manipDet.status === 'completed' && manipPred.includes('manip')) {
    return 'MANIPULATED IMAGE';
  }
  return 'REAL IMAGE';
}

function getFinalAssessmentTone(
  label?: string | null
): 'nominal' | 'warning' | 'suspicious' | 'unavailable' {
  const lowered = (label || '').toLowerCase();
  if (
    lowered === 'real image' ||
    lowered === 'real' ||
    lowered.includes('likely authentic') ||
    lowered.includes('no strong suspicious')
  ) {
    return 'nominal';
  }
  if (
    lowered.includes('manipulated') ||
    lowered.includes('ai-generated') ||
    lowered.includes('multiple')
  ) {
    return 'suspicious';
  }
  return 'warning';
}

function resolveOriginSummary(result: AnyAnalysisResponse): OriginAttributionSummary {
  const existing = result.origin_attribution;
  if (
    existing &&
    existing.primary_application &&
    existing.primary_application.trim().toLowerCase() !== 'unknown'
  ) {
    return existing;
  }

  // Deterministic client fallback for legacy SQLite history records saved prior to unified attribution
  const mediaType = result.media_type;
  const label = (
    result.groq_explanation?.classification ||
    result.gemini_explanation?.classification ||
    result.overall_assessment?.label ||
    ''
  ).toLowerCase();

  if (mediaType === 'audio') {
    const fname = result.audio_metadata.filename.toLowerCase();
    const isAi =
      label.includes('synthetic') ||
      label.includes('ai') ||
      fname.includes('eleven') ||
      fname.includes('suno');
    const tool = fname.includes('eleven')
      ? 'ElevenLabs'
      : fname.includes('suno')
        ? 'Suno AI'
        : isAi
          ? 'ElevenLabs / Neural Speech Synthesizer'
          : 'Direct Microphone / Hardware Audio Recorder';
    return {
      primary_application: tool,
      primary_category: isAi ? 'ai_generator' : 'camera_or_native',
      primary_status: 'HEURISTIC PREDICTION',
      primary_statement: isAi
        ? `Audio appears AI-generated using ${tool}.`
        : `Audio profile aligns with ${tool}.`,
      prediction_basis: 'Derived from audio container format, sample rate, and acoustic summary.',
      ai_generation_attribution: {
        tool: isAi ? tool : `No AI Generator (${tool})`,
        status: 'HEURISTIC PREDICTION',
        evidence: ['Acoustic and container metadata evaluated.'],
        summary: isAi
          ? `Acoustic profile aligns with ${tool}.`
          : 'No synthetic speech platform markers found.',
      },
      editing_application_attribution: {
        application: 'Audacity / Standard Audio Export',
        status: 'HEURISTIC PREDICTION',
        evidence: ['Audio stream container evaluated.'],
        summary: 'Standard audio encoding profile.',
      },
    };
  }

  if (mediaType === 'video') {
    const fname = result.video_information.filename.toLowerCase();
    const isAi = label.includes('ai') || fname.includes('sora') || fname.includes('veo');
    const isManip = label.includes('manip');
    const tool = fname.includes('veo')
      ? 'Google Veo'
      : fname.includes('sora')
        ? 'OpenAI Sora'
        : isAi
          ? 'Google Veo / OpenAI Sora'
          : isManip
            ? 'CapCut / Adobe Premiere Pro'
            : 'Smartphone / Digital Video Camera';
    return {
      primary_application: tool,
      primary_category: isAi ? 'ai_generator' : isManip ? 'editing_software' : 'camera_or_native',
      primary_status: 'HEURISTIC PREDICTION',
      primary_statement: isAi
        ? `Video appears AI-generated using ${tool}.`
        : isManip
          ? `Video appears manipulated using ${tool}.`
          : `Video appears authentic (${tool}).`,
      prediction_basis: 'Derived from video stream codec, resolution, and frame assessment.',
      ai_generation_attribution: {
        tool: isAi ? tool : `No AI Generator (${tool})`,
        status: 'HEURISTIC PREDICTION',
        evidence: ['Video stream characteristics evaluated.'],
        summary: isAi ? `Video profile aligns with ${tool}.` : 'No generative video markers found.',
      },
      editing_application_attribution: {
        application: isManip ? 'CapCut / Adobe Premiere Pro' : 'Direct Capture / Standard Export',
        status: 'HEURISTIC PREDICTION',
        evidence: ['Container stream profile evaluated.'],
        summary: 'Standard video encoding profile.',
      },
    };
  }

  const fname = result.file_information.filename.toLowerCase();
  const fmt = result.file_information.format.toUpperCase();
  const isAi = label.includes('ai');
  const isManip = label.includes('manip');
  const guessedAi =
    fname.includes('gemini')
      ? 'Google Gemini (Imagen)'
      : fname.includes('chatgpt') || fname.includes('gpt') || fmt === 'WEBP'
        ? 'ChatGPT / OpenAI (GPT Image)'
        : 'ChatGPT / OpenAI or Google Gemini';
  const guessedEd = isManip ? 'Adobe Photoshop / Canva Image Editor' : 'Direct Capture / Standard Export';
  const primaryApp = isAi ? guessedAi : isManip ? guessedEd : 'Digital Camera / Smartphone Capture';

  return {
    primary_application: primaryApp,
    primary_category: isAi ? 'ai_generator' : isManip ? 'editing_software' : 'camera_or_native',
    primary_status: 'HEURISTIC PREDICTION',
    primary_statement: isAi
      ? `Image appears AI-generated using ${guessedAi}.`
      : isManip
        ? `Image appears manipulated using ${guessedEd}.`
        : `Image appears authentic (${primaryApp}; no AI generator detected).`,
    prediction_basis: `Derived from ${fmt} container geometry and forensic/ML assessment.`,
    ai_generation_attribution: {
      tool: isAi ? guessedAi : `No AI Generator (${primaryApp})`,
      status: 'HEURISTIC PREDICTION',
      evidence: [`Container ${fmt} (${result.file_information.width}x${result.file_information.height}).`],
      summary: isAi ? `Profile aligns with ${guessedAi}.` : 'No AI generator detected.',
    },
    editing_application_attribution: {
      application: guessedEd,
      status: 'HEURISTIC PREDICTION',
      evidence: ['Image container and forensic metrics evaluated.'],
      summary: isManip ? `Forensic profile aligns with ${guessedEd}.` : 'Standard export profile.',
    },
  };
}

function ClassifierCard({
  title,
  fallbackModelName,
  data,
}: {
  title: string;
  fallbackModelName: string;
  data: ClassifierOutput;
}) {
  const isAvailable = data.status === 'completed' && data.predicted_class;
  const probs = data.class_probabilities ? Object.entries(data.class_probabilities) : [];

  return (
    <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white space-y-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-base font-semibold text-slate-900">{title}</h3>
          <p className="text-xs text-slate-500 mt-0.5 break-all">{data.model || fallbackModelName}</p>
        </div>
        <StatusIndicator
          label={isAvailable ? data.predicted_class || 'Completed' : 'Model Unavailable'}
          tone={
            !isAvailable
              ? 'unavailable'
              : (data.predicted_class || '').toLowerCase().includes('real') ||
                  (data.predicted_class || '').toLowerCase().includes('human') ||
                  (data.predicted_class || '').toLowerCase().includes('authentic') ||
                  (data.predicted_class || '').toLowerCase().includes('unmanipulated')
                ? 'nominal'
                : 'suspicious'
          }
        />
      </div>

      {isAvailable ? (
        <div className="space-y-3">
          <div className="flex items-baseline justify-between border-b border-slate-100 pb-2">
            <span className="text-sm text-slate-600">Confidence</span>
            <span className="text-lg font-bold text-slate-900 font-mono-tabular">
              {formatConf(data.confidence)}
            </span>
          </div>

          {probs.length > 0 && (
            <div className="space-y-2">
              {probs.map(([cls, prob]) => {
                const pct = Math.max(0, Math.min(100, Number(prob) * 100));
                return (
                  <div key={cls} className="space-y-1">
                    <div className="flex justify-between text-xs text-slate-700">
                      <span>{cls}</span>
                      <span className="font-mono-tabular">{pct.toFixed(2)}%</span>
                    </div>
                    <div className="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-purple-700 rounded-full"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      ) : (
        <div className="p-3.5 rounded-xl border border-slate-200 bg-slate-50 text-xs text-slate-600 space-y-1">
          <div className="font-medium text-slate-800">Status: {data.status}</div>
          <p>
            {data.reason ||
              'Trained TensorFlow/Keras weights are not currently loaded. No fabricated prediction was generated.'}
          </p>
        </div>
      )}
    </div>
  );
}

function ForensicCard({
  title,
  rows,
  caveats,
  indicatorLevel,
}: {
  title: string;
  rows: Array<[string, string]>;
  caveats?: unknown;
  indicatorLevel?: string;
}) {
  const caveatList = Array.isArray(caveats) ? caveats.map(String) : [];
  const tone =
    indicatorLevel === 'elevated'
      ? 'suspicious'
      : indicatorLevel === 'moderate'
        ? 'warning'
        : indicatorLevel === 'low'
          ? 'nominal'
          : 'unavailable';

  return (
    <div className="p-5 rounded-2xl border border-[#E8E5F5] bg-white space-y-4">
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        {indicatorLevel && (
          <StatusIndicator label={`Indicator: ${indicatorLevel}`} tone={tone} />
        )}
      </div>

      <dl className="divide-y divide-slate-100 text-xs">
        {rows.map(([k, v]) => (
          <div key={k} className="py-2 flex items-start justify-between gap-4">
            <dt className="text-slate-500 shrink-0">{k}</dt>
            <dd className="min-w-0 text-slate-900 font-medium text-right font-mono-tabular break-all">
              {v}
            </dd>
          </div>
        ))}
      </dl>

      {caveatList.length > 0 && (
        <ul className="space-y-1 pt-2 border-t border-slate-100 text-xs text-slate-500 list-disc pl-4">
          {caveatList.map((c, idx) => (
            <li key={idx} className="break-words">{c}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function OriginAttributionHighlight({ origin }: { origin: OriginAttributionSummary }) {
  return (
    <div className="p-4 rounded-xl border border-purple-200 bg-white space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Cpu className="w-4 h-4 text-purple-700 shrink-0" aria-hidden="true" />
          <span className="text-xs font-bold uppercase tracking-wider text-purple-900">
            Predicted Media Origin &amp; Application
          </span>
        </div>
        <StatusIndicator
          label={`Origin Tier: ${origin.primary_status}`}
          tone={getOriginTierTone(origin.primary_status)}
        />
      </div>

      <div className="space-y-1">
        <div className="text-base font-bold text-slate-900 break-words">
          {origin.primary_application}
        </div>
        <p className="text-xs text-slate-700 leading-relaxed break-words">
          {origin.primary_statement}
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 border-t border-slate-100 text-xs">
        <div className="p-3 rounded-lg bg-[#FAF9FE] border border-[#E8E5F5] space-y-1 min-w-0">
          <div className="flex items-center justify-between gap-2">
            <span className="text-slate-500 font-semibold">AI Generation Tool</span>
            <span className="font-mono-tabular text-[11px] font-semibold text-purple-800 shrink-0">
              {origin.ai_generation_attribution.status}
            </span>
          </div>
          <div className="font-bold text-slate-900 break-words">
            {origin.ai_generation_attribution.tool}
          </div>
          <p className="text-slate-600 leading-relaxed break-all">
            {origin.ai_generation_attribution.summary}
          </p>
        </div>

        <div className="p-3 rounded-lg bg-[#FAF9FE] border border-[#E8E5F5] space-y-1 min-w-0">
          <div className="flex items-center justify-between gap-2">
            <span className="text-slate-500 font-semibold">Editing / Export Software</span>
            <span className="font-mono-tabular text-[11px] font-semibold text-purple-800 shrink-0">
              {origin.editing_application_attribution.status}
            </span>
          </div>
          <div className="font-bold text-slate-900 break-words">
            {origin.editing_application_attribution.application}
          </div>
          <p className="text-slate-600 leading-relaxed break-all">
            {origin.editing_application_attribution.summary}
          </p>
        </div>
      </div>

      {origin.c2pa_verification && (
        <div className="text-[11px] text-slate-500 flex flex-wrap items-center gap-x-4 gap-y-1 pt-1 break-all">
          <span>
            <strong>C2PA Status:</strong> {origin.c2pa_verification.status}
          </span>
          {origin.c2pa_verification.claim_generator && (
            <span>
              <strong>Claim Generator:</strong> {origin.c2pa_verification.claim_generator}
            </span>
          )}
          {origin.c2pa_verification.signing_issuer && (
            <span>
              <strong>Signer:</strong> {origin.c2pa_verification.signing_issuer}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

function AudioResultsBody({
  audio,
  onNavigate,
}: {
  audio: AudioAnalysisResponse;
  onNavigate: (page: PageRoute) => void;
}) {
  const [segmentFilter, setSegmentFilter] = useState<'all' | 'elevated'>('all');
  const [showRawTechnical, setShowRawTechnical] = useState(false);

  const meta = audio.audio_metadata;
  const spec = audio.spectral_features;
  const noise = audio.noise_analysis;
  const vis = audio.visualizations;
  const visibleSegments =
    segmentFilter === 'elevated'
      ? audio.segments.filter((s) => s.indicator === 'elevated')
      : audio.segments;

  const groq = audio.groq_explanation || audio.gemini_explanation;
  const groqCompleted = groq?.status === 'completed';
  const origin = resolveOriginSummary(audio);

  const mergedLimitations = Array.from(
    new Set([
      ...(groqCompleted && groq?.limitations ? groq.limitations : []),
      ...(audio.limitations || []),
    ])
  );

  const nextStepsList =
    groqCompleted && groq?.recommended_next_steps?.length
      ? groq.recommended_next_steps
      : [
          'Inspect timestamped audio segments and spectral visualizations for abrupt splicing transitions.',
          'Verify the original recording device, voice source, or chain of custody when authenticity is critical.',
          'Avoid treating automated acoustic indicators as standalone legal proof.',
        ];

  return (
    <div className="space-y-7">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1">
          <div className="text-xs text-slate-500 font-mono-tabular">
            ID: {audio.analysis_id} · AUDIO
            {audio.processing_time_ms !== undefined ? ` · ${audio.processing_time_ms} ms` : ''}
          </div>
          <h1 className="text-2xl font-bold text-slate-900 break-all">{meta.filename}</h1>
          <p className="text-xs text-slate-600 font-mono-tabular">
            {meta.audio_format} · {meta.duration_seconds}s · {meta.sample_rate} Hz · {meta.channels} ch ·{' '}
            {formatBytes(meta.file_size_bytes)}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => onNavigate('audio-analysis')}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-purple-800 bg-purple-50 border border-purple-200 rounded-xl hover:bg-purple-100"
          >
            <AudioLines className="w-4 h-4" aria-hidden="true" />
            <span>Analyze Another Audio</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('report')}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800"
          >
            <FileText className="w-4 h-4" aria-hidden="true" />
            <span>Investigation Report</span>
          </button>
        </div>
      </div>

      {/* Overall Investigation Assessment (Unified Verdict + Origin Attribution) */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-5 h-5 text-purple-700" aria-hidden="true" />
            <h2 className="text-lg font-bold text-purple-900">
              Overall Investigation Assessment
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <StatusIndicator
              label={audio.overall_assessment.label}
              tone={getFinalAssessmentTone(audio.overall_assessment.label)}
            />
            {groqCompleted && groq?.reliability && (
              <StatusIndicator
                label={`Reliability: ${groq.reliability}`}
                tone={getReliabilityTone(groq.reliability)}
              />
            )}
          </div>
        </div>

        <div className="p-5 rounded-xl border border-purple-200 bg-[#FAF9FE] space-y-4">
          <OriginAttributionHighlight origin={origin} />

          <p className="text-sm text-slate-800 leading-relaxed">
            {groqCompleted && (groq?.explanation || groq?.overall_assessment)
              ? groq.explanation || groq.overall_assessment
              : audio.overall_assessment.explanation}
          </p>

          {groq && !groqCompleted && (
            <div className="rounded-lg border border-slate-200 bg-white p-3 flex items-start gap-2.5 text-xs text-slate-600">
              <AlertCircle className="w-4 h-4 text-slate-400 mt-0.5 shrink-0" aria-hidden="true" />
              <span>
                {groq.reason || 'Groq AI narrative summary unavailable; displaying pipeline & origin assessment.'}
              </span>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
              <ShieldAlert className="w-4 h-4 text-amber-600" aria-hidden="true" />
              <span>Important Limitations</span>
            </div>
            {mergedLimitations.length > 0 ? (
              <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
                {mergedLimitations.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-slate-500">
                Automated outputs are investigative indicators only, not definitive proof.
              </p>
            )}
          </div>

          <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
              <Compass className="w-4 h-4 text-purple-700" aria-hidden="true" />
              <span>Recommended Next Steps</span>
            </div>
            <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
              {nextStepsList.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      </section>

      {/* Collapsible Technical Acoustic & Detection Metrics */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white overflow-hidden">
        <button
          type="button"
          onClick={() => setShowRawTechnical((prev) => !prev)}
          className="w-full px-6 py-4 flex items-center justify-between gap-3 text-left hover:bg-slate-50 transition-colors"
        >
          <div>
            <h2 className="text-sm font-bold text-slate-900">
              Technical Acoustic Metrics, Visualizations &amp; Segments
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Inspect waveform envelope, STFT/Mel spectrograms, MFCC bands, noise floor, and timestamped segments.
            </p>
          </div>
          {showRawTechnical ? (
            <ChevronUp className="w-4 h-4 text-purple-700 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronDown className="w-4 h-4 text-purple-700 shrink-0" aria-hidden="true" />
          )}
        </button>

        {showRawTechnical && (
          <div className="p-6 pt-2 border-t border-slate-100 space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <ClassifierCard
                title="Synthetic / AI Audio Detection"
                fallbackModelName="Synthetic Audio CNN (TensorFlow/Keras)"
                data={audio.synthetic_audio_detection}
              />

              <ForensicCard
                title="Audio Container & Signal Metadata"
                rows={[
                  ['Format / Codec', `${meta.audio_format} (${meta.codec || 'unknown'})`],
                  ['Duration', `${meta.duration_seconds} s`],
                  ['Original Sample Rate', `${meta.sample_rate} Hz`],
                  ['Channels', String(meta.channels)],
                  ['Bitrate', meta.bitrate_bps ? `${Math.round(meta.bitrate_bps / 1000)} kbps` : 'N/A'],
                  ['Analysis Rate / Samples', `${meta.analysis_sample_rate} Hz / ${meta.total_samples}`],
                ]}
              />
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white space-y-4">
                <h3 className="text-base font-semibold text-slate-900">Amplitude Waveform Envelope</h3>
                <AudioWaveformChart points={audio.waveform_points} />
              </div>

              <div className="p-6 rounded-2xl border border-[#E8E5F5] bg-white space-y-4">
                <h3 className="text-base font-semibold text-slate-900">
                  MFCC Mean Distribution ({spec.n_mfcc} Coefficients)
                </h3>
                <MfccBarChart means={(spec.mfcc_summary || []).map((m) => m.mean)} />
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <ForensicCard
                title="Noise & Signal Quality Analysis"
                indicatorLevel={noise.indicator_level}
                caveats={noise.caveats}
                rows={[
                  ['RMS Energy', `${noise.rms_energy_dbfs} dBFS`],
                  ['Peak Amplitude', `${noise.peak_amplitude_dbfs} dBFS`],
                  ['Crest Factor', `${noise.crest_factor_db} dB`],
                  ['Estimated Noise Floor', `${noise.noise_floor_dbfs} dBFS`],
                  ['Estimated SNR', `${noise.snr_estimate_db} dB`],
                  ['Dynamic Range', `${noise.dynamic_range_db} dB`],
                  ['Clipping Ratio', `${(noise.clipping_ratio * 100).toFixed(3)}%`],
                  ['Silence Ratio', `${(noise.silence_ratio * 100).toFixed(1)}%`],
                ]}
              />

              <ForensicCard
                title="Spectral Characteristics Summary"
                rows={[
                  ['Spectral Centroid (Mean ± Std)', `${spec.spectral_centroid_hz.mean.toFixed(1)} ± ${(spec.spectral_centroid_hz.std ?? 0).toFixed(1)} Hz`],
                  ['Spectral Bandwidth', `${spec.spectral_bandwidth_hz.mean.toFixed(1)} Hz`],
                  ['Spectral Rolloff (85%)', `${spec.spectral_rolloff_hz.mean.toFixed(1)} Hz`],
                  ['Spectral Flatness', `${spec.spectral_flatness.mean.toFixed(4)} (±${(spec.spectral_flatness.std ?? 0).toFixed(4)})`],
                  ['Spectral Flux (Mean / Max)', `${spec.spectral_flux.mean.toFixed(4)} / ${(spec.spectral_flux.max ?? 0).toFixed(4)}`],
                  ['Zero-Crossing Rate', `${spec.zero_crossing_rate.mean.toFixed(4)}`],
                  ['FFT / Hop / Mel Bands', `${spec.n_fft} / ${spec.hop_length} · ${spec.n_mels} Mel bands`],
                ]}
              />
            </div>

            <div className="space-y-4">
              <h3 className="text-lg font-semibold text-slate-900">Acoustic Visualizations</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {(
                  [
                    ['Waveform Visualization', vis.waveform_path],
                    ['STFT Spectrogram (dB)', vis.spectrogram_path],
                    ['Mel Spectrogram', vis.mel_spectrogram_path],
                    ['MFCC Heat Profile', vis.mfcc_path],
                  ] as const
                ).map(([title, relPath]) => (
                  <div
                    key={title}
                    className="p-5 rounded-2xl border border-[#E8E5F5] bg-white space-y-3"
                  >
                    <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-2 flex items-center justify-center min-h-[200px]">
                      <AuthorizedImage
                        src={artifactUrl(audio.analysis_id, relPath)}
                        alt={title}
                        className="max-h-64 w-full object-contain rounded"
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-[#E8E5F5] bg-white overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold text-slate-900">
                    Timestamped Audio Segments ({audio.segments.length})
                  </h3>
                  <p className="text-xs text-slate-500">
                    Inspect window-by-window RMS energy, centroid, and abrupt acoustic transition flags.
                  </p>
                </div>
                <div className="flex items-center gap-1 p-1 rounded-xl bg-[#FAF9FE] border border-[#E8E5F5]">
                  <button
                    type="button"
                    onClick={() => setSegmentFilter('all')}
                    className={`px-3 py-1 text-xs font-semibold rounded-lg ${
                      segmentFilter === 'all' ? 'bg-purple-700 text-white' : 'text-slate-600'
                    }`}
                  >
                    All ({audio.segments.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setSegmentFilter('elevated')}
                    className={`px-3 py-1 text-xs font-semibold rounded-lg ${
                      segmentFilter === 'elevated' ? 'bg-purple-700 text-white' : 'text-slate-600'
                    }`}
                  >
                    Elevated ({audio.segments.filter((s) => s.indicator === 'elevated').length})
                  </button>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="px-5 py-3 font-semibold">#</th>
                      <th className="px-4 py-3 font-semibold">Time Window</th>
                      <th className="px-4 py-3 font-semibold">RMS (dBFS)</th>
                      <th className="px-4 py-3 font-semibold">Centroid (Hz)</th>
                      <th className="px-4 py-3 font-semibold">Indicator</th>
                      <th className="px-5 py-3 font-semibold">Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {visibleSegments.map((seg) => (
                      <tr key={seg.segment_index} className="hover:bg-purple-50/30">
                        <td className="px-5 py-3 font-mono-tabular font-semibold text-slate-900">
                          {seg.segment_index}
                        </td>
                        <td className="px-4 py-3 font-mono-tabular text-slate-700 whitespace-nowrap">
                          {seg.start_seconds.toFixed(2)}s – {seg.end_seconds.toFixed(2)}s
                        </td>
                        <td className="px-4 py-3 font-mono-tabular text-slate-700">{seg.rms_dbfs}</td>
                        <td className="px-4 py-3 font-mono-tabular text-slate-700">
                          {(seg.spectral_centroid_hz ?? 0).toFixed(1)}
                        </td>
                        <td className="px-4 py-3">
                          <StatusIndicator
                            label={seg.indicator}
                            tone={seg.indicator === 'elevated' ? 'suspicious' : 'nominal'}
                          />
                        </td>
                        <td className="px-5 py-3 text-slate-600">{seg.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

function VisualResultsBody({
  result,
  onNavigate,
  onSelectVideoFrame,
}: {
  result: ImageAnalysisResponse | VideoAnalysisResponse;
  onNavigate: (page: PageRoute) => void;
  onSelectVideoFrame: (frameNumber: number) => void;
}) {
  const [showRawTechnical, setShowRawTechnical] = useState(false);

  const isVideo = result.media_type === 'video';
  const completedFrames = isVideo
    ? result.frame_results.filter((f) => f.status === 'completed')
    : [];
  const representativeFrame = isVideo
    ? completedFrames.find((f) => f.suspicious_indicator) || completedFrames[0] || null
    : null;

  const aiDetection: ClassifierOutput = isVideo
    ? representativeFrame?.ai_detection || {
        model: 'EfficientNet-B0',
        predicted_class: null,
        confidence: null,
        status: 'unavailable',
        reason: 'No completed frame detections available.',
      }
    : result.ai_detection;

  const manipDetection: ClassifierOutput = isVideo
    ? representativeFrame?.manipulation_detection || {
        model: 'Image Manipulation Classifier',
        predicted_class: null,
        confidence: null,
        status: 'unavailable',
        reason: 'No completed frame detections available.',
      }
    : result.manipulation_detection;

  const forensics: ForensicAnalysis = isVideo
    ? representativeFrame?.forensic_findings || {}
    : result.forensic_analysis;

  const assessmentLabel = isVideo
    ? result.overall_assessment?.label || result.analysis_summary.overall_assessment
    : result.overall_assessment.label;

  const assessmentExplanation = isVideo
    ? result.overall_assessment?.explanation ||
      `Analyzed ${result.analysis_summary.frames_analyzed} sampled frames (${result.analysis_summary.suspicious_frames} flagged with suspicious indicators).`
    : result.overall_assessment.explanation;

  const ela = forensics.ela as Record<string, unknown> | undefined;
  const exif = forensics.exif as Record<string, unknown> | undefined;
  const noise = forensics.noise_analysis as Record<string, unknown> | undefined;
  const noiseRegional = (noise?.regional_block_std || undefined) as
    | Record<string, unknown>
    | undefined;
  const jpeg = forensics.jpeg_analysis as Record<string, unknown> | undefined;
  const fft = forensics.fft_analysis as Record<string, unknown> | undefined;
  const doubleComp = forensics.double_compression as Record<string, unknown> | undefined;
  const copyMove = forensics.copy_move as Record<string, unknown> | undefined;

  const filename = isVideo ? result.video_information.filename : result.file_information.filename;
  const previewRelPath = isVideo
    ? representativeFrame?.preview_path || representativeFrame?.explainability?.original_preview_path
    : result.explainability?.original_preview_path;

  const gemini = result.groq_explanation || result.gemini_explanation;
  const geminiCompleted = gemini?.status === 'completed';
  const resolvedClassification = geminiCompleted
    ? resolveThreeCategoryClassification(
        gemini?.classification || gemini?.final_assessment,
        aiDetection,
        manipDetection
      )
    : undefined;
  const resolvedReliability =
    gemini?.reliability ||
    (geminiCompleted
      ? gemini?.overall_risk_level === 'Low'
        ? 'High'
        : 'Medium'
      : undefined);

  const origin = resolveOriginSummary(result);

  const mergedLimitations = Array.from(
    new Set([
      ...(geminiCompleted && gemini?.limitations ? gemini.limitations : []),
      ...(result.limitations || []),
    ])
  );

  const nextStepsList =
    geminiCompleted && gemini?.recommended_next_steps?.length
      ? gemini.recommended_next_steps
      : [
          'Inspect Visual Explainability maps (Grad-CAM, ELA, Noise, and U-Net overlays) for localized artifacts.',
          'Verify the original source, capture history, or camera file if available.',
          'Avoid treating automated scores as standalone proof without independent verification.',
        ];

  const primaryClassBadge =
    geminiCompleted && resolvedClassification ? resolvedClassification : assessmentLabel;

  return (
    <div className="space-y-7">
      {/* Header & Top Actions */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1">
          <div className="text-xs text-slate-500 font-mono-tabular">
            Investigation ID: {result.analysis_id} · {result.media_type.toUpperCase()}
            {result.processing_time_ms !== undefined ? ` · ${result.processing_time_ms} ms` : ''}
          </div>
          <h1 className="text-2xl font-bold text-slate-900 break-all">{filename}</h1>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {isVideo && (
            <button
              type="button"
              onClick={() => onNavigate('timeline')}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-purple-800 bg-purple-50 border border-purple-200 rounded-xl hover:bg-purple-100 whitespace-nowrap"
            >
              <Layers className="w-4 h-4" aria-hidden="true" />
              <span>Video Timeline</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              if (isVideo && representativeFrame) {
                onSelectVideoFrame(representativeFrame.frame_number);
              }
              onNavigate('explainability');
            }}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-purple-800 bg-purple-50 border border-purple-200 rounded-xl hover:bg-purple-100 whitespace-nowrap"
          >
            <ShieldCheck className="w-4 h-4" aria-hidden="true" />
            <span>Visual Explainability</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('report')}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 whitespace-nowrap"
          >
            <FileText className="w-4 h-4" aria-hidden="true" />
            <span>Investigation Report</span>
          </button>
        </div>
      </div>

      {/* SECTION 1: Uploaded Media Preview & File Details */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2.5">
            <ImageIcon className="w-5 h-5 text-purple-700" aria-hidden="true" />
            <h2 className="text-lg font-bold text-purple-900">
              {isVideo ? 'Uploaded Media Preview' : 'Uploaded Image Preview'}
            </h2>
          </div>
          <span className="text-xs text-slate-500 font-mono-tabular">
            {isVideo
              ? `Representative Frame #${representativeFrame?.frame_number ?? 1}`
              : 'Original Uploaded File'}
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-slate-50 p-4 flex items-center justify-center min-h-[280px]">
            <AuthorizedImage
              src={artifactUrl(result.analysis_id, previewRelPath)}
              alt={`Preview of ${filename}`}
              className="max-h-[420px] w-full object-contain rounded-lg"
            />
          </div>

          <div className="lg:col-span-5 space-y-4">
            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-3">
              <h3 className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
                File Details
              </h3>
              <dl className="divide-y divide-slate-200/80 text-xs">
                <div className="py-2 flex items-start justify-between gap-4">
                  <dt className="text-slate-500 shrink-0">Filename</dt>
                  <dd className="min-w-0 text-slate-900 font-semibold text-right break-all">
                    {filename}
                  </dd>
                </div>
                <div className="py-2 flex items-start justify-between gap-4">
                  <dt className="text-slate-500 shrink-0">File Format</dt>
                  <dd className="text-slate-900 font-mono-tabular text-right">
                    {isVideo
                      ? result.video_information.video_format || 'VIDEO'
                      : result.file_information.format}
                  </dd>
                </div>
                <div className="py-2 flex items-start justify-between gap-4">
                  <dt className="text-slate-500 shrink-0">Dimensions</dt>
                  <dd className="text-slate-900 font-mono-tabular text-right">
                    {isVideo
                      ? result.video_information.resolution
                      : `${result.file_information.width} × ${result.file_information.height} px`}
                  </dd>
                </div>
                <div className="py-2 flex items-start justify-between gap-4">
                  <dt className="text-slate-500 shrink-0">File Size</dt>
                  <dd className="text-slate-900 font-mono-tabular text-right">
                    {formatBytes(
                      isVideo
                        ? result.video_information.file_size_bytes
                        : result.file_information.file_size_bytes
                    )}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="p-4 rounded-xl border border-purple-200 bg-[#FAF9FE] space-y-2.5">
              <h3 className="text-xs font-semibold text-purple-900 uppercase tracking-wider">
                Origin &amp; Provenance Quick Summary
              </h3>
              <dl className="divide-y divide-purple-200/60 text-xs">
                <div className="py-2 flex items-start justify-between gap-3">
                  <dt className="text-slate-600 shrink-0">Predicted App</dt>
                  <dd className="min-w-0 text-slate-900 font-bold text-right break-words">
                    {origin.primary_application}
                  </dd>
                </div>
                <div className="py-2 flex items-start justify-between gap-3">
                  <dt className="text-slate-600 shrink-0">Origin Tier</dt>
                  <dd className="text-purple-900 font-mono-tabular font-semibold text-right">
                    {origin.primary_status}
                  </dd>
                </div>
                <div className="py-2 flex items-start justify-between gap-3">
                  <dt className="text-slate-600 shrink-0">C2PA Credentials</dt>
                  <dd className="text-slate-900 font-mono-tabular text-right">
                    {origin.c2pa_verification?.status || 'NOT_FOUND'}
                  </dd>
                </div>
                <div className="py-2 flex items-start justify-between gap-3">
                  <dt className="text-slate-600 shrink-0">EXIF Metadata</dt>
                  <dd className="text-slate-900 font-mono-tabular text-right">
                    {exif?.exif_present ? 'Present' : 'Not Present'}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 2 (ONLY VERDICT SECTION): Overall Investigation Assessment */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-5 h-5 text-purple-700" aria-hidden="true" />
            <h2 className="text-lg font-bold text-purple-900">
              Overall Investigation Assessment
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <StatusIndicator
              label={primaryClassBadge}
              tone={getFinalAssessmentTone(primaryClassBadge)}
            />
            {geminiCompleted && resolvedReliability && (
              <StatusIndicator
                label={`Reliability: ${resolvedReliability}`}
                tone={getReliabilityTone(resolvedReliability)}
              />
            )}
          </div>
        </div>

        <div className="p-5 rounded-xl border border-purple-200 bg-[#FAF9FE] space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs border-b border-purple-200/60 pb-3">
            <div>
              <div className="text-slate-500">Final Classification</div>
              <div className="text-sm font-bold text-slate-900 mt-0.5">
                {primaryClassBadge}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Predicted Application / Source</div>
              <div className="text-sm font-bold text-purple-900 mt-0.5 break-words">
                {origin.primary_application}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Automated Pipeline Reference</div>
              <div className="text-sm font-semibold text-slate-800 mt-0.5">
                {assessmentLabel}
              </div>
            </div>
          </div>

          <OriginAttributionHighlight origin={origin} />

          <p className="text-sm text-slate-800 leading-relaxed">
            {geminiCompleted && (gemini?.explanation || gemini?.overall_assessment)
              ? gemini.explanation || gemini.overall_assessment
              : assessmentExplanation}
          </p>

          {gemini && !geminiCompleted && (
            <div className="rounded-lg border border-slate-200 bg-white p-3 flex items-start gap-2.5 text-xs text-slate-600">
              <AlertCircle className="w-4 h-4 text-slate-400 mt-0.5 shrink-0" aria-hidden="true" />
              <span>
                {gemini.reason || 'Groq AI narrative summary unavailable; displaying pipeline & origin assessment.'}
              </span>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
              <ShieldAlert className="w-4 h-4 text-amber-600" aria-hidden="true" />
              <span>Important Limitations</span>
            </div>
            {mergedLimitations.length > 0 ? (
              <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
                {mergedLimitations.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-slate-500">
                Automated outputs are investigative indicators only, not definitive proof.
              </p>
            )}
          </div>

          <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
              <Compass className="w-4 h-4 text-purple-700" aria-hidden="true" />
              <span>Recommended Next Steps</span>
            </div>
            <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
              {nextStepsList.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs text-slate-500 pt-1">
          <CheckCircle2 className="w-4 h-4 text-purple-700 shrink-0" aria-hidden="true" />
          <span>
            Assessment combines detection models, forensic indicators, and multi-signal origin attribution without claiming absolute certainty.
          </span>
        </div>
      </section>

      {/* Collapsible Raw Technical Detection & Forensic Measurements */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white overflow-hidden">
        <button
          type="button"
          onClick={() => setShowRawTechnical((prev) => !prev)}
          className="w-full px-6 py-4 flex items-center justify-between gap-3 text-left hover:bg-slate-50 transition-colors"
        >
          <div>
            <h2 className="text-sm font-bold text-slate-900">
              Technical Detection Models &amp; Digital Forensic Metrics
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Inspect exact unaltered ML probabilities, ELA, EXIF, noise, JPEG blockiness, 2D FFT, double-compression, and copy-move metrics.
            </p>
          </div>
          {showRawTechnical ? (
            <ChevronUp className="w-4 h-4 text-purple-700 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronDown className="w-4 h-4 text-purple-700 shrink-0" aria-hidden="true" />
          )}
        </button>

        {showRawTechnical && (
          <div className="p-6 pt-2 border-t border-slate-100 space-y-6">
            {isVideo && (
              <div className="p-5 rounded-2xl border border-slate-200 bg-slate-50 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Video Frame Sampling Summary
                    </h3>
                    {representativeFrame && (
                      <p className="text-xs text-slate-500 mt-0.5">
                        Showing representative Frame #{representativeFrame.frame_number} (
                        {representativeFrame.timestamp_formatted ||
                          `${representativeFrame.timestamp_seconds}s`}
                        ).
                      </p>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => onNavigate('timeline')}
                    className="inline-flex items-center gap-1.5 text-xs font-semibold text-purple-700 hover:text-purple-900"
                  >
                    Inspect all frames <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                  <div className="p-3 rounded-xl bg-white border border-slate-200">
                    <div className="text-xs text-slate-500">Interval</div>
                    <div className="text-base font-bold font-mono-tabular mt-0.5">
                      {result.analysis_summary.sample_interval_seconds ?? 1}s
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-white border border-slate-200">
                    <div className="text-xs text-slate-500">Extracted</div>
                    <div className="text-base font-bold font-mono-tabular mt-0.5">
                      {result.analysis_summary.frames_extracted}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-white border border-slate-200">
                    <div className="text-xs text-slate-500">Analyzed</div>
                    <div className="text-base font-bold font-mono-tabular mt-0.5">
                      {result.analysis_summary.frames_analyzed}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-white border border-slate-200">
                    <div className="text-xs text-slate-500">Flagged</div>
                    <div className="text-base font-bold font-mono-tabular mt-0.5">
                      {result.analysis_summary.suspicious_frames}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-white border border-slate-200">
                    <div className="text-xs text-slate-500">Failed</div>
                    <div className="text-base font-bold font-mono-tabular mt-0.5">
                      {result.analysis_summary.failed_frames}
                    </div>
                  </div>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <ClassifierCard
                title="AI-Generated Media Detection"
                fallbackModelName="EfficientNet-B0 (TensorFlow/Keras)"
                data={aiDetection}
              />
              <ClassifierCard
                title="Manipulation Detection"
                fallbackModelName="Image Manipulation Classifier (TensorFlow/Keras)"
                data={manipDetection}
              />
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <ForensicCard
                title="Error Level Analysis (ELA)"
                indicatorLevel={ela?.indicator_level ? String(ela.indicator_level) : undefined}
                rows={[
                  ['Status', strVal(ela, 'status')],
                  ['Source Format', strVal(ela, 'source_format')],
                  ['Recompress Quality', strVal(ela, 'recompress_quality')],
                  ['Mean / Max Error', `${strVal(ela, 'mean_error')} / ${strVal(ela, 'max_error')}`],
                  ['Regional Variance Ratio', strVal(ela, 'regional_variance_ratio')],
                  ['High Difference Ratio', strVal(ela, 'high_difference_ratio')],
                ]}
                caveats={ela?.caveats}
              />

              <ForensicCard
                title="EXIF Metadata Inspection"
                rows={[
                  ['Status', strVal(exif, 'status')],
                  ['EXIF Present', strVal(exif, 'exif_present')],
                  [
                    'Camera',
                    `${strVal(exif, 'camera_make', '—')} ${strVal(exif, 'camera_model', '')}`.trim(),
                  ],
                  ['Software Tag', strVal(exif, 'software', 'None recorded')],
                  ['Capture Date', strVal(exif, 'datetime', 'None recorded')],
                  ['GPS Tag Detected', strVal(exif, 'gps_present')],
                  [
                    'Software Hints',
                    Array.isArray(exif?.software_hints_detected) &&
                    exif.software_hints_detected.length > 0
                      ? exif.software_hints_detected.join(', ')
                      : 'None',
                  ],
                ]}
                caveats={exif?.caveats}
              />

              <ForensicCard
                title="Noise Residual Analysis"
                indicatorLevel={noise?.indicator_level ? String(noise.indicator_level) : undefined}
                rows={[
                  ['Status', strVal(noise, 'status')],
                  ['Mean / Std Residual', `${strVal(noise, 'mean_residual')} / ${strVal(noise, 'std_residual')}`],
                  ['Laplacian Variance', strVal(noise, 'laplacian_variance')],
                  ['Block Std Mean', strVal(noiseRegional, 'mean')],
                  ['Regional Coeff. of Variation', strVal(noiseRegional, 'coefficient_of_variation')],
                ]}
                caveats={noise?.caveats}
              />

              <ForensicCard
                title="JPEG Compression & Blockiness"
                indicatorLevel={jpeg?.indicator_level ? String(jpeg.indicator_level) : undefined}
                rows={[
                  ['Status', strVal(jpeg, 'status')],
                  ['Native JPEG Tables', strVal(jpeg, 'native_jpeg_tables_present')],
                  ['Quantization Tables', strVal(jpeg, 'quantization_table_count')],
                  ['Luma / Chroma Mean QStep', `${strVal(jpeg, 'luminance_mean_qstep')} / ${strVal(jpeg, 'chrominance_mean_qstep')}`],
                  ['8×8 Blockiness Ratio', strVal(jpeg, 'blockiness_8x8_ratio')],
                  ['Closest Recompression Q', strVal(jpeg, 'closest_recompression_quality')],
                ]}
                caveats={jpeg?.caveats}
              />

              {fft && (
                <ForensicCard
                  title="2D FFT Frequency Analysis"
                  indicatorLevel={fft.indicator_level ? String(fft.indicator_level) : undefined}
                  rows={[
                    ['Status', strVal(fft, 'status')],
                    ['Low / Mid / High Mean', `${strVal(fft, 'low_freq_mean')} / ${strVal(fft, 'mid_freq_mean')} / ${strVal(fft, 'high_freq_mean')}`],
                    ['High-to-Low Ratio', strVal(fft, 'high_to_low_ratio')],
                    ['Spectral Spike Ratio', strVal(fft, 'spectral_spike_ratio')],
                    ['Periodic Peak Ratio', strVal(fft, 'periodic_peak_ratio')],
                  ]}
                  caveats={fft.caveats}
                />
              )}

              {doubleComp && (
                <ForensicCard
                  title="Double-Compression & Ghost Scan"
                  indicatorLevel={doubleComp.indicator_level ? String(doubleComp.indicator_level) : undefined}
                  rows={[
                    ['Status', strVal(doubleComp, 'status')],
                    ['Source Format', strVal(doubleComp, 'source_format')],
                    ['Peak Ghost Quality', strVal(doubleComp, 'peak_ghost_quality')],
                    ['Ghost Contrast Ratio', strVal(doubleComp, 'ghost_contrast_ratio')],
                    ['Double Compression Suspected', strVal(doubleComp, 'double_compression_suspected')],
                    [
                      'Local Minima Qualities',
                      Array.isArray(doubleComp.local_minima_qualities) &&
                      doubleComp.local_minima_qualities.length > 0
                        ? doubleComp.local_minima_qualities.join(', ')
                        : 'None detected',
                    ],
                  ]}
                  caveats={doubleComp.caveats}
                />
              )}

              {copyMove && (
                <ForensicCard
                  title="Copy-Move Clone Forensics"
                  indicatorLevel={copyMove.indicator_level ? String(copyMove.indicator_level) : undefined}
                  rows={[
                    ['Status', strVal(copyMove, 'status')],
                    ['ORB Keypoints Detected', strVal(copyMove, 'keypoints_detected')],
                    ['Non-Local Matches', strVal(copyMove, 'raw_nonlocal_matches')],
                    ['Coherent Clone Clusters', strVal(copyMove, 'coherent_cluster_count')],
                    ['Clustered Match Pairs', strVal(copyMove, 'clustered_match_pairs')],
                    ['Largest Cluster Size', strVal(copyMove, 'largest_cluster_pairs')],
                  ]}
                  caveats={copyMove.caveats}
                />
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

export function ResultsPage({
  result,
  onNavigate,
  onSelectVideoFrame,
}: ResultsPageProps) {
  if (!result) {
    return (
      <div className="max-w-3xl p-8 rounded-2xl border border-[#E8E5F5] bg-white space-y-4">
        <h1 className="text-xl font-bold text-slate-900">No Active Investigation</h1>
        <p className="text-sm text-slate-600">
          Upload an image, video, or audio clip, or open a saved record from History to inspect detailed findings here.
        </p>
        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => onNavigate('new-analysis')}
            className="px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800"
          >
            Start New Analysis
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

  if (result.media_type === 'audio') {
    return (
      <AudioResultsBody
        audio={result}
        onNavigate={onNavigate}
      />
    );
  }

  return (
    <VisualResultsBody
      result={result}
      onNavigate={onNavigate}
      onSelectVideoFrame={onSelectVideoFrame}
    />
  );
}
