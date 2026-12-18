import { useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  FileSearch,
  HelpCircle,
  Loader2,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { ErrorBanner } from './StatusIndicator';
import type {
  AttributionResponse,
  AttributionStatus,
} from '../types/attribution';

interface AttributionResultsViewProps {
  result: AttributionResponse;
  onStartNew: () => void;
  onDownloadReport: (investigationId: string) => Promise<void>;
  onRequestExplanation?: (investigationId: string) => Promise<void>;
}

function formatBytes(bytes?: number | null): string {
  if (bytes === undefined || bytes === null || Number.isNaN(bytes)) return 'N/A';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatConf(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'Unavailable';
  return `${(value * 100).toFixed(2)}%`;
}

function statusMeta(status?: AttributionStatus | string): {
  label: AttributionStatus | string;
  colorClass: string;
  barClass: string;
  meaning: string;
  Icon: typeof CheckCircle2;
} {
  const norm = (status || 'UNKNOWN').toUpperCase();
  if (norm === 'VERIFIED') {
    return {
      label: 'VERIFIED',
      colorClass: 'text-emerald-700',
      barClass: 'bg-emerald-600',
      meaning:
        'Cryptographically verified Content Credentials (C2PA) directly support this tool identity.',
      Icon: CheckCircle2,
    };
  }
  if (norm === 'METADATA MATCH') {
    return {
      label: 'METADATA MATCH',
      colorClass: 'text-amber-700',
      barClass: 'bg-amber-600',
      meaning:
        'Tool signatures appeared in self-declared metadata (EXIF, XMP, PNG, ID3, or container tags), which is informative but not cryptographically verified.',
      Icon: FileSearch,
    };
  }
  if (norm === 'POSSIBLE MATCH') {
    return {
      label: 'POSSIBLE MATCH',
      colorClass: 'text-amber-700',
      barClass: 'bg-amber-500',
      meaning:
        'Partial or indirect indicators point toward a candidate tool, without sufficient metadata to confirm it.',
      Icon: HelpCircle,
    };
  }
  return {
    label: 'UNKNOWN',
    colorClass: 'text-slate-600',
    barClass: 'bg-slate-400',
    meaning:
      'Insufficient metadata or signed provenance exists to confirm a specific platform or application.',
    Icon: HelpCircle,
  };
}

function classificationTone(classification: string): {
  colorClass: string;
  Icon: typeof CheckCircle2;
} {
  const lowered = classification.toLowerCase();
  if (lowered.includes('ai') || lowered.includes('manipulat')) {
    return { colorClass: 'text-red-700', Icon: ShieldAlert };
  }
  return { colorClass: 'text-emerald-700', Icon: ShieldCheck };
}

function flattenEntries(
  obj: Record<string, unknown> | undefined | null,
  prefix = ''
): Array<[string, string]> {
  if (!obj || typeof obj !== 'object') return [];
  const rows: Array<[string, string]> = [];
  for (const [k, v] of Object.entries(obj)) {
    if (v === null || v === undefined || v === '') continue;
    const label = prefix ? `${prefix}.${k}` : k;
    if (typeof v === 'object' && !Array.isArray(v)) {
      rows.push(...flattenEntries(v as Record<string, unknown>, label));
    } else if (Array.isArray(v)) {
      if (v.length > 0) {
        rows.push([label, v.map((item) => (typeof item === 'object' ? JSON.stringify(item) : String(item))).join(', ')]);
      }
    } else {
      rows.push([label, String(v)]);
    }
  }
  return rows;
}

export function AttributionResultsView({
  result,
  onStartNew,
  onDownloadReport,
  onRequestExplanation,
}: AttributionResultsViewProps) {
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [requestingExplanation, setRequestingExplanation] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [showRawMetadata, setShowRawMetadata] = useState(false);
  const [metadataFilter, setMetadataFilter] = useState('');

  const cls = result.media_classification;
  const aiAttr = result.ai_generation_attribution;
  const edAttr = result.editing_application_attribution;
  const c2pa = result.c2pa_verification;
  const prov = result.provenance_analysis;
  const meta = result.metadata_investigation;
  const corr = result.evidence_correlation;
  const explanation =
    result.groq_attribution_explanation || result.gemini_attribution_explanation;

  const clsTone = classificationTone(cls.classification || '');
  const ClsIcon = clsTone.Icon;
  const aiStatus = statusMeta(aiAttr.status);
  const AiIcon = aiStatus.Icon;
  const edStatus = statusMeta(edAttr.status);
  const EdIcon = edStatus.Icon;

  const handleDownload = async () => {
    setActionError(null);
    setDownloadingPdf(true);
    try {
      await onDownloadReport(result.investigation_id);
    } catch (err) {
      setActionError(
        err instanceof Error
          ? err.message
          : 'Attribution PDF report could not be downloaded.'
      );
    } finally {
      setDownloadingPdf(false);
    }
  };

  const handleTriggerExplanation = async () => {
    if (!onRequestExplanation) return;
    setActionError(null);
    setRequestingExplanation(true);
    try {
      await onRequestExplanation(result.investigation_id);
    } catch (err) {
      setActionError(
        err instanceof Error
          ? err.message
          : 'Unable to generate Groq AI attribution explanation.'
      );
    } finally {
      setRequestingExplanation(false);
    }
  };

  // Build structured metadata summary rows tailored cleanly by media type
  const summaryRows: Array<[string, string]> = [
    ['Media Type', result.media_type.toUpperCase()],
    ['Filename', result.file_information.filename],
    ['File Size', formatBytes(result.file_information.file_size_bytes)],
    [
      'Container / Format',
      meta.container_format ||
        result.file_information.format ||
        result.file_information.video_format ||
        result.file_information.audio_format ||
        'Unknown',
    ],
    ['SHA-256 Digest', result.sha256],
    ['XMP Metadata', meta.xmp_present ? 'Present' : 'Not Found'],
    ['IPTC / DigitalSourceType', meta.digital_source_type || (meta.iptc_present ? 'Present' : 'Not Found')],
    ['ExifTool Inspection', meta.exiftool_used ? 'Available & Parsed' : 'Pure-Python Parser Used'],
  ];

  if (result.media_type === 'image') {
    summaryRows.push(['EXIF Metadata', meta.exif_present ? 'Present' : 'Not Found']);
    summaryRows.push(['GPS Coordinates in EXIF', meta.gps_present ? 'Present' : 'Not Found']);
    summaryRows.push(['PNG Text / Generation Chunks', meta.png_text_present ? 'Present' : 'Not Found']);
  } else if (result.media_type === 'video') {
    const vs = meta.video_stream || {};
    const as = meta.audio_stream || {};
    summaryRows.push([
      'Video Stream',
      vs.present
        ? `Codec ${String(vs.codec || 'unknown')} · ${String(vs.width || '?')}×${String(vs.height || '?')} · ${String(vs.fps || '?')} fps`
        : 'Not detected',
    ]);
    summaryRows.push([
      'Audio Stream',
      as.present
        ? `Codec ${String(as.codec || 'unknown')} · ${String(as.sample_rate || '?')} Hz · ${String(as.channels || '?')} ch`
        : 'No audio stream',
    ]);
  } else if (result.media_type === 'audio') {
    const as = meta.audio_stream || {};
    summaryRows.push(['ID3v1 / ID3v2 Tags', meta.id3_present ? 'Present' : 'Not Found']);
    summaryRows.push([
      'Audio Stream Encoding',
      as.present
        ? `Codec ${String(as.codec || 'unknown')} · ${String(as.sample_rate || '?')} Hz · ${String(as.channels || '?')} ch`
        : String(result.file_information.codec || 'Unknown'),
    ]);
  }

  const detailedRows: Array<[string, string]> = [
    ...flattenEntries(meta.exif_fields, 'exif'),
    ...flattenEntries(meta.xmp_summary, 'xmp'),
    ...flattenEntries(meta.png_text_chunks, 'png'),
    ...flattenEntries(meta.format_tags, 'container'),
    ...flattenEntries(meta.id3_tags, 'id3'),
    ...flattenEntries(meta.riff_tags, 'riff'),
    ...flattenEntries(meta.vorbis_tags, 'vorbis'),
    ...flattenEntries(meta.mutagen_tags, 'mutagen'),
    ...flattenEntries(meta.video_stream, 'video_stream'),
    ...flattenEntries(meta.audio_stream, 'audio_stream'),
  ];

  const filteredDetailedRows = metadataFilter.trim()
    ? detailedRows.filter(
        ([k, v]) =>
          k.toLowerCase().includes(metadataFilter.toLowerCase()) ||
          v.toLowerCase().includes(metadataFilter.toLowerCase())
      )
    : detailedRows;

  const combinedLimitations = Array.from(
    new Set([
      ...(prov.caveats || []),
      ...(edAttr.caveat ? [edAttr.caveat] : []),
      ...(corr.ai_generation_assessment?.caveat ? [corr.ai_generation_assessment.caveat] : []),
      ...(corr.media_manipulation_assessment?.caveat
        ? [corr.media_manipulation_assessment.caveat]
        : []),
      ...(cls.proposed_audio_model_module ? [cls.proposed_audio_model_module] : []),
      ...(explanation?.status === 'completed' && explanation.limitations
        ? explanation.limitations
        : []),
    ])
  );

  return (
    <div className="space-y-6">
      {/* Top Investigation Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1">
          <button
            type="button"
            onClick={onStartNew}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-purple-700 hover:text-purple-900 mb-1"
          >
            <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Analyze Another File</span>
          </button>
          <div className="text-xs text-slate-500 font-mono-tabular">
            Investigation ID: {result.investigation_id} · {result.media_type.toUpperCase()} ORIGIN INTELLIGENCE
            {result.processing_time_ms !== undefined ? ` · ${result.processing_time_ms} ms` : ''}
          </div>
          <h1 className="text-2xl font-bold text-slate-900 break-all">
            {result.file_information.filename}
          </h1>
        </div>

        {/* Section 9: Primary Download Report Action */}
        <div className="flex flex-wrap items-center gap-2.5">
          {onRequestExplanation && (!explanation || explanation.status !== 'completed') && (
            <button
              type="button"
              onClick={() => void handleTriggerExplanation()}
              disabled={requestingExplanation}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-purple-800 bg-purple-50 border border-purple-200 rounded-xl hover:bg-purple-100 disabled:opacity-60 whitespace-nowrap"
            >
              {requestingExplanation ? (
                <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
              ) : (
                <Sparkles className="w-4 h-4" aria-hidden="true" />
              )}
              <span>{requestingExplanation ? 'Explaining...' : 'Explain with Groq AI'}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => void handleDownload()}
            disabled={downloadingPdf}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 disabled:opacity-60 whitespace-nowrap"
          >
            {downloadingPdf ? (
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
            ) : (
              <Download className="w-4 h-4" aria-hidden="true" />
            )}
            <span>{downloadingPdf ? 'Preparing PDF...' : 'Download Attribution Report'}</span>
          </button>
        </div>
      </div>

      {actionError && <ErrorBanner message={actionError} onDismiss={() => setActionError(null)} />}

      {/* C2PA Tampering Warning Banner if present */}
      {prov.c2pa_tampered_or_invalid && (
        <div
          role="alert"
          className="p-4 rounded-xl border border-red-200 bg-red-50 flex items-start gap-3 text-sm text-red-900"
        >
          <AlertTriangle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-1">
            <div className="font-semibold">
              C2PA Content Credentials Validation Warning
            </div>
            <p className="text-xs text-red-800 leading-relaxed">
              Embedded C2PA provenance data failed cryptographic verification or contains a hash mismatch. Claims inside this manifest are rejected and not trusted for tool verification.
            </p>
          </div>
        </div>
      )}

      {/* SECTIONS 1, 2, 3: Strictly Separated Pillars (Classification vs AI Generator vs Editor) */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Separated Media Classification &amp; Attribution Summary
            </h2>
            <p className="text-xs text-slate-500">
              Media authenticity classification, AI generator origin, and editing software identity are evaluated independently and never guessed.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
          {/* 1. Media Classification */}
          <div className="p-6 space-y-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              1. Media Classification
            </div>
            <div className={`flex items-center gap-2 text-lg font-bold ${clsTone.colorClass}`}>
              <ClsIcon className="w-5 h-5 shrink-0" aria-hidden="true" />
              <span>{cls.classification}</span>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">{cls.basis}</p>

            {/* Raw preserved ML scores without weighting */}
            <dl className="pt-2 border-t border-slate-100 space-y-1.5 text-xs">
              {result.media_type === 'image' && (
                <>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">AI Detector Score</dt>
                    <dd className="font-mono-tabular font-semibold text-slate-900 text-right">
                      {cls.ai_model_prediction
                        ? `${cls.ai_model_prediction} (${formatConf(cls.ai_model_confidence)})`
                        : 'Unavailable'}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Manipulation Score</dt>
                    <dd className="font-mono-tabular font-semibold text-slate-900 text-right">
                      {cls.manipulation_model_prediction
                        ? `${cls.manipulation_model_prediction} (${formatConf(cls.manipulation_model_confidence)})`
                        : 'Unavailable'}
                    </dd>
                  </div>
                </>
              )}
              {result.media_type === 'video' && (
                <>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Frames Analyzed</dt>
                    <dd className="font-mono-tabular font-semibold text-slate-900">
                      {cls.frames_analyzed ?? 0}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">AI-Flagged Frames</dt>
                    <dd className="font-mono-tabular font-semibold text-slate-900">
                      {cls.ai_flagged_frames ?? 0}
                      {cls.ai_max_frame_confidence !== null && cls.ai_max_frame_confidence !== undefined
                        ? ` (max ${formatConf(cls.ai_max_frame_confidence)})`
                        : ''}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Manipulated Frames</dt>
                    <dd className="font-mono-tabular font-semibold text-slate-900">
                      {cls.manipulation_flagged_frames ?? 0}
                      {cls.manipulation_max_frame_confidence !== null &&
                      cls.manipulation_max_frame_confidence !== undefined
                        ? ` (max ${formatConf(cls.manipulation_max_frame_confidence)})`
                        : ''}
                    </dd>
                  </div>
                </>
              )}
              {result.media_type === 'audio' && (
                <>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Synthetic Audio Model</dt>
                    <dd className="font-mono-tabular font-semibold text-slate-900 text-right">
                      {cls.synthetic_audio_prediction
                        ? `${cls.synthetic_audio_prediction} (${formatConf(cls.synthetic_audio_confidence)})`
                        : 'Unavailable'}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Synthetic Speech Model</dt>
                    <dd className="font-mono-tabular font-semibold text-slate-900 text-right">
                      {cls.synthetic_speech_prediction
                        ? `${cls.synthetic_speech_prediction} (${formatConf(cls.synthetic_speech_confidence)})`
                        : 'Unavailable'}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Elevated Segments</dt>
                    <dd className="font-mono-tabular font-semibold text-slate-900">
                      {cls.elevated_segments_count ?? 0} / {cls.total_segments_count ?? 0}
                    </dd>
                  </div>
                </>
              )}
            </dl>
          </div>

          {/* 2. AI Generation Tool Attribution */}
          <div className="p-6 space-y-3 min-w-0">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                2. AI Generation Tool
              </span>
              <span
                className={`inline-flex items-center gap-1 text-[11px] font-bold uppercase tracking-wider font-mono-tabular ${aiStatus.colorClass}`}
              >
                <AiIcon className="w-3.5 h-3.5" aria-hidden="true" />
                {aiStatus.label}
              </span>
            </div>

            <div className="text-lg font-bold text-slate-900 break-words">{aiAttr.tool || 'Unknown'}</div>
            <p className="text-xs text-slate-700 leading-relaxed break-words">{aiAttr.summary}</p>
            <p className="text-[11px] text-slate-500 leading-relaxed border-t border-slate-100 pt-2">
              {aiStatus.meaning}
            </p>

            {aiAttr.evidence && aiAttr.evidence.length > 0 && (
              <ul className="space-y-1 text-xs text-slate-600 list-disc pl-4 pt-1">
                {aiAttr.evidence.map((item, idx) => (
                  <li key={idx} className="break-all">{item}</li>
                ))}
              </ul>
            )}
          </div>

          {/* 3. Editing Application Attribution */}
          <div className="p-6 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                3. Editing Application
              </span>
              <span
                className={`inline-flex items-center gap-1 text-[11px] font-bold uppercase tracking-wider font-mono-tabular ${edStatus.colorClass}`}
              >
                <EdIcon className="w-3.5 h-3.5" aria-hidden="true" />
                {edStatus.label}
              </span>
            </div>

            <div className="text-lg font-bold text-slate-900">
              {edAttr.application || 'Unknown'}
            </div>
            <p className="text-xs text-slate-700 leading-relaxed">{edAttr.summary}</p>
            <p className="text-[11px] text-slate-500 leading-relaxed border-t border-slate-100 pt-2">
              {edStatus.meaning}
            </p>

            {edAttr.evidence && edAttr.evidence.length > 0 && (
              <ul className="space-y-1 text-xs text-slate-600 list-disc pl-4 pt-1">
                {edAttr.evidence.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </section>

      {/* SECTION 4: Provenance & C2PA Verification */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              4. Provenance &amp; C2PA Content Credentials
            </h2>
            <p className="text-xs text-slate-500">
              Cryptographic Content Credentials verification and embedded provenance record check.
            </p>
          </div>
          <span
            className={`text-xs font-bold uppercase tracking-wider font-mono-tabular ${
              c2pa.verified
                ? 'text-emerald-700'
                : prov.c2pa_tampered_or_invalid
                  ? 'text-red-700'
                  : 'text-slate-600'
            }`}
          >
            C2PA: {c2pa.status} · Provenance: {prov.provenance_status}
          </span>
        </div>

        <p className="text-sm text-slate-700 leading-relaxed">
          {c2pa.summary || 'No C2PA Content Credentials claim was confirmed in this file.'}
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 border-t border-slate-100 pt-4 text-xs">
          <div>
            <div className="text-slate-500">Manifest Present</div>
            <div className="font-semibold text-slate-900 font-mono-tabular mt-0.5">
              {c2pa.c2pa_present ? 'Yes' : 'No'}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Signature Verified</div>
            <div className="font-semibold text-slate-900 font-mono-tabular mt-0.5">
              {c2pa.verified ? 'Verified' : 'Not Verified'}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Claim Generator</div>
            <div className="font-semibold text-slate-900 mt-0.5 break-all">
              {c2pa.claim_generator || 'None recorded'}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Signing Issuer</div>
            <div className="font-semibold text-slate-900 mt-0.5 break-all">
              {c2pa.signing_issuer || 'None recorded'}
            </div>
          </div>
        </div>

        {prov.provenance_findings && prov.provenance_findings.length > 0 && (
          <ul className="space-y-1 text-xs text-slate-600 list-disc pl-5 border-t border-slate-100 pt-3">
            {prov.provenance_findings.map((finding, idx) => (
              <li key={idx}>{finding}</li>
            ))}
          </ul>
        )}

        {c2pa.validation_errors && c2pa.validation_errors.length > 0 && (
          <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-800 space-y-1">
            <div className="font-semibold">Recorded Validation Errors</div>
            <ul className="list-disc pl-4 space-y-0.5">
              {c2pa.validation_errors.map((err, idx) => (
                <li key={idx}>{err}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {/* SECTION 5: Metadata Summary Table */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              5. Extracted Metadata &amp; Stream Inspection
            </h2>
            <p className="text-xs text-slate-500">
              Inspects EXIF, XMP, PNG chunks, IPTC, ID3/RIFF/Vorbis audio tags, and separate container streams.
            </p>
          </div>
          {detailedRows.length > 0 && (
            <button
              type="button"
              onClick={() => setShowRawMetadata((prev) => !prev)}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-purple-700 hover:text-purple-900"
            >
              {showRawMetadata ? (
                <>
                  <span>Hide Detailed Tag Table ({detailedRows.length})</span>
                  <ChevronUp className="w-4 h-4" />
                </>
              ) : (
                <>
                  <span>View Detailed Tag Table ({detailedRows.length})</span>
                  <ChevronDown className="w-4 h-4" />
                </>
              )}
            </button>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="px-6 py-2.5 font-semibold w-1/3">Inspection Field</th>
                <th className="px-6 py-2.5 font-semibold">Observed Value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {summaryRows.map(([k, v]) => (
                <tr key={k} className="hover:bg-purple-50/20">
                  <td className="px-6 py-2.5 text-slate-500 font-medium">{k}</td>
                  <td className="px-6 py-2.5 text-slate-900 font-mono-tabular break-all">{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {showRawMetadata && detailedRows.length > 0 && (
          <div className="border-t border-slate-200 p-6 space-y-3 bg-slate-50/50">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                Extracted Tag Fields ({filteredDetailedRows.length})
              </h3>
              <input
                type="search"
                value={metadataFilter}
                onChange={(e) => setMetadataFilter(e.target.value)}
                placeholder="Filter metadata keys or values..."
                className="px-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white text-slate-900 w-64 focus:outline-none focus:border-purple-600"
              />
            </div>

            <div className="max-h-80 overflow-y-auto rounded-xl border border-slate-200 bg-white">
              <table className="w-full text-xs text-left">
                <tbody className="divide-y divide-slate-100">
                  {filteredDetailedRows.map(([k, v], idx) => (
                    <tr key={`${k}-${idx}`} className="hover:bg-purple-50/20">
                      <td className="px-4 py-2 text-slate-500 font-mono-tabular align-top w-1/3 break-all">
                        {k}
                      </td>
                      <td className="px-4 py-2 text-slate-900 font-mono-tabular break-all">{v}</td>
                    </tr>
                  ))}
                  {filteredDetailedRows.length === 0 && (
                    <tr>
                      <td colSpan={2} className="px-4 py-4 text-center text-slate-500">
                        No metadata entries match your filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* SECTION 6: Forensic & Model Correlation Findings */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-4">
        <div className="border-b border-slate-100 pb-3">
          <h2 className="text-base font-bold text-slate-900">
            6. Forensic &amp; Evidence Correlation Findings
          </h2>
          <p className="text-xs text-slate-500">
            Cross-signal findings correlating preserved ML outputs, container streams, metadata, and provenance.
          </p>
        </div>

        {result.forensic_findings && result.forensic_findings.length > 0 && (
          <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-5">
            {result.forensic_findings.map((finding, idx) => (
              <li key={idx}>{finding}</li>
            ))}
          </ul>
        )}

        {corr.cross_signal_notes && corr.cross_signal_notes.length > 0 && (
          <div className="pt-3 border-t border-slate-100 space-y-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-purple-900">
              Cross-Signal Correlation Notes
            </h3>
            <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-5">
              {corr.cross_signal_notes.map((note, idx) => (
                <li key={idx}>{note}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {/* SECTION 7: Groq AI Plain-English Explanation */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-purple-700" aria-hidden="true" />
            <h2 className="text-base font-bold text-slate-900">
              7. Plain-English Origin Explanation (Groq AI)
            </h2>
          </div>
          {explanation?.model && (
            <span className="text-xs text-slate-500 font-mono-tabular">{explanation.model}</span>
          )}
        </div>

        {!explanation && (
          <div className="text-xs text-slate-600 flex flex-wrap items-center justify-between gap-3">
            <span>
              Groq AI plain-English attribution explanation was not requested during upload.
            </span>
            {onRequestExplanation && (
              <button
                type="button"
                onClick={() => void handleTriggerExplanation()}
                disabled={requestingExplanation}
                className="px-3 py-1.5 text-xs font-semibold text-purple-800 bg-purple-50 border border-purple-200 rounded-lg hover:bg-purple-100"
              >
                {requestingExplanation ? 'Generating...' : 'Generate Explanation'}
              </button>
            )}
          </div>
        )}

        {explanation && explanation.status !== 'completed' && (
          <div className="text-xs text-slate-600 space-y-1">
            <div className="font-semibold text-slate-800">
              {explanation.status === 'unavailable'
                ? 'Groq AI explanation unavailable'
                : 'Groq AI explanation could not complete'}
            </div>
            <p>
              {explanation.reason ||
                'GROQ_API_KEY is not configured in backend environment variables.'}
            </p>
          </div>
        )}

        {explanation && explanation.status === 'completed' && (
          <div className="space-y-4 text-sm text-slate-700">
            {explanation.overall_assessment && (
              <p className="leading-relaxed text-slate-800 font-medium">
                {explanation.overall_assessment}
              </p>
            )}

            <div className="grid grid-cols-1 md:grid-cols-3 gap-5 border-t border-slate-100 pt-4 text-xs">
              <div className="space-y-1">
                <div className="font-semibold text-purple-900">AI Generation Origin</div>
                <p className="text-slate-600 leading-relaxed">
                  {explanation.origin_attribution_explanation || explanation.what_it_means}
                </p>
              </div>
              <div className="space-y-1">
                <div className="font-semibold text-purple-900">Editing Software Findings</div>
                <p className="text-slate-600 leading-relaxed">
                  {explanation.editing_tool_explanation}
                </p>
              </div>
              <div className="space-y-1">
                <div className="font-semibold text-purple-900">Provenance &amp; C2PA Meaning</div>
                <p className="text-slate-600 leading-relaxed">
                  {explanation.provenance_and_c2pa_explanation || explanation.why_it_matters}
                </p>
              </div>
            </div>

            {explanation.important_evidence && explanation.important_evidence.length > 0 && (
              <div className="border-t border-slate-100 pt-3 text-xs space-y-1.5">
                <div className="font-semibold text-slate-800">Key Evidence Highlighted</div>
                <ul className="list-disc pl-5 space-y-1 text-slate-600">
                  {explanation.important_evidence.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}

            {explanation.recommended_next_steps && explanation.recommended_next_steps.length > 0 && (
              <div className="border-t border-slate-100 pt-3 text-xs space-y-1.5">
                <div className="font-semibold text-slate-800">Recommended Verification Steps</div>
                <ul className="list-disc pl-5 space-y-1 text-slate-600">
                  {explanation.recommended_next_steps.map((step, idx) => (
                    <li key={idx}>{step}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </section>

      {/* SECTION 8 & 9: Confidence Basis, Limitations & Report Export */}
      <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-4">
        <div className="border-b border-slate-100 pb-3">
          <h2 className="text-base font-bold text-slate-900">
            8. Evidence Basis, Confidence Interpretation &amp; Limitations
          </h2>
          <p className="text-xs text-slate-500">
            Tool attribution relies on qualitative evidence tiers rather than fabricated probability scores.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs border-b border-slate-100 pb-4">
          <div className="space-y-1">
            <div className="font-semibold text-slate-800">AI Generator Basis</div>
            <p className="text-slate-600 leading-relaxed">
              {corr.generation_tool_attribution?.confidence_basis}
            </p>
          </div>
          <div className="space-y-1">
            <div className="font-semibold text-slate-800">Editing Application Basis</div>
            <p className="text-slate-600 leading-relaxed">
              {corr.editing_application_attribution?.confidence_basis}
            </p>
          </div>
        </div>

        {combinedLimitations.length > 0 && (
          <ul className="space-y-1.5 text-xs text-slate-600 list-disc pl-5">
            {combinedLimitations.map((lim, idx) => (
              <li key={idx}>{lim}</li>
            ))}
          </ul>
        )}

        <div className="pt-4 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs text-slate-500">
            Export a complete PDF summary including media classification, C2PA credentials, metadata tables, and caveats.
          </div>
          <button
            type="button"
            onClick={() => void handleDownload()}
            disabled={downloadingPdf}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 disabled:opacity-60"
          >
            {downloadingPdf ? (
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
            ) : (
              <Download className="w-4 h-4" aria-hidden="true" />
            )}
            <span>{downloadingPdf ? 'Preparing PDF...' : 'Download Attribution PDF Report'}</span>
          </button>
        </div>
      </section>
    </div>
  );
}
