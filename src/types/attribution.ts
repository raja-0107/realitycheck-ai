export type AttributionMediaType = 'image' | 'video' | 'audio';

export type AttributionStatus =
  | 'VERIFIED'
  | 'METADATA MATCH'
  | 'POSSIBLE MATCH'
  | 'UNKNOWN';

export interface AttributionCandidate {
  tool_name: string;
  category: string;
  match_strength: AttributionStatus | string;
  matched_fields: string[];
  matched_values: string[];
  reason: string;
}

export interface MediaClassificationAttribution {
  classification: string;
  is_ai_generated: boolean;
  is_manipulated: boolean;
  ai_model_prediction?: string | null;
  ai_model_confidence?: number | null;
  manipulation_model_prediction?: string | null;
  manipulation_model_confidence?: number | null;
  frames_analyzed?: number;
  ai_flagged_frames?: number;
  manipulation_flagged_frames?: number;
  ai_max_frame_confidence?: number | null;
  manipulation_max_frame_confidence?: number | null;
  ml_model_available?: boolean;
  synthetic_audio_prediction?: string | null;
  synthetic_audio_confidence?: number | null;
  synthetic_speech_prediction?: string | null;
  synthetic_speech_confidence?: number | null;
  elevated_segments_count?: number;
  total_segments_count?: number;
  basis: string;
  proposed_audio_model_module?: string | null;
}

export interface AiGenerationAttribution {
  tool: string;
  status: AttributionStatus | string;
  evidence: string[];
  candidates: AttributionCandidate[];
  summary: string;
}

export interface EditingApplicationAttribution {
  application: string;
  status: AttributionStatus | string;
  evidence: string[];
  candidates: AttributionCandidate[];
  summary: string;
  caveat?: string;
}

export interface C2paVerificationResult {
  status: string;
  verified: boolean;
  c2pa_present: boolean;
  c2pa_python_available?: boolean;
  containers_detected?: Array<Record<string, unknown>>;
  claim_generator?: string | null;
  signing_issuer?: string | null;
  signing_time?: string | null;
  actions?: Array<Record<string, unknown> | string>;
  digital_source_type?: string | null;
  ai_generator?: string | null;
  editing_application?: string | null;
  validation_errors?: string[];
  summary?: string;
}

export interface ProvenanceAnalysisResult {
  provenance_status: 'VERIFIED' | 'INVALID' | 'METADATA_ONLY' | 'NONE' | string;
  c2pa_verified?: boolean;
  c2pa_tampered_or_invalid?: boolean;
  digital_source_type?: string | null;
  declared_ai_generator?: string | null;
  declared_editing_application?: string | null;
  provenance_findings?: string[];
  caveats?: string[];
}

export interface MetadataInvestigationResult {
  container_format?: string | null;
  ffprobe_format_name?: string | null;
  format_tags?: Record<string, unknown>;
  exif_present?: boolean;
  exif_fields?: Record<string, unknown>;
  gps_present?: boolean;
  xmp_present?: boolean;
  xmp_summary?: Record<string, unknown> | null;
  png_text_present?: boolean;
  png_text_chunks?: Record<string, unknown>;
  jpeg_comments?: string[];
  iptc_present?: boolean;
  id3_present?: boolean;
  id3_tags?: Record<string, unknown>;
  riff_tags?: Record<string, unknown>;
  vorbis_tags?: Record<string, unknown>;
  mutagen_tags?: Record<string, unknown>;
  video_stream?: Record<string, unknown>;
  audio_stream?: Record<string, unknown>;
  digital_source_type?: string | null;
  exiftool_used?: boolean;
}

export interface EvidenceCorrelationAssessment {
  detected?: boolean;
  classification_label?: string;
  ml_model_available?: boolean;
  ml_signals?: Record<string, unknown>;
  c2pa_integrity_warning?: boolean;
  supporting_evidence?: string[];
  caveat?: string;
}

export interface ToolAssessmentSummary {
  tool?: string;
  application?: string;
  status: AttributionStatus | string;
  verified: boolean;
  confidence_basis: string;
  evidence: string[];
  candidates: AttributionCandidate[];
  summary: string;
  caveat?: string;
}

export interface EvidenceCorrelationResult {
  media_type: AttributionMediaType | string;
  evidence_sources_present: string[];
  overall_media_classification: string;
  ai_generation_assessment: EvidenceCorrelationAssessment;
  media_manipulation_assessment: EvidenceCorrelationAssessment;
  generation_tool_attribution: ToolAssessmentSummary;
  editing_application_attribution: ToolAssessmentSummary;
  cross_signal_notes: string[];
  forensic_findings_snapshot: string[];
}

export interface GroqAttributionExplanation {
  status: 'completed' | 'unavailable' | 'failed';
  provider?: string;
  model: string;
  reason: string | null;
  generated_at: string | null;
  what_was_detected: string | null;
  what_it_means: string | null;
  why_it_matters: string | null;
  confidence_explanation: string | null;
  origin_attribution_explanation: string | null;
  editing_tool_explanation: string | null;
  provenance_and_c2pa_explanation: string | null;
  important_evidence: string[];
  overall_assessment: string | null;
  limitations: string[];
  recommended_next_steps: string[];
  overall_risk_level?: string | null;
}

export type GeminiAttributionExplanation = GroqAttributionExplanation;

export interface AttributionResponse {
  investigation_id: string;
  media_type: AttributionMediaType;
  status: string;
  processing_time_ms?: number;
  created_at?: string;
  report_available?: boolean;
  file_information: {
    filename: string;
    format?: string;
    video_format?: string;
    audio_format?: string;
    width?: number;
    height?: number;
    resolution?: string;
    dimensions?: { width?: number; height?: number } | string;
    duration_seconds?: number;
    fps?: number;
    sample_rate?: number;
    channels?: number;
    codec?: string | null;
    bitrate_bps?: number | null;
    file_size_bytes?: number;
  };
  sha256: string;
  media_classification: MediaClassificationAttribution;
  ai_generation_attribution: AiGenerationAttribution;
  editing_application_attribution: EditingApplicationAttribution;
  metadata_investigation: MetadataInvestigationResult;
  c2pa_verification: C2paVerificationResult;
  provenance_analysis: ProvenanceAnalysisResult;
  evidence_correlation: EvidenceCorrelationResult;
  forensic_findings: string[];
  ml_and_forensic_analysis?: Record<string, unknown>;
  groq_attribution_explanation?: GroqAttributionExplanation;
  gemini_attribution_explanation?: GroqAttributionExplanation;
}

export interface AttributionHistoryItem {
  investigation_id: string;
  filename: string;
  media_type: AttributionMediaType;
  classification: string;
  ai_tool: string;
  ai_tool_status: AttributionStatus | string;
  editing_app: string;
  editing_app_status: AttributionStatus | string;
  c2pa_status?: string;
  created_at: string;
  processing_time_ms?: number | null;
  report_available?: boolean;
}
