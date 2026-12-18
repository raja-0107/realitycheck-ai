export type PageRoute =
  | 'dashboard'
  | 'new-analysis'
  | 'image-analysis'
  | 'video-analysis'
  | 'audio-analysis'
  | 'diff-lab'
  | 'results'
  | 'timeline'
  | 'explainability'
  | 'report'
  | 'history'
  | 'settings'
  | 'help';

export interface OriginAttributionSummary {
  primary_application: string;
  primary_category: 'ai_generator' | 'editing_software' | 'camera_or_native' | string;
  primary_status: string;
  primary_statement: string;
  prediction_basis: string;
  ai_generation_attribution: {
    tool: string;
    status: string;
    evidence: string[];
    summary: string;
    candidates?: Array<{
      tool_name: string;
      category: string;
      match_strength: string;
      matched_fields?: string[];
      matched_values?: string[];
      reason: string;
    }>;
  };
  editing_application_attribution: {
    application: string;
    status: string;
    evidence: string[];
    summary: string;
    caveat?: string;
    candidates?: Array<{
      tool_name: string;
      category: string;
      match_strength: string;
      matched_fields?: string[];
      matched_values?: string[];
      reason: string;
    }>;
  };
  c2pa_verification?: {
    status: string;
    verified: boolean;
    c2pa_present: boolean;
    claim_generator?: string | null;
    signing_issuer?: string | null;
    digital_source_type?: string | null;
    ai_generator?: string | null;
    editing_application?: string | null;
    summary?: string;
  };
  provenance_analysis?: {
    provenance_status: string;
    digital_source_type?: string | null;
    declared_ai_generator?: string | null;
    declared_editing_application?: string | null;
    provenance_findings?: string[];
  };
  metadata_highlights?: Record<string, unknown>;
}

export interface ModelHealthEntry {
  name: string;
  loaded: boolean;
  status: string;
  reason?: string | null;
  optional?: boolean;
  input_size?: number[];
  classes?: string[];
  last_conv_layer?: string | null;
}

export interface HealthResponse {
  status: string;
  project_name: string;
  ffmpeg_available: boolean;
  database_ready: boolean;
  groq_configured?: boolean;
  gemini_configured?: boolean;
  models: {
    initialized: boolean;
    efficientnet: ModelHealthEntry;
    manipulation_classifier: ModelHealthEntry;
    unet: ModelHealthEntry;
    audio_detector?: ModelHealthEntry;
  };
}

export interface ClassifierOutput {
  model?: string;
  predicted_class: string | null;
  confidence: number | null;
  class_probabilities?: Record<string, number> | null;
  status: string;
  reason?: string | null;
  limitations?: string[];
}

export interface SupportingFinding {
  source: string;
  category: string;
  level: string;
  summary: string;
}

export interface OverallAssessment {
  label: string;
  explanation: string;
  suspicious_indicator_present?: boolean;
  supporting_findings?: SupportingFinding[];
}

export interface GeminiPossibilityItem {
  title: string;
  supporting_evidence: string[];
  contradicting_evidence: string[];
  evidence_strength: string;
  evidence_basis?: string | null;
}

export interface GeminiExplanation {
  status: 'completed' | 'unavailable' | 'failed';
  provider?: 'groq' | 'gemini' | string;
  model: string;
  reason: string | null;
  generated_at: string | null;
  classification?: string | null;
  reliability?: string | null;
  explanation?: string | null;
  evidence_ai_detection?: string | null;
  evidence_manipulation_detection?: string | null;
  evidence_forensic_analysis?: string | null;
  contradicting_or_mixed_evidence?: string | null;
  confidence_summary?: string | null;
  what_was_detected: string | null;
  what_it_means: string | null;
  why_it_matters: string | null;
  confidence_explanation: string | null;
  suspicious_indicators_summary?: string | null;
  forensic_findings_explanation?: string | null;
  supporting_and_contradicting_findings?: string | null;
  possibilities?: GeminiPossibilityItem[];
  final_assessment?: string | null;
  overall_risk_level?: string | null;
  important_evidence: string[];
  overall_assessment: string | null;
  limitations: string[];
  recommended_next_steps: string[];
}

export interface ForensicAnalysis {
  ela?: Record<string, unknown>;
  exif?: Record<string, unknown>;
  noise_analysis?: Record<string, unknown>;
  jpeg_analysis?: Record<string, unknown>;
  fft_analysis?: Record<string, unknown>;
  double_compression?: Record<string, unknown>;
  copy_move?: Record<string, unknown>;
}

export interface ExplainabilityOutput {
  gradcam_available: boolean;
  heatmap_path: string | null;
  overlay_path?: string | null;
  manipulation_heatmap_path?: string | null;
  manipulation_overlay_path?: string | null;
  target_model?: string | null;
  target_layer?: string | null;
  secondary_model?: string | null;
  secondary_layer?: string | null;
  reason?: string | null;
  unet_available: boolean;
  mask_path: string | null;
  unet_overlay_path?: string | null;
  suspicious_area_ratio?: number | null;
  original_preview_path?: string | null;
  ela_map_path?: string | null;
  noise_map_path?: string | null;
  fft_map_path?: string | null;
  jpeg_ghost_map_path?: string | null;
  copy_move_map_path?: string | null;
  explanations?: Record<string, string>;
  limitations?: string[];
}

export interface ImageAnalysisResponse {
  analysis_id: string;
  media_type: 'image';
  status: string;
  processing_time_ms?: number;
  report_available?: boolean;
  file_information: {
    filename: string;
    format: string;
    width: number;
    height: number;
    file_size_bytes?: number;
  };
  ai_detection: ClassifierOutput;
  manipulation_detection: ClassifierOutput;
  forensic_analysis: ForensicAnalysis;
  explainability: ExplainabilityOutput;
  overall_assessment: OverallAssessment;
  origin_attribution?: OriginAttributionSummary;
  limitations: string[];
  groq_explanation?: GeminiExplanation;
  gemini_explanation?: GeminiExplanation;
}

export interface TimelineItem {
  frame_number: number;
  timestamp_seconds: number;
  timestamp_formatted?: string;
  preview_path: string | null;
  ai_predicted_class: string | null;
  ai_confidence: number | null;
  manipulation_predicted_class: string | null;
  manipulation_confidence: number | null;
  ela_indicator?: string | null;
  noise_indicator?: string | null;
  suspicious_indicator: boolean;
  status: string;
}

export interface VideoFrameResult {
  frame_number: number;
  source_frame_index?: number;
  timestamp_seconds: number;
  timestamp_formatted?: string;
  preview_path?: string | null;
  ai_detection: ClassifierOutput;
  manipulation_detection: ClassifierOutput;
  forensic_findings: ForensicAnalysis;
  explainability: ExplainabilityOutput;
  overall_assessment?: OverallAssessment;
  suspicious_indicator?: boolean;
  status: string;
  error?: string | null;
}

export interface VideoAnalysisResponse {
  analysis_id: string;
  media_type: 'video';
  status: string;
  processing_time_ms?: number;
  report_available?: boolean;
  video_information: {
    filename: string;
    video_format?: string;
    duration_seconds: number;
    fps: number;
    width?: number;
    height?: number;
    resolution: string;
    total_frames: number;
    file_size_bytes?: number;
    codec?: string | null;
  };
  analysis_summary: {
    frames_extracted: number;
    frames_analyzed: number;
    failed_frames: number;
    suspicious_frames: number;
    suspicious_ratio?: number;
    sample_interval_seconds?: number;
    overall_assessment: string;
  };
  overall_assessment?: OverallAssessment;
  origin_attribution?: OriginAttributionSummary;
  video_timeline?: TimelineItem[];
  frame_results: VideoFrameResult[];
  limitations: string[];
  groq_explanation?: GeminiExplanation;
  gemini_explanation?: GeminiExplanation;
}

export interface AudioWaveformPoint {
  t: number;
  min: number;
  max: number;
  rms: number;
}

export interface AudioMetricStats {
  mean: number;
  std?: number;
  min?: number;
  max?: number;
}

export interface AudioSegment {
  segment_index: number;
  start_seconds: number;
  end_seconds: number;
  start_formatted?: string;
  end_formatted?: string;
  duration_seconds: number;
  rms_dbfs: number;
  peak_amplitude: number;
  spectral_centroid_hz: number;
  spectral_flatness: number;
  spectral_flux: number;
  zero_crossing_rate: number;
  indicator: string;
  note: string;
}

export interface AudioAnalysisResponse {
  analysis_id: string;
  media_type: 'audio';
  status: string;
  processing_time_ms?: number;
  report_available?: boolean;
  file_information: {
    filename: string;
    format: string;
    file_size_bytes?: number;
  };
  audio_metadata: {
    filename: string;
    audio_format: string;
    duration_seconds: number;
    sample_rate: number;
    channels: number;
    codec?: string | null;
    bitrate_bps?: number | null;
    file_size_bytes: number;
    analysis_sample_rate: number;
    total_samples: number;
  };
  waveform_points: AudioWaveformPoint[];
  spectral_features: {
    n_fft: number;
    hop_length: number;
    n_mels: number;
    n_mfcc: number;
    mfcc_summary: Array<{
      coefficient: number;
      mean: number;
      std: number;
    }>;
    spectral_centroid_hz: AudioMetricStats;
    spectral_bandwidth_hz: AudioMetricStats;
    spectral_rolloff_hz: AudioMetricStats;
    spectral_flatness: AudioMetricStats;
    spectral_flux: AudioMetricStats;
    zero_crossing_rate: AudioMetricStats;
  };
  noise_analysis: {
    status: string;
    rms_energy_dbfs: number;
    peak_amplitude_dbfs: number;
    crest_factor_db: number;
    noise_floor_dbfs: number;
    active_signal_dbfs: number;
    snr_estimate_db: number;
    dynamic_range_db: number;
    clipping_ratio: number;
    silence_ratio: number;
    indicator_level: string;
    caveats?: string[];
  };
  segments: AudioSegment[];
  synthetic_audio_detection: ClassifierOutput;
  visualizations: {
    waveform_path: string | null;
    spectrogram_path: string | null;
    mel_spectrogram_path: string | null;
    mfcc_path: string | null;
  };
  overall_assessment: OverallAssessment;
  origin_attribution?: OriginAttributionSummary;
  limitations: string[];
  groq_explanation?: GeminiExplanation;
  gemini_explanation?: GeminiExplanation;
}

export type AnyAnalysisResponse =
  | ImageAnalysisResponse
  | VideoAnalysisResponse
  | AudioAnalysisResponse;

export interface JobStatusResponse {
  job_id: string;
  analysis_id: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  progress_percent: number;
  frames_processed: number;
  total_frames: number;
  error?: string | null;
  result?: VideoAnalysisResponse | null;
}

export interface LiveFrameResponse {
  frame_id: string;
  status: string;
  original_resolution: string;
  processed_resolution: string;
  processing_time_ms: number;
  ai_detection: ClassifierOutput;
  manipulation_detection: ClassifierOutput;
  forensic_analysis: ForensicAnalysis;
  overall_assessment: OverallAssessment;
  limitations: string[];
}

export interface HistoryItem {
  id: string;
  filename: string;
  media_type: 'image' | 'video' | 'audio';
  analysis_status: string;
  assessment_label: string;
  suspicious_indicator?: boolean;
  processing_time_ms?: number | null;
  created_at: string;
  completed_at: string | null;
  report_available: boolean;
  frames_extracted?: number | null;
  frames_analyzed?: number | null;
  suspicious_frames?: number | null;
}

export interface ReportGenerateResponse {
  analysis_id: string;
  status: string;
  download_url: string;
}

export interface GeminiExplainResponse {
  analysis_id: string;
  gemini_explanation: GeminiExplanation;
  groq_explanation?: GeminiExplanation;
  result: AnyAnalysisResponse;
}

export interface DashboardDailyPoint {
  date: string;
  images: number;
  videos: number;
  audio: number;
  total: number;
  suspicious: number;
}

export interface DashboardSummaryResponse {
  total_analyses: number;
  suspicious_media: number;
  no_strong_indicators: number;
  inconclusive_or_incomplete: number;
  avg_processing_time_ms: number | null;
  media_breakdown: {
    image: { count: number; percent: number };
    video: { count: number; percent: number };
    audio: { count: number; percent: number };
  };
  daily_series: DashboardDailyPoint[];
  recent_investigations: Array<{
    id: string;
    filename: string;
    media_type: 'image' | 'video' | 'audio';
    assessment_label: string;
    suspicious_indicator: boolean;
    processing_time_ms: number | null;
    report_available: boolean;
    created_at: string;
  }>;
  key_insights: Array<{
    analysis_id: string;
    filename: string;
    media_type: 'image' | 'video' | 'audio';
    assessment_label: string;
    summary: string;
    source: 'gemini' | 'pipeline';
    created_at: string;
  }>;
}
