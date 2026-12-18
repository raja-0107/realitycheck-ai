export interface ComparedAssetProfile {
  filename: string;
  media_type: 'image' | 'audio' | 'video';
  format: string;
  file_size_bytes: number;
  sha256: string;
  c2pa_status: string;
  c2pa_verified: boolean;
  c2pa_claim_generator?: string | null;
  ai_tool: string;
  ai_tool_status: string;
  editing_app: string;
  editing_app_status: string;
}

export interface MetadataTagEntry {
  key: string;
  value: string;
}

export interface MetadataModifiedEntry {
  key: string;
  left_value: string;
  right_value: string;
}

export interface VisualDiffResult {
  available: boolean;
  reason?: string;
  left_dimensions?: string;
  right_dimensions?: string;
  dimension_mismatch?: boolean;
  mae?: number;
  rmse?: number;
  psnr_db?: number;
  ssim?: number;
  max_pixel_diff?: number;
  changed_pixel_ratio?: number;
  ela_mean_delta?: number | null;
  left_preview_data_url?: string;
  right_preview_data_url?: string;
  pixel_diff_heatmap_data_url?: string;
  ela_delta_data_url?: string | null;
}

export interface AudioDiffResult {
  available: boolean;
  left_stream?: Record<string, unknown>;
  right_stream?: Record<string, unknown>;
  duration_delta_seconds?: number | null;
  dsp_available?: boolean;
  left_centroid_hz?: number;
  right_centroid_hz?: number;
  centroid_delta_hz?: number;
  left_snr_db?: number | null;
  right_snr_db?: number | null;
}

export interface MediaCompareResponse {
  status: string;
  media_types_match: boolean;
  identical_bytes: boolean;
  file_size_delta_bytes: number;
  left: ComparedAssetProfile;
  right: ComparedAssetProfile;
  metadata_diff: {
    added: MetadataTagEntry[];
    removed: MetadataTagEntry[];
    modified: MetadataModifiedEntry[];
    unchanged_count: number;
    total_left_tags: number;
    total_right_tags: number;
  };
  provenance_diff: {
    c2pa_stripped: boolean;
    left_c2pa_status: string;
    right_c2pa_status: string;
    ai_tool_changed: boolean;
    editing_app_changed: boolean;
  };
  visual_diff: VisualDiffResult | null;
  audio_diff: AudioDiffResult | null;
  diff_summary_notes: string[];
}
