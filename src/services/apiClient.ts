import type {
  AnyAnalysisResponse,
  AudioAnalysisResponse,
  DashboardSummaryResponse,
  GeminiExplainResponse,
  HealthResponse,
  HistoryItem,
  ImageAnalysisResponse,
  JobStatusResponse,
  LiveFrameResponse,
  ReportGenerateResponse,
} from '../types/analysis';
import type {
  AttributionHistoryItem,
  AttributionResponse,
} from '../types/attribution';
import type { MediaCompareResponse } from '../types/lab';

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');

export function apiUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return RAW_BASE ? `${RAW_BASE}${normalized}` : normalized;
}

export function artifactUrl(analysisId: string, relativePath?: string | null): string | null {
  if (!relativePath) return null;
  const cleaned = relativePath.replace(/^\/+/, '');
  return apiUrl(`/api/artifacts/${encodeURIComponent(analysisId)}/${cleaned}`);
}

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === 'string') return data.detail;
    if (Array.isArray(data?.detail) && data.detail.length > 0) {
      return String(data.detail[0]?.msg || data.detail[0]?.detail || 'Validation failed.');
    }
    if (typeof data?.message === 'string') return data.message;
  } catch {
    // ignore non-JSON body
  }
  return `Request failed with status ${res.status}`;
}

async function requestFetch(path: string, init: RequestInit = {}): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), init);
  } catch {
    throw new Error(
      'Backend service unavailable. Please wait a moment for the forensic server to start.'
    );
  }

  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return response;
}

async function requestJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await requestFetch(path, init);
  return (await res.json()) as T;
}

export const apiClient = {

  // Health & Dashboard
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/api/health');
  },

  getDashboardSummary(days = 30): Promise<DashboardSummaryResponse> {
    return requestJson<DashboardSummaryResponse>(`/api/dashboard/summary?days=${days}`);
  },

  // Media Analyses
  analyzeImage(file: File, includeGemini = false): Promise<ImageAnalysisResponse> {
    const form = new FormData();
    form.append('file', file);
    form.append('include_gemini', includeGemini ? 'true' : 'false');
    return requestJson<ImageAnalysisResponse>('/api/analyze/image', {
      method: 'POST',
      body: form,
    });
  },

  analyzeVideo(
    file: File,
    sampleIntervalSeconds: number,
    includeGemini = false
  ): Promise<JobStatusResponse> {
    const form = new FormData();
    form.append('file', file);
    form.append('sample_interval_seconds', String(sampleIntervalSeconds));
    form.append('include_gemini', includeGemini ? 'true' : 'false');
    return requestJson<JobStatusResponse>('/api/analyze/video', {
      method: 'POST',
      body: form,
    });
  },

  analyzeAudio(
    file: File,
    segmentSeconds = 2.0,
    includeGemini = false
  ): Promise<AudioAnalysisResponse> {
    const form = new FormData();
    form.append('file', file);
    form.append('segment_seconds', String(segmentSeconds));
    form.append('include_gemini', includeGemini ? 'true' : 'false');
    return requestJson<AudioAnalysisResponse>('/api/analyze/audio', {
      method: 'POST',
      body: form,
    });
  },

  getJobStatus(jobId: string): Promise<JobStatusResponse> {
    return requestJson<JobStatusResponse>(`/api/jobs/${encodeURIComponent(jobId)}`);
  },

  analyzeLiveFrame(frameBlob: Blob): Promise<LiveFrameResponse> {
    const form = new FormData();
    form.append('file', frameBlob, 'live_frame.jpg');
    return requestJson<LiveFrameResponse>('/api/analyze/frame', {
      method: 'POST',
      body: form,
    });
  },

  // Results & Gemini Explanation
  getResult(analysisId: string): Promise<AnyAnalysisResponse> {
    return requestJson<AnyAnalysisResponse>(`/api/results/${encodeURIComponent(analysisId)}`);
  },

  explainResult(analysisId: string): Promise<GeminiExplainResponse> {
    return requestJson<GeminiExplainResponse>(
      `/api/results/${encodeURIComponent(analysisId)}/explain`,
      { method: 'POST' }
    );
  },

  // Reports & Authenticated Binary Downloads
  generateReport(analysisId: string): Promise<ReportGenerateResponse> {
    return requestJson<ReportGenerateResponse>(`/api/reports/${encodeURIComponent(analysisId)}`, {
      method: 'POST',
    });
  },

  async downloadReport(analysisId: string): Promise<void> {
    const res = await requestFetch(`/api/reports/${encodeURIComponent(analysisId)}/download`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    try {
      const a = document.createElement('a');
      a.href = url;
      a.download = `realitycheck_report_${analysisId}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } finally {
      URL.revokeObjectURL(url);
    }
  },

  async fetchArtifactBlobUrl(url: string): Promise<string> {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Artifact load failed (${res.status})`);
    }
    const blob = await res.blob();
    return URL.createObjectURL(blob);
  },

  // History
  getHistory(params?: { media_type?: string; search?: string }): Promise<HistoryItem[]> {
    const qs = new URLSearchParams();
    if (params?.media_type && params.media_type !== 'all') {
      qs.set('media_type', params.media_type);
    }
    if (params?.search?.trim()) {
      qs.set('search', params.search.trim());
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return requestJson<HistoryItem[]>(`/api/history${suffix}`);
  },

  deleteHistoryItem(analysisId: string): Promise<{ deleted: boolean; analysis_id: string }> {
    return requestJson<{ deleted: boolean; analysis_id: string }>(
      `/api/history/${encodeURIComponent(analysisId)}`,
      { method: 'DELETE' }
    );
  },

  // Media Origin & Tool Attribution Intelligence
  attributeImage(file: File, includeGroq = true): Promise<AttributionResponse> {
    const form = new FormData();
    form.append('file', file);
    form.append('include_groq', includeGroq ? 'true' : 'false');
    return requestJson<AttributionResponse>('/api/attribution/image', {
      method: 'POST',
      body: form,
    });
  },

  attributeVideo(
    file: File,
    sampleIntervalSeconds = 1.0,
    includeGroq = true
  ): Promise<AttributionResponse> {
    const form = new FormData();
    form.append('file', file);
    form.append('sample_interval_seconds', String(sampleIntervalSeconds));
    form.append('include_groq', includeGroq ? 'true' : 'false');
    return requestJson<AttributionResponse>('/api/attribution/video', {
      method: 'POST',
      body: form,
    });
  },

  attributeAudio(
    file: File,
    segmentSeconds = 2.0,
    includeGroq = true
  ): Promise<AttributionResponse> {
    const form = new FormData();
    form.append('file', file);
    form.append('segment_seconds', String(segmentSeconds));
    form.append('include_groq', includeGroq ? 'true' : 'false');
    return requestJson<AttributionResponse>('/api/attribution/audio', {
      method: 'POST',
      body: form,
    });
  },

  getAttributionResult(investigationId: string): Promise<AttributionResponse> {
    return requestJson<AttributionResponse>(
      `/api/attribution/${encodeURIComponent(investigationId)}`
    );
  },

  getAttributionHistory(params?: {
    media_type?: string;
    search?: string;
  }): Promise<AttributionHistoryItem[]> {
    const qs = new URLSearchParams();
    if (params?.media_type && params.media_type !== 'all') {
      qs.set('media_type', params.media_type);
    }
    if (params?.search?.trim()) {
      qs.set('search', params.search.trim());
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return requestJson<AttributionHistoryItem[]>(`/api/attribution/history${suffix}`);
  },

  explainAttribution(investigationId: string): Promise<AttributionResponse> {
    return requestJson<AttributionResponse>(
      `/api/attribution/${encodeURIComponent(investigationId)}/explain`,
      { method: 'POST' }
    );
  },

  async downloadAttributionReport(investigationId: string): Promise<void> {
    const res = await requestFetch(
      `/api/attribution/${encodeURIComponent(investigationId)}/report`
    );
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    try {
      const a = document.createElement('a');
      a.href = url;
      a.download = `realitycheck_attribution_${investigationId}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } finally {
      URL.revokeObjectURL(url);
    }
  },

  // Side-by-Side Media Diff Lab
  compareMedia(leftFile: File, rightFile: File): Promise<MediaCompareResponse> {
    const form = new FormData();
    form.append('left_file', leftFile);
    form.append('right_file', rightFile);
    return requestJson<MediaCompareResponse>('/api/lab/compare', {
      method: 'POST',
      body: form,
    });
  },
};
