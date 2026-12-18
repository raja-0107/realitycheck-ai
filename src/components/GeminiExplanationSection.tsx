import {
  AlertCircle,
  CheckCircle2,
  Compass,
  Lightbulb,
  ShieldAlert,
} from 'lucide-react';
import { StatusIndicator } from './StatusIndicator';
import type { AnyAnalysisResponse, GeminiExplanation } from '../types/analysis';

interface GeminiExplanationSectionProps {
  analysisId?: string;
  explanation?: GeminiExplanation;
  onUpdatedResult?: (updated: AnyAnalysisResponse) => void;
}

function resolveThreeCategoryClass(explanation: GeminiExplanation): string {
  const raw = (explanation.classification || explanation.final_assessment || '').trim().toUpperCase();
  if (raw === 'AI-GENERATED IMAGE' || raw === 'MANIPULATED IMAGE' || raw === 'REAL IMAGE') {
    return raw;
  }
  if (raw.includes('AI') || raw.includes('SYNTHETIC')) return 'AI-GENERATED IMAGE';
  if (raw.includes('MANIPULAT') || raw.includes('EDIT') || raw.includes('TAMPER')) return 'MANIPULATED IMAGE';
  return 'REAL IMAGE';
}

function getReliabilityTone(reliability?: string | null): 'nominal' | 'warning' | 'suspicious' {
  const lowered = (reliability || '').toLowerCase();
  if (lowered === 'high') return 'nominal';
  if (lowered === 'low') return 'suspicious';
  return 'warning';
}

export function GeminiExplanationSection({
  explanation,
}: GeminiExplanationSectionProps) {
  if (!explanation) {
    return null;
  }

  const isCompleted = explanation.status === 'completed';
  const classification = resolveThreeCategoryClass(explanation);
  const reliability = explanation.reliability || 'Medium';

  return (
    <section className="rounded-2xl border border-[#E8E5F5] bg-white p-6 space-y-4 shadow-xs">
      {!isCompleted && (
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 flex items-start gap-3 text-xs text-slate-700">
          <AlertCircle className="w-4 h-4 text-slate-500 mt-0.5 shrink-0" aria-hidden="true" />
          <div className="space-y-1">
            <div className="font-semibold text-slate-900">
              {explanation.status === 'unavailable'
                ? 'Groq explanation unavailable'
                : 'Groq explanation failed'}
            </div>
            <p>
              {explanation.reason ||
                'Configure GROQ_API_KEY in your backend environment to enable authenticity summaries.'}
            </p>
          </div>
        </div>
      )}

      {isCompleted && (
        <div className="space-y-4">
          <div className="p-5 rounded-xl border border-purple-200 bg-[#FAF9FE] space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-bold text-purple-900 uppercase tracking-wider">
                Authenticity Result
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <StatusIndicator label={`Classification: ${classification}`} />
                <StatusIndicator
                  label={`Reliability: ${reliability}`}
                  tone={getReliabilityTone(reliability)}
                />
              </div>
            </div>
            <div>
              <div className="text-xs font-semibold text-purple-800 mb-1">
                AI-Generated Explanation
              </div>
              <p className="text-sm text-slate-800 leading-relaxed">
                {explanation.explanation || explanation.overall_assessment || explanation.what_it_means}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                <Lightbulb className="w-4 h-4 text-purple-700" aria-hidden="true" />
                <span>Supporting Evidence</span>
              </div>
              <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
                {(explanation.evidence_ai_detection || explanation.what_was_detected) && (
                  <li>
                    <strong>AI Detection:</strong>{' '}
                    {explanation.evidence_ai_detection || explanation.what_was_detected}
                  </li>
                )}
                {explanation.evidence_manipulation_detection && (
                  <li>
                    <strong>Manipulation Detection:</strong>{' '}
                    {explanation.evidence_manipulation_detection}
                  </li>
                )}
                {(explanation.evidence_forensic_analysis || explanation.forensic_findings_explanation) && (
                  <li>
                    <strong>Forensic Analysis:</strong>{' '}
                    {explanation.evidence_forensic_analysis || explanation.forensic_findings_explanation}
                  </li>
                )}
                {!explanation.evidence_ai_detection &&
                  !explanation.evidence_forensic_analysis &&
                  explanation.important_evidence.map((item, i) => <li key={i}>{item}</li>)}
              </ul>
            </div>

            <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                <CheckCircle2 className="w-4 h-4 text-purple-700" aria-hidden="true" />
                <span>Confidence</span>
              </div>
              <p className="text-xs text-slate-700 leading-relaxed">
                {explanation.confidence_summary || explanation.confidence_explanation}
              </p>
              {(explanation.contradicting_or_mixed_evidence ||
                explanation.supporting_and_contradicting_findings) && (
                <div className="pt-2 border-t border-slate-200 text-xs text-slate-600">
                  <strong>Conflicting / Mixed Notes:</strong>{' '}
                  {explanation.contradicting_or_mixed_evidence ||
                    explanation.supporting_and_contradicting_findings}
                </div>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                <ShieldAlert className="w-4 h-4 text-amber-600" aria-hidden="true" />
                <span>Important Limitations</span>
              </div>
              <ul className="space-y-1.5 text-xs text-slate-600 list-disc pl-4">
                {explanation.limitations.map((item, i) => (
                  <li key={i}>{item}</li>
                ))}
              </ul>
            </div>

            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                <Compass className="w-4 h-4 text-purple-700" aria-hidden="true" />
                <span>Recommended Next Steps</span>
              </div>
              <ul className="space-y-1.5 text-xs text-slate-600 list-disc pl-4">
                {explanation.recommended_next_steps.map((item, i) => (
                  <li key={i}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
