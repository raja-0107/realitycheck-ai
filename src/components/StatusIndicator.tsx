import { AlertTriangle, CheckCircle2, HelpCircle, MinusCircle, XCircle } from 'lucide-react';

interface StatusIndicatorProps {
  label: string;
  tone?: 'nominal' | 'warning' | 'suspicious' | 'unavailable';
}

export function getAssessmentTone(
  label?: string | null
): 'nominal' | 'warning' | 'suspicious' | 'unavailable' {
  const lowered = (label || '').toLowerCase();
  if (!lowered || lowered.includes('incomplete') || lowered.includes('unavailable')) {
    return 'unavailable';
  }
  if (
    lowered.includes('no strong suspicious') ||
    lowered.includes('likely authentic') ||
    lowered === 'real image' ||
    lowered === 'real' ||
    lowered === 'low'
  ) {
    return 'nominal';
  }
  if (lowered === 'medium' || lowered === 'moderate') {
    return 'warning';
  }
  if (
    lowered.includes('ai-generated') ||
    lowered.includes('manipulated') ||
    lowered.includes('potentially') ||
    lowered.includes('potential') ||
    lowered.includes('multiple') ||
    lowered.includes('elevated') ||
    lowered === 'high'
  ) {
    return 'suspicious';
  }
  return 'warning';
}

export function StatusIndicator({ label, tone }: StatusIndicatorProps) {
  const resolved = tone ?? getAssessmentTone(label);

  const styles = {
    nominal: {
      text: 'text-emerald-700',
      bg: 'bg-emerald-50 border-emerald-200',
      Icon: CheckCircle2,
    },
    warning: {
      text: 'text-amber-700',
      bg: 'bg-amber-50 border-amber-200',
      Icon: HelpCircle,
    },
    suspicious: {
      text: 'text-red-700',
      bg: 'bg-red-50 border-red-200',
      Icon: AlertTriangle,
    },
    unavailable: {
      text: 'text-slate-600',
      bg: 'bg-slate-100 border-slate-200',
      Icon: MinusCircle,
    },
  }[resolved];

  const Icon = styles.Icon;

  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded-md border ${styles.bg} ${styles.text}`}
    >
      <Icon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function ErrorBanner({
  message,
  onDismiss,
}: {
  message: string;
  onDismiss?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex items-start justify-between gap-4 p-4 rounded-lg border border-red-200 bg-red-50 text-red-800 text-sm"
    >
      <div className="flex items-start gap-2.5">
        <XCircle className="w-4 h-4 mt-0.5 shrink-0 text-red-600" aria-hidden="true" />
        <span>{message}</span>
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="text-xs font-medium text-red-700 hover:text-red-900 underline shrink-0"
        >
          Dismiss
        </button>
      )}
    </div>
  );
}
