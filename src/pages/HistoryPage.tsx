import { useEffect, useMemo, useState } from 'react';
import { RefreshCw, Search, Trash2 } from 'lucide-react';
import { apiClient } from '../services/apiClient';
import { ErrorBanner, StatusIndicator } from '../components/StatusIndicator';
import type { HistoryItem, PageRoute } from '../types/analysis';

interface HistoryPageProps {
  activeAnalysisId?: string | null;
  initialSearch?: string;
  onOpenAnalysis: (analysisId: string) => void;
  onDeletedAnalysis: (analysisId: string) => void;
  onNavigate: (page: PageRoute) => void;
}

export function HistoryPage({
  activeAnalysisId,
  initialSearch = '',
  onOpenAnalysis,
  onDeletedAnalysis,
  onNavigate,
}: HistoryPageProps) {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState(initialSearch);
  const [typeFilter, setTypeFilter] = useState<'all' | 'image' | 'video' | 'audio'>('all');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  useEffect(() => {
    setSearchQuery(initialSearch);
  }, [initialSearch]);

  const loadHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiClient.getHistory();
      setItems(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load analysis history.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadHistory();
  }, []);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return items.filter((item) => {
      if (typeFilter !== 'all' && item.media_type !== typeFilter) return false;
      if (!q) return true;
      return (
        item.filename.toLowerCase().includes(q) ||
        item.id.toLowerCase().includes(q) ||
        item.assessment_label.toLowerCase().includes(q)
      );
    });
  }, [items, searchQuery, typeFilter]);

  const handleDelete = async (analysisId: string) => {
    setDeletingId(analysisId);
    setError(null);
    try {
      await apiClient.deleteHistoryItem(analysisId);
      setItems((prev) => prev.filter((item) => item.id !== analysisId));
      setConfirmDeleteId(null);
      if (activeAnalysisId === analysisId) {
        onDeletedAnalysis(analysisId);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete analysis record.');
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Results History</h1>
          <p className="text-sm text-slate-600 mt-1">
            Browse, reopen, or delete stored image, video, and audio authenticity investigations.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadHistory()}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-slate-700 bg-white border border-[#E8E5F5] rounded-xl hover:bg-purple-50/40"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          <span>Refresh</span>
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Search & Filter Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="relative flex-1 min-w-[240px] max-w-md">
          <Search
            className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2"
            aria-hidden="true"
          />
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search by filename, ID, or assessment..."
            className="w-full pl-10 pr-3.5 py-2 text-sm border border-[#E8E5F5] rounded-xl bg-white text-slate-900 focus:outline-none focus:border-purple-600"
          />
        </div>

        <div className="flex items-center gap-1 p-1 rounded-xl bg-white border border-[#E8E5F5]">
          {(['all', 'image', 'video', 'audio'] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTypeFilter(t)}
              className={`px-3.5 py-1.5 text-xs font-semibold rounded-lg capitalize transition-colors ${
                typeFilter === t
                  ? 'bg-purple-700 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      {/* History Table */}
      <div className="rounded-2xl border border-[#E8E5F5] bg-white overflow-hidden">
        {loading ? (
          <div className="p-10 text-center text-sm text-slate-500">
            Loading stored investigations...
          </div>
        ) : filteredItems.length === 0 ? (
          <div className="p-10 text-center space-y-3">
            <p className="text-sm text-slate-600">
              {items.length === 0
                ? 'No stored investigations found yet.'
                : 'No records matched your search or filter.'}
            </p>
            {items.length === 0 && (
              <button
                type="button"
                onClick={() => onNavigate('new-analysis')}
                className="px-4 py-2 text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800"
              >
                Start First Investigation
              </button>
            )}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-[#FAF9FE] text-xs text-slate-600 border-b border-[#E8E5F5]">
                <tr>
                  <th className="px-5 py-3 font-semibold">Filename</th>
                  <th className="px-4 py-3 font-semibold">ID</th>
                  <th className="px-4 py-3 font-semibold">Type</th>
                  <th className="px-4 py-3 font-semibold">Assessment</th>
                  <th className="px-4 py-3 font-semibold">PDF</th>
                  <th className="px-4 py-3 font-semibold">Date</th>
                  <th className="px-5 py-3 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredItems.map((item) => (
                  <tr key={item.id} className="hover:bg-purple-50/30">
                    <td className="px-5 py-3.5 font-medium text-slate-900 max-w-[220px] truncate">
                      {item.filename}
                    </td>
                    <td
                      className="px-4 py-3.5 text-xs text-slate-500 font-mono-tabular"
                      title={item.id}
                    >
                      {item.id.slice(0, 8)}
                    </td>
                    <td className="px-4 py-3.5 text-xs uppercase text-slate-600 font-medium">
                      {item.media_type}
                    </td>
                    <td className="px-4 py-3.5">
                      <StatusIndicator label={item.assessment_label} />
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-600">
                      {item.report_available ? 'Ready' : 'Not generated'}
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-500 font-mono-tabular whitespace-nowrap">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-5 py-3.5 text-right whitespace-nowrap">
                      {confirmDeleteId === item.id ? (
                        <span className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            disabled={deletingId === item.id}
                            onClick={() => void handleDelete(item.id)}
                            className="text-xs font-semibold text-red-700 hover:text-red-900"
                          >
                            {deletingId === item.id ? 'Deleting...' : 'Confirm'}
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteId(null)}
                            className="text-xs text-slate-500 hover:text-slate-700"
                          >
                            Cancel
                          </button>
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-3">
                          <button
                            type="button"
                            onClick={() => onOpenAnalysis(item.id)}
                            className="text-xs font-semibold text-purple-700 hover:text-purple-900"
                          >
                            Open
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteId(item.id)}
                            aria-label={`Delete ${item.filename}`}
                            className="text-slate-400 hover:text-red-600 p-1"
                          >
                            <Trash2 className="w-4 h-4" aria-hidden="true" />
                          </button>
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
