import { useCallback, useState } from 'react';
import { MainLayout } from './layouts/MainLayout';
import { ErrorBanner } from './components/StatusIndicator';
import { apiClient } from './services/apiClient';
import { DashboardPage } from './pages/DashboardPage';
import { NewAnalysisPage } from './pages/NewAnalysisPage';
import { ImageAnalysisPage } from './pages/ImageAnalysisPage';
import { VideoAnalysisPage } from './pages/VideoAnalysisPage';
import { AudioAnalysisPage } from './pages/AudioAnalysisPage';
import { MediaDiffLabPage } from './pages/MediaDiffLabPage';
import { ResultsPage } from './pages/ResultsPage';
import { VideoTimelinePage } from './pages/VideoTimelinePage';
import { ExplainabilityPage } from './pages/ExplainabilityPage';
import { ReportPage } from './pages/ReportPage';
import { HistoryPage } from './pages/HistoryPage';
import { SettingsPage } from './pages/SettingsPage';
import { HelpSupportPage } from './pages/HelpSupportPage';
import type { AnyAnalysisResponse, PageRoute } from './types/analysis';

export default function App() {
  const [currentPage, setCurrentPage] = useState<PageRoute>('dashboard');
  const [activeResult, setActiveResult] = useState<AnyAnalysisResponse | null>(null);
  const [selectedVideoFrame, setSelectedVideoFrame] = useState<number | null>(null);
  const [historySearchQuery, setHistorySearchQuery] = useState<string>('');
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [appError, setAppError] = useState<string | null>(null);

  const handleNavigate = useCallback((page: PageRoute) => {
    setAppError(null);
    if (page !== 'history') {
      setHistorySearchQuery('');
    }
    setCurrentPage(page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const handleSearchSubmit = useCallback((query: string) => {
    setAppError(null);
    setHistorySearchQuery(query);
    setCurrentPage('history');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const handleAnalysisComplete = useCallback((result: AnyAnalysisResponse) => {
    setAppError(null);
    setActiveResult(result);
    if (result.media_type === 'video') {
      const firstCompleted =
        result.frame_results.find((f) => f.suspicious_indicator && f.status === 'completed') ||
        result.frame_results.find((f) => f.status === 'completed');
      setSelectedVideoFrame(firstCompleted?.frame_number ?? null);
    } else {
      setSelectedVideoFrame(null);
    }
    setCurrentPage('results');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const handleOpenAnalysis = useCallback(
    async (analysisId: string) => {
      setLoadingAnalysis(true);
      setAppError(null);
      try {
        const result = await apiClient.getResult(analysisId);
        handleAnalysisComplete(result);
      } catch (err) {
        setAppError(
          err instanceof Error ? err.message : 'Unable to load the requested analysis result.'
        );
      } finally {
        setLoadingAnalysis(false);
      }
    },
    [handleAnalysisComplete]
  );

  const handleDeletedAnalysis = useCallback(
    (deletedId: string) => {
      if (activeResult?.analysis_id === deletedId) {
        setActiveResult(null);
        setSelectedVideoFrame(null);
      }
    },
    [activeResult]
  );

  const renderPage = () => {
    switch (currentPage) {
      case 'dashboard':
        return (
          <DashboardPage
            onNavigate={handleNavigate}
            onOpenAnalysis={handleOpenAnalysis}
          />
        );
      case 'new-analysis':
        return (
          <NewAnalysisPage onAnalysisComplete={handleAnalysisComplete} />
        );
      case 'image-analysis':
        return <ImageAnalysisPage onAnalysisComplete={handleAnalysisComplete} />;
      case 'video-analysis':
        return <VideoAnalysisPage onAnalysisComplete={handleAnalysisComplete} />;
      case 'audio-analysis':
        return <AudioAnalysisPage onAnalysisComplete={handleAnalysisComplete} />;
      case 'diff-lab':
        return <MediaDiffLabPage />;
      case 'results':
        return (
          <ResultsPage
            result={activeResult}
            onNavigate={handleNavigate}
            onSelectVideoFrame={setSelectedVideoFrame}
            onResultUpdated={setActiveResult}
          />
        );
      case 'timeline':
        return (
          <VideoTimelinePage
            result={activeResult}
            selectedFrameNumber={selectedVideoFrame}
            onSelectFrame={setSelectedVideoFrame}
            onNavigate={handleNavigate}
          />
        );
      case 'explainability':
        return (
          <ExplainabilityPage
            result={activeResult}
            selectedFrameNumber={selectedVideoFrame}
            onSelectFrame={setSelectedVideoFrame}
            onNavigate={handleNavigate}
          />
        );
      case 'report':
        return <ReportPage result={activeResult} onNavigate={handleNavigate} />;
      case 'history':
        return (
          <HistoryPage
            activeAnalysisId={activeResult?.analysis_id ?? null}
            initialSearch={historySearchQuery}
            onOpenAnalysis={handleOpenAnalysis}
            onDeletedAnalysis={handleDeletedAnalysis}
            onNavigate={handleNavigate}
          />
        );
      case 'settings':
        return <SettingsPage />;
      case 'help':
        return <HelpSupportPage onNavigate={handleNavigate} />;
      default:
        return (
          <DashboardPage
            onNavigate={handleNavigate}
            onOpenAnalysis={handleOpenAnalysis}
          />
        );
    }
  };

  return (
    <MainLayout
      currentPage={currentPage}
      onNavigate={handleNavigate}
      onSearchSubmit={handleSearchSubmit}
      activeResult={activeResult}
    >
      {appError && (
        <div className="mb-6">
          <ErrorBanner message={appError} onDismiss={() => setAppError(null)} />
        </div>
      )}
      {loadingAnalysis && (
        <div className="mb-6 p-4 rounded-xl border border-purple-200 bg-purple-50 text-xs font-medium text-purple-900">
          Loading saved investigation record...
        </div>
      )}
      {renderPage()}
    </MainLayout>
  );
}
