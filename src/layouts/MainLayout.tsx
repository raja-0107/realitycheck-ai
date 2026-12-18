import React, { useState } from 'react';
import {
  Activity,
  AudioLines,
  Columns2,
  FileText,
  Film,
  HelpCircle,
  History,
  Image as ImageIcon,
  Layers,
  LayoutDashboard,
  Menu,
  PlusCircle,
  Search,
  Settings,
  ShieldCheck,
  X,
} from 'lucide-react';
import type { AnyAnalysisResponse, PageRoute } from '../types/analysis';

interface MainLayoutProps {
  currentPage: PageRoute;
  onNavigate: (page: PageRoute) => void;
  onSearchSubmit: (query: string) => void;
  activeResult: AnyAnalysisResponse | null;
  children: React.ReactNode;
}

interface NavItem {
  id: PageRoute;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  requiresResult?: boolean;
  videoOnly?: boolean;
  imageOrVideoOnly?: boolean;
}

const PRIMARY_NAV: NavItem[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'new-analysis', label: 'New Analysis', icon: PlusCircle },
  { id: 'image-analysis', label: 'Image Analysis', icon: ImageIcon },
  { id: 'video-analysis', label: 'Video Analysis', icon: Film },
  { id: 'audio-analysis', label: 'Audio Analysis', icon: AudioLines },
  { id: 'diff-lab', label: 'Media Diff Lab', icon: Columns2 },
  { id: 'history', label: 'Results History', icon: History },
  { id: 'report', label: 'Reports', icon: FileText },
  { id: 'settings', label: 'Settings', icon: Settings },
  { id: 'help', label: 'Help & Support', icon: HelpCircle },
];

const ACTIVE_NAV: NavItem[] = [
  { id: 'results', label: 'Active Results', icon: Activity, requiresResult: true },
  { id: 'timeline', label: 'Video Timeline', icon: Layers, requiresResult: true, videoOnly: true },
  {
    id: 'explainability',
    label: 'Visual Explainability',
    icon: ShieldCheck,
    requiresResult: true,
    imageOrVideoOnly: true,
  },
];

export function MainLayout({
  currentPage,
  onNavigate,
  onSearchSubmit,
  activeResult,
  children,
}: MainLayoutProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [searchInput, setSearchInput] = useState('');

  const handleSelectPage = (page: PageRoute) => {
    setMobileMenuOpen(false);
    onNavigate(page);
  };

  const handleSearchForm = (e: React.FormEvent) => {
    e.preventDefault();
    onSearchSubmit(searchInput);
  };

  const renderSidebarNav = () => (
    <div className="flex flex-col h-full justify-between">
      <div className="space-y-6">
        {/* Brand Header */}
        <button
          type="button"
          onClick={() => handleSelectPage('dashboard')}
          className="w-full text-left flex items-center gap-3 px-2 py-1.5 rounded-xl hover:bg-[#F5F2FF] transition-colors"
        >
          <div className="w-10 h-10 rounded-xl bg-[#6C4AE2] flex items-center justify-center shadow-sm shrink-0">
            <ShieldCheck className="w-5 h-5 text-white" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="text-base font-bold tracking-tight text-[#202938] whitespace-nowrap">
              REALITYCHECK AI
            </div>
            <div className="text-[11px] text-slate-500 whitespace-nowrap">
              Analyse · Investigate · Verify
            </div>
          </div>
        </button>

        {/* Main Navigation */}
        <nav className="space-y-1 pt-4 border-t border-[#E5E7EB]" aria-label="Primary sidebar navigation">
          {PRIMARY_NAV.map((item) => {
            const Icon = item.icon;
            const active = currentPage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelectPage(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-[#F0EBFF] text-[#6C4AE2] font-semibold'
                    : 'text-[#202938] font-medium hover:bg-[#F5F2FF]'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0 text-[#6C4AE2]" aria-hidden="true" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Active Investigation Sub-Navigation */}
        {activeResult && (
          <div className="pt-4 border-t border-[#E5E7EB] space-y-1">
            <div className="px-3.5 pb-1 text-[11px] font-medium text-slate-500">
              Current Investigation
            </div>
            {ACTIVE_NAV.map((item) => {
              if (item.videoOnly && activeResult.media_type !== 'video') return null;
              if (item.imageOrVideoOnly && activeResult.media_type === 'audio') return null;
              const Icon = item.icon;
              const active = currentPage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleSelectPage(item.id)}
                  className={`w-full flex items-center gap-3 px-3.5 py-2 rounded-xl text-xs transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-[#F0EBFF] text-[#6C4AE2] font-semibold'
                      : 'text-[#202938] font-medium hover:bg-[#F5F2FF]'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0 text-[#6C4AE2]" aria-hidden="true" />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Bottom Workspace Indicator */}
      <div className="pt-4 border-t border-[#E5E7EB]">
        <button
          type="button"
          onClick={() => handleSelectPage('settings')}
          className="w-full flex items-center gap-3 px-2.5 py-2.5 rounded-xl bg-[#FAF9FE] border border-[#E5E7EB] hover:bg-[#F5F2FF] transition-colors text-left"
        >
          <div className="w-9 h-9 rounded-xl bg-[#F0EBFF] text-[#6C4AE2] flex items-center justify-center shrink-0">
            <ShieldCheck className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="text-xs font-semibold text-[#202938] truncate">Forensic Workspace</div>
            <div className="text-[11px] text-slate-500 truncate">Local SQLite · Models Ready</div>
          </div>
        </button>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#F7F6FC] text-slate-900">
      {/* Desktop White Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-64 shrink-0 bg-[#FFFFFF] border-r border-[#E5E7EB] p-5 sticky top-0 h-screen overflow-y-auto">
        {renderSidebarNav()}
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="lg:hidden fixed inset-0 z-50 flex">
          <div className="w-72 max-w-[85vw] bg-[#FFFFFF] border-r border-[#E5E7EB] p-5 h-full overflow-y-auto shadow-xl">
            <div className="flex justify-end mb-2">
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation menu"
                className="p-1.5 rounded-lg text-[#202938] hover:bg-[#F5F2FF] hover:text-[#6C4AE2] transition-colors"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            {renderSidebarNav()}
          </div>
          <div
            className="flex-1 bg-slate-950/40"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Clean Workspace Top Bar */}
        <header className="sticky top-0 z-20 bg-white/95 backdrop-blur border-b border-[#E8E5F5] px-4 sm:px-8 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 flex-1 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden p-2 rounded-lg text-slate-700 hover:bg-purple-50 hover:text-purple-700 shrink-0"
            >
              <Menu className="w-5 h-5" />
            </button>

            <form onSubmit={handleSearchForm} className="relative flex-1 max-w-md">
              <Search
                className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2"
                aria-hidden="true"
              />
              <input
                type="search"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Search investigations, files..."
                aria-label="Search past investigations"
                className="w-full pl-10 pr-4 py-2 text-sm rounded-full border border-[#E8E5F5] bg-[#FAF9FE] text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-purple-500 focus:bg-white transition-colors"
              />
            </form>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => handleSelectPage('new-analysis')}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs sm:text-sm font-semibold text-white bg-purple-700 rounded-xl hover:bg-purple-800 transition-colors whitespace-nowrap shrink-0"
            >
              <PlusCircle className="w-4 h-4" aria-hidden="true" />
              <span>Start Investigation</span>
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-8 max-w-[1320px] w-full mx-auto">{children}</main>

        <footer className="border-t border-[#E8E5F5] bg-white/70 px-4 sm:px-8 py-4">
          <div className="max-w-[1320px] mx-auto flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs text-slate-500">
            <span>
              REALITYCHECK AI · Automated model predictions &amp; forensic indicators only (never definitive proof).
            </span>
            <span>Local Forensic Workspace</span>
          </div>
        </footer>
      </div>
    </div>
  );
}
