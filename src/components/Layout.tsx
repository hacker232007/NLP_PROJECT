import { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  Database,
  FileText,
  FlaskConical,
  GitMerge,
  Image as ImageIcon,
  Layers,
  Menu,
  Moon,
  ScanEye,
  ShieldAlert,
  Sun,
  Type,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type { HealthResponse, PageId } from '../types';

export interface NavItem {
  id: PageId;
  label: string;
  section: 'Primary Detection' | 'Models & XAI' | 'Research & Data';
  icon: React.ComponentType<{ className?: string }>;
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'dashboard', label: 'Dashboard', section: 'Primary Detection', icon: Activity },
  { id: 'detect-text', label: 'Text Detection', section: 'Primary Detection', icon: Type },
  { id: 'analyze', label: 'Image Detection', section: 'Primary Detection', icon: ScanEye },
  { id: 'detect-multimodal', label: 'Multimodal Detection', section: 'Primary Detection', icon: GitMerge },
  { id: 'consistency', label: 'Image-Text Consistency', section: 'Primary Detection', icon: ScanEye },
  { id: 'text-models', label: 'Text Models', section: 'Models & XAI', icon: BarChart3 },
  { id: 'models', label: 'CNN Image Models', section: 'Models & XAI', icon: ImageIcon },
  { id: 'explainability', label: 'Explainability', section: 'Models & XAI', icon: Layers },
  { id: 'dataset', label: 'Dataset Management', section: 'Research & Data', icon: Database },
  { id: 'experiments', label: 'Experiment Center', section: 'Research & Data', icon: FlaskConical },
  { id: 'error-analysis', label: 'Error Analysis', section: 'Research & Data', icon: ShieldAlert },
  { id: 'reports', label: 'Research Reports', section: 'Research & Data', icon: FileText },
  { id: 'about', label: 'About Project', section: 'Research & Data', icon: BookOpen },
];

export function Layout({
  activePage,
  onNavigate,
  isDark,
  onToggleTheme,
  children,
}: {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  isDark: boolean;
  onToggleTheme: () => void;
  children: React.ReactNode;
}) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const currentItem = NAV_ITEMS.find((i) => i.id === activePage) || NAV_ITEMS[0];

  useEffect(() => {
    let active = true;
    api
      .getHealth()
      .then((res) => {
        if (active) {
          setHealth(res);
          setHealthError(false);
        }
      })
      .catch(() => {
        if (active) setHealthError(true);
      });
    return () => {
      active = false;
    };
  }, [activePage]);

  const sections: Array<NavItem['section']> = ['Primary Detection', 'Models & XAI', 'Research & Data'];

  const renderNavContent = () => (
    <div className="flex flex-col h-full">
      <div className="px-5 h-16 flex items-center justify-between border-b border-slate-200 dark:border-slate-800 shrink-0">
        <button
          type="button"
          onClick={() => {
            onNavigate('dashboard');
            setMobileMenuOpen(false);
          }}
          className="font-display text-base font-bold tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap shrink-0 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 rounded"
        >
          TruthLens AI
        </button>
        <button
          type="button"
          onClick={() => setMobileMenuOpen(false)}
          className="lg:hidden p-2 rounded-md text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"
          aria-label="Close navigation menu"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-5 space-y-6" aria-label="Primary navigation">
        {sections.map((section) => (
          <div key={section}>
            <p className="px-3 mb-2 text-xs font-medium text-slate-500 dark:text-slate-400">
              {section}
            </p>
            <ul className="space-y-0.5">
              {NAV_ITEMS.filter((item) => item.section === section).map((item) => {
                const Icon = item.icon;
                const active = item.id === activePage;
                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      onClick={() => {
                        onNavigate(item.id);
                        setMobileMenuOpen(false);
                      }}
                      className={`w-full flex items-center gap-2.5 px-3 py-2 text-sm rounded-md transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                        active
                          ? 'bg-slate-900 text-white dark:bg-indigo-600 dark:text-white font-medium'
                          : 'text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800/70'
                      }`}
                    >
                      <Icon className="w-4 h-4 shrink-0" />
                      <span className="truncate">{item.label}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      <div className="p-4 border-t border-slate-200 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400">
        <p className="font-medium text-slate-700 dark:text-slate-300">Multimodal Verification</p>
        <p className="mt-0.5 leading-relaxed">NLP + CNN + Fusion Â· Probabilistic predictions, not absolute proof.</p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-white dark:bg-slate-900 border-r border-slate-200 dark:border-slate-800">
        {renderNavContent()}
      </aside>

      {mobileMenuOpen ? (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-950/60"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative w-64 max-w-full bg-white dark:bg-slate-900 border-r border-slate-200 dark:border-slate-800 z-10">
            {renderNavContent()}
          </aside>
        </div>
      ) : null}

      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 h-16 bg-white/95 dark:bg-slate-900/95 backdrop-blur border-b border-slate-200 dark:border-slate-800 px-4 sm:px-6 flex items-center justify-between gap-8 no-print">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200"
              aria-label="Open navigation menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-slate-500 dark:text-slate-400 hidden sm:inline whitespace-nowrap shrink-0">
                {currentItem.section}
              </span>
              <span className="text-slate-400 dark:text-slate-600 hidden sm:inline" aria-hidden="true">
                /
              </span>
              <h1 className="font-display font-semibold text-slate-900 dark:text-slate-100 truncate">
                {currentItem.label}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <span
              className="hidden md:inline-flex items-center gap-1.5 text-xs font-mono text-slate-600 dark:text-slate-400 whitespace-nowrap"
              title={
                health?.fastapi_connected
                  ? `FastAPI active at ${health.fastapi_url}`
                  : health?.note || 'Express gateway & SQLite active'
              }
            >
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  healthError
                    ? 'bg-rose-500'
                    : health?.fastapi_connected
                      ? 'bg-emerald-500'
                      : 'bg-amber-500'
                }`}
                aria-hidden="true"
              />
              {healthError
                ? 'API Offline'
                : health?.fastapi_connected
                  ? 'FastAPI Connected'
                  : 'SQLite Standby'}
            </span>
            <button
              type="button"
              onClick={onToggleTheme}
              className="p-2 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
              title={isDark ? 'Light theme' : 'Dark theme'}
            >
              {isDark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
            <button
              type="button"
              onClick={() => onNavigate('detect-multimodal')}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-md bg-indigo-600 text-white hover:bg-indigo-700 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              <GitMerge className="w-3.5 h-3.5 shrink-0" />
              <span className="hidden sm:inline">Multimodal Detection</span>
              <span className="sm:hidden">Multimodal</span>
            </button>
          </div>
        </header>

        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6 max-w-7xl w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}

