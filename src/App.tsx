import { useEffect, useState } from 'react';
import { Layout } from './components/Layout';
import { AboutPage } from './pages/AboutPage';
import { DashboardPage } from './pages/DashboardPage';
import { DatasetManagementPage } from './pages/DatasetManagementPage';
import { ErrorAnalysisPage } from './pages/ErrorAnalysisPage';
import { ExperimentsPage } from './pages/ExperimentsPage';
import { ExplainabilityPage } from './pages/ExplainabilityPage';
import { ImageModelsPage } from './pages/ImageModelsPage';
import { ImageTextConsistencyPage } from './pages/ImageTextConsistencyPage';
import { MultimodalDetectionPage } from './pages/MultimodalDetectionPage';
import { ImageAnalysisPage } from './pages/NewAnalysisPage';
import { ReportsPage } from './pages/ReportsPage';
import { TextDetectionPage } from './pages/TextDetectionPage';
import { TextModelsPage } from './pages/TextModelsPage';
import type { PageId } from './types';

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('dashboard');
  const [isDark, setIsDark] = useState<boolean>(() => {
    if (typeof window !== 'undefined') {
      return localStorage.getItem('truthlens_theme') === 'dark';
    }
    return false;
  });

  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add('dark');
      localStorage.setItem('truthlens_theme', 'dark');
    } else {
      root.classList.remove('dark');
      localStorage.setItem('truthlens_theme', 'light');
    }
  }, [isDark]);

  const renderPage = () => {
    switch (activePage) {
      case 'dashboard':
        return <DashboardPage onNavigate={setActivePage} />;
      case 'detect-text':
        return <TextDetectionPage />;
      case 'analyze':
        return <ImageAnalysisPage onAnalysisComplete={() => {}} />;
      case 'detect-multimodal':
        return <MultimodalDetectionPage />;
      case 'dataset':
        return <DatasetManagementPage />;
      case 'models':
        return <ImageModelsPage />;
      case 'text-models':
        return <TextModelsPage />;
      case 'explainability':
        return <ExplainabilityPage />;
      case 'experiments':
        return <ExperimentsPage />;
      case 'error-analysis':
        return <ErrorAnalysisPage />;
      case 'reports':
        return <ReportsPage />;
      case 'about':
        return <AboutPage />;
      default:
        return <DashboardPage onNavigate={setActivePage} />;
    }
  };

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      isDark={isDark}
      onToggleTheme={() => setIsDark((prev) => !prev)}
    >
      {renderPage()}
    </Layout>
  );
}

