import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { UserModeProvider } from "@/hooks/useUserMode";
import { PublicLayout } from "@/layouts/PublicLayout";
import { WorkspaceLayout } from "@/layouts/WorkspaceLayout";
import { LandingPage } from "@/pages/LandingPage";
import { AboutPage } from "@/pages/AboutPage";
import { DocsPage } from "@/pages/DocsPage";
import { OverviewPage } from "@/pages/OverviewPage";
import { PlaygroundPage } from "@/pages/PlaygroundPage";
import { EvaluatePage } from "@/pages/EvaluatePage";
import { JudgeReliabilityPage } from "@/pages/JudgeReliabilityPage";
import { SafetyPage } from "@/pages/SafetyPage";
import { ComparePage } from "@/pages/ComparePage";
import { DatasetsPage } from "@/pages/DatasetsPage";
import { ExperimentsPage } from "@/pages/ExperimentsPage";
import { ReportsPage } from "@/pages/ReportsPage";
import { SettingsPage } from "@/pages/SettingsPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<PublicLayout />}>
        <Route path="/" element={<LandingPage />} />
        <Route path="/about" element={<AboutPage />} />
        <Route path="/docs" element={<DocsPage />} />
      </Route>

      <Route path="/app" element={<WorkspaceLayout />}>
        <Route index element={<Navigate to="/app/overview" replace />} />
        <Route path="overview" element={<OverviewPage />} />
        <Route path="playground" element={<PlaygroundPage />} />
        <Route path="evaluate" element={<EvaluatePage />} />
        <Route path="judge-reliability" element={<JudgeReliabilityPage />} />
        <Route path="safety" element={<SafetyPage />} />
        <Route path="compare" element={<ComparePage />} />
        <Route path="datasets" element={<DatasetsPage />} />
        <Route path="experiments" element={<ExperimentsPage />} />
        <Route path="reports" element={<ReportsPage />} />
        <Route path="settings" element={<SettingsPage />} />
      </Route>

      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <UserModeProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </UserModeProvider>
    </QueryClientProvider>
  );
}
