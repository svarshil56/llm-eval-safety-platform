import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { UserModeProvider } from "@/hooks/useUserMode";
import { PublicLayout } from "@/layouts/PublicLayout";
import { WorkspaceLayout } from "@/layouts/WorkspaceLayout";
import { LandingPage } from "@/pages/LandingPage";
import { AboutPage } from "@/pages/AboutPage";
import { OverviewPage } from "@/pages/OverviewPage";
import { EvaluatePage } from "@/pages/EvaluatePage";
import { SafetyPage } from "@/pages/SafetyPage";
import { ComparePage } from "@/pages/ComparePage";
import { DatasetsPage } from "@/pages/DatasetsPage";
import { ExperimentsPage } from "@/pages/ExperimentsPage";
import { ReportsPage } from "@/pages/ReportsPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

function StagePlaceholder({ title }: { title: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-8 text-center shadow-card">
      <h2 className="text-lg font-semibold text-slate-900">{title}</h2>
      <p className="mt-1 text-sm text-slate-500">Scheduled for upcoming migration stage.</p>
    </div>
  );
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<PublicLayout />}>
        <Route path="/" element={<LandingPage />} />
        <Route path="/about" element={<AboutPage />} />
      </Route>

      <Route path="/app" element={<WorkspaceLayout />}>
        <Route index element={<Navigate to="/app/overview" replace />} />
        <Route path="overview" element={<OverviewPage />} />
        <Route path="evaluate" element={<EvaluatePage />} />
        <Route path="safety" element={<SafetyPage />} />
        <Route path="compare" element={<ComparePage />} />
        <Route path="datasets" element={<DatasetsPage />} />
        <Route path="experiments" element={<ExperimentsPage />} />
        <Route path="reports" element={<ReportsPage />} />
        <Route path="settings" element={<StagePlaceholder title="Settings" />} />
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
