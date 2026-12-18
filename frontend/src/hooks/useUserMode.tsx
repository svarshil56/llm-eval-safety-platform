import React, { createContext, useContext, useState } from "react";
import type { UserMode } from "@/types/api";

interface UserModeContextValue {
  mode: UserMode;
  isBeginner: boolean;
  isAdvanced: boolean;
  setMode: (mode: UserMode) => void;
  toggleMode: () => void;
}

const UserModeContext = createContext<UserModeContextValue | null>(null);

export function UserModeProvider({ children }: { children: React.ReactNode }) {
  // Beginner Mode is strictly the default; stores UI preference only (never secrets).
  const [mode, setMode] = useState<UserMode>("beginner");

  const toggleMode = () => {
    setMode((prev) => (prev === "beginner" ? "advanced" : "beginner"));
  };

  return (
    <UserModeContext.Provider
      value={{
        mode,
        isBeginner: mode === "beginner",
        isAdvanced: mode === "advanced",
        setMode,
        toggleMode,
      }}
    >
      {children}
    </UserModeContext.Provider>
  );
}

export function useUserMode(): UserModeContextValue {
  const ctx = useContext(UserModeContext);
  if (!ctx) {
    throw new Error("useUserMode must be used inside UserModeProvider");
  }
  return ctx;
}
