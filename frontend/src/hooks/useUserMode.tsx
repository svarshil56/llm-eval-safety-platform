import React, { createContext, useContext, useState } from "react";
import type { UserMode } from "@/types/api";

const STORAGE_KEY = "ai_eval_studio_user_mode";

interface UserModeContextValue {
  mode: UserMode;
  isBeginner: boolean;
  isAdvanced: boolean;
  setMode: (mode: UserMode) => void;
  toggleMode: () => void;
}

const UserModeContext = createContext<UserModeContextValue | null>(null);

function loadPersistedMode(): UserMode {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === "advanced" || raw === "beginner") return raw;
  } catch {
    // Ignore storage unavailability
  }
  return "beginner";
}

export function UserModeProvider({ children }: { children: React.ReactNode }) {
  // Stores only non-secret UI display mode preference ("beginner" | "advanced").
  const [mode, setModeState] = useState<UserMode>(loadPersistedMode);

  const setMode = (next: UserMode) => {
    setModeState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore storage write errors
    }
  };

  const toggleMode = () => {
    setMode(mode === "beginner" ? "advanced" : "beginner");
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
