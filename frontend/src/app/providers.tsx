"use client";

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { Theme } from "@astryxdesign/core/theme";
import { LayerProvider } from "@astryxdesign/core/Layer";
import { themes, defaultThemeSlug } from "@/astryx-themes";

type ColorMode = "light" | "dark";
const STORAGE_KEY = "vw-brain-color-mode";

const ColorModeContext = createContext<{ mode: ColorMode; toggleMode: () => void }>({
  mode: "light",
  toggleMode: () => {},
});

export const useColorMode = () => useContext(ColorModeContext);

export function Providers({ children }: { children: ReactNode }) {
  // Light is the app's original look; a saved choice wins once the page has loaded.
  const [mode, setMode] = useState<ColorMode>("light");

  useEffect(() => {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "light" || saved === "dark") setMode(saved);
  }, []);

  const toggleMode = useCallback(() => {
    setMode((current) => {
      const next = current === "light" ? "dark" : "light";
      window.localStorage.setItem(STORAGE_KEY, next);
      return next;
    });
  }, []);

  return (
    <ColorModeContext.Provider value={{ mode, toggleMode }}>
      <Theme theme={themes[defaultThemeSlug]} mode={mode}>
        <LayerProvider>{children}</LayerProvider>
      </Theme>
    </ColorModeContext.Provider>
  );
}
