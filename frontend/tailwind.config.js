/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "Plus Jakarta Sans",
          "Inter",
          "-apple-system",
          "BlinkMacSystemFont",
          "Segoe UI",
          "sans-serif",
        ],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        surface: {
          DEFAULT: "#FFFFFF",
          subtle: "#FAFAFA",
          muted: "#F4F4F5",
        },
        ink: {
          DEFAULT: "#09090B",
          muted: "#52525B",
          subtle: "#71717A",
        },
        accent: {
          DEFAULT: "#18181B",
          teal: "#0D9488",
        },
      },
      boxShadow: {
        card: "0 1px 2px rgba(9, 9, 11, 0.04)",
        elevated: "0 12px 32px -8px rgba(9, 9, 11, 0.08), 0 2px 6px -1px rgba(9, 9, 11, 0.04)",
      },
      keyframes: {
        pageEnter: {
          "0%": { opacity: "0", transform: "translateY(8px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        shimmer: {
          "0%": { backgroundPosition: "-400px 0" },
          "100%": { backgroundPosition: "400px 0" },
        },
        progressSlide: {
          "0%": { transform: "translateX(-100%)" },
          "100%": { transform: "translateX(220%)" },
        },
      },
      animation: {
        "page-enter": "pageEnter 320ms cubic-bezier(0.22, 1, 0.36, 1) forwards",
        shimmer: "shimmer 1.5s infinite linear",
        "progress-slide": "progressSlide 1.1s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
