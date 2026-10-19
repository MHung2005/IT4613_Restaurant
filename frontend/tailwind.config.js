/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#FBFBFD",
        ink: "#1B2333",
        muted: "#5E6678",
        line: "#E3E6EC",
        azure: { DEFAULT: "#1F4E9C", soft: "#E8EEF8", deep: "#163A75" },
        gold: { DEFAULT: "#E3A612", soft: "#FCF3DC" },
        hit: { DEFAULT: "#1E8A5A", soft: "#E3F3EB" },
        warn: "#B4441C",
      },
      fontFamily: { sans: ['"Be Vietnam Pro"', "system-ui", "sans-serif"] },
    },
  },
  plugins: [],
};
