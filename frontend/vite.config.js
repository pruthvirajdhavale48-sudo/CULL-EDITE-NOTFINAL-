import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Electron loads from a relative base in production.
export default defineConfig({
  plugins: [react()],
  base: "./",
  server: { port: 5173, strictPort: true },
  build: { outDir: "dist" },
});
