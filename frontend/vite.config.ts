import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// Built into frontend/dist, which FastAPI (main.py) serves at /.
// `npm run dev` proxies /api to a local uvicorn (see CLAUDE.md, "How to run").
export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
  test: { include: ["src/**/*.test.ts"] },
});
