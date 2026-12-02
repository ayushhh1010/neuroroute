import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" so the same build works at a Space's root, under a sub-path, or served by FastAPI.
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
