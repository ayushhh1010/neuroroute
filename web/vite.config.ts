import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" so the same build works at a Space's root, under a sub-path, or served by FastAPI.
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  build: {
    // Never inline fonts as data: URLs. The server's CSP (default-src 'self') would block them.
    assetsInlineLimit: (file) => (/\.(woff2?|ttf|otf)$/.test(file) ? false : undefined),
  },
});
