import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import react from "@vitejs/plugin-react";
import { type Plugin } from "vite";
import { defineConfig } from "vitest/config";

const DASHBOARD_CONFIG_SOURCE = resolve(__dirname, "../configs/dashboard.json");

function loadBrowserDashboardConfig(): string {
  const raw = JSON.parse(readFileSync(DASHBOARD_CONFIG_SOURCE, "utf-8")) as Record<string, unknown>;
  const { metrics: _pythonMetrics, ...browserConfig } = raw;
  return JSON.stringify(browserConfig);
}

function dashboardConfigPlugin(): Plugin {
  return {
    name: "autospire-dashboard-config",
    configureServer(server) {
      server.middlewares.use("/dashboard-config.json", (_req, res) => {
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.setHeader("Cache-Control", "no-store");
        res.end(loadBrowserDashboardConfig());
      });
    },
    generateBundle() {
      this.emitFile({
        type: "asset",
        fileName: "dashboard-config.json",
        source: loadBrowserDashboardConfig(),
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), dashboardConfigPlugin()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.AUTOSPIRE_DASHBOARD_API || "https://autospire-dashboard.syntaxhighlight.workers.dev",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: {
      output: {
        manualChunks: {
          echarts: ["echarts/core", "echarts/charts", "echarts/components", "echarts/renderers"],
        },
      },
    },
  },
  test: {
    environment: "happy-dom",
    include: ["tests/ui/**/*.test.{ts,tsx}"],
  },
});
