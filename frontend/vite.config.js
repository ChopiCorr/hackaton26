import { defineConfig } from "vite";
export default defineConfig({
  publicDir: false,
  plugins: [
    {
      name: "health",
      configureServer(server) {
        server.middlewares.use("/healthz", (_request, response) =>
          response.end("ok"),
        );
      },
    },
  ],
  server: {
    fs: { allow: [".", "../docs/examples/minimal.bms.json"] },
    watch: { usePolling: true },
    proxy: {
      "/api": {
        target: process.env.BACKEND_URL || "http://localhost:8000",
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
