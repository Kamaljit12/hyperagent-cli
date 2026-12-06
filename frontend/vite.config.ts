import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/ide": {
        target: "http://localhost:8000",
        changeOrigin: true,
        ws: true,
        configure: (proxy) => {
          proxy.on("error", (err: NodeJS.ErrnoException) => {
            if (err.code === "ECONNRESET" || err.code === "ECONNABORTED" || err.code === "EPIPE") {
              return;
            }
            console.error("[vite] proxy error:", err.message);
          });
          proxy.on("proxyReqWs", (_proxyReq, _req, socket) => {
            socket.on("error", (err: NodeJS.ErrnoException) => {
              if (err.code === "ECONNRESET" || err.code === "ECONNABORTED" || err.code === "EPIPE") {
                return;
              }
              console.error("[vite] ws socket error:", err.message);
            });
          });
        },
      },
      "/config": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
      "/health": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
});
