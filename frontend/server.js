/**
 * Simple static file server for the FireSense Command Center frontend.
 */

const http = require("http");
const fs = require("fs");
const path = require("path");

const PORT = Number(process.env.PORT) || 3000;
const ROOT_DIR = path.resolve(__dirname);

const MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
};

const server = http.createServer((req, res) => {
    const cleanPath = (req.url || "/").split("?")[0];
    const requested = cleanPath === "/" ? "index.html" : cleanPath.replace(/^\/+/, "");
    const resolvedPath = path.resolve(ROOT_DIR, requested);

    // Block path traversal outside frontend directory
    if (!resolvedPath.startsWith(ROOT_DIR)) {
        res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("403 Forbidden");
        return;
    }

    const ext = path.extname(resolvedPath).toLowerCase();
    const contentType = MIME_TYPES[ext] || "application/octet-stream";

    fs.readFile(resolvedPath, (err, data) => {
        if (err) {
            res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
            res.end("404 Not Found");
            return;
        }
        res.writeHead(200, { "Content-Type": contentType });
        res.end(data);
    });
});

server.listen(PORT, () => {
    console.log("=".repeat(54));
    console.log("FireSense | Smart City Fire & Smoke Command Center");
    console.log(`Frontend server running at: http://localhost:${PORT}`);
    console.log("=".repeat(54));
});
