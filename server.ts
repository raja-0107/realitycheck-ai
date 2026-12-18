import dotenv from 'dotenv';
import express from 'express';
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ROOT_DIR = __dirname;
const BACKEND_DIR = path.join(ROOT_DIR, 'backend');
const PORT = Number(process.env.PORT || 3000);
const FASTAPI_HOST = '127.0.0.1';
const FASTAPI_PORT = Number(process.env.FASTAPI_PORT || 8001);

const ENV_PLACEHOLDERS = new Set([
  '',
  'MY_GROQ_API_KEY',
  'your_actual_groq_api_key',
  'your_groq_api_key',
  'MY_GEMINI_API_KEY',
  'your_actual_gemini_api_key',
  'your_gemini_api_key',
  'REPLACE_ME',
  'YOUR_API_KEY',
]);

function loadEnvFileNonDestructive(envFilePath: string): void {
  if (!fs.existsSync(envFilePath)) {
    return;
  }
  const content = fs.readFileSync(envFilePath, 'utf8').replace(/^\uFEFF/, '');
  const parsed = dotenv.parse(content);
  for (const [key, rawValue] of Object.entries(parsed)) {
    const existing = (process.env[key] || '').trim();
    const candidate = (rawValue || '').trim();
    if ((!existing || ENV_PLACEHOLDERS.has(existing)) && candidate && !ENV_PLACEHOLDERS.has(candidate)) {
      process.env[key] = candidate;
    } else if (!existing && candidate) {
      process.env[key] = candidate;
    }
  }
}

loadEnvFileNonDestructive(path.join(ROOT_DIR, '.env'));
loadEnvFileNonDestructive(path.join(ROOT_DIR, '.env.local'));
loadEnvFileNonDestructive(path.join(BACKEND_DIR, '.env'));
loadEnvFileNonDestructive(path.join(BACKEND_DIR, '.env.local'));

function resolvePythonExecutable(): string {
  const candidates = [
    path.join(ROOT_DIR, '.venv', 'bin', 'python'),
    path.join(ROOT_DIR, '.venv', 'Scripts', 'python.exe'),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return process.platform === 'win32' ? 'python' : 'python3';
}

let fastapiProcess: ChildProcess | null = null;
let isShuttingDown = false;

function startFastApiBackend(): void {
  if (isShuttingDown || fastapiProcess) {
    return;
  }

  const pythonBin = resolvePythonExecutable();
  const isWindows = process.platform === 'win32';
  const spawnOptions = {
    cwd: BACKEND_DIR,
    env: {
      ...process.env,
      PYTHONPATH: BACKEND_DIR,
      API_HOST: FASTAPI_HOST,
      API_PORT: String(FASTAPI_PORT),
      PYTHONUNBUFFERED: '1',
    },
    stdio: ['ignore', 'pipe', 'pipe'] as ['ignore', 'pipe', 'pipe'],
  };

  const child = spawn(
    pythonBin,
    ['-m', 'uvicorn', 'app.main:app', '--host', FASTAPI_HOST, '--port', String(FASTAPI_PORT)],
    {
      ...spawnOptions,
      windowsHide: isWindows,
    }
  );

  fastapiProcess = child;

  child.on('error', (err) => {
    console.error(`[fastapi] failed to start (${pythonBin}): ${err.message}`);
  });

  child.stdout?.on('data', (chunk: Buffer) => {
    const line = chunk.toString().trim();
    if (line) {
      console.log(`[fastapi] ${line}`);
    }
  });

  child.stderr?.on('data', (chunk: Buffer) => {
    const line = chunk.toString().trim();
    if (line) {
      console.error(`[fastapi] ${line}`);
    }
  });

  child.on('exit', (code) => {
    fastapiProcess = null;
    if (!isShuttingDown) {
      console.error(`[fastapi] exited unexpectedly (code=${String(code)}). Restarting in 2s...`);
      setTimeout(startFastApiBackend, 2000);
    }
  });
}

function stopFastApiBackend(): void {
  isShuttingDown = true;
  if (fastapiProcess && !fastapiProcess.killed) {
    if (process.platform === 'win32' && fastapiProcess.pid) {
      try {
        execFileSync('taskkill', ['/pid', String(fastapiProcess.pid), '/T', '/F'], {
          windowsHide: true,
          stdio: 'ignore',
        });
      } catch {
        fastapiProcess.kill();
      }
    } else {
      fastapiProcess.kill('SIGTERM');
    }
    fastapiProcess = null;
  }
}

process.on('SIGINT', () => {
  stopFastApiBackend();
  process.exit(0);
});

process.on('SIGTERM', () => {
  stopFastApiBackend();
  process.exit(0);
});

process.on('exit', stopFastApiBackend);

function createApiProxyMiddleware(): express.RequestHandler {
  return (req, res) => {
    const headers: http.OutgoingHttpHeaders = {
      ...req.headers,
      host: `${FASTAPI_HOST}:${FASTAPI_PORT}`,
    };

    const proxyReq = http.request(
      {
        hostname: FASTAPI_HOST,
        port: FASTAPI_PORT,
        path: req.originalUrl,
        method: req.method,
        headers,
      },
      (proxyRes) => {
        res.status(proxyRes.statusCode || 502);
        for (const [key, value] of Object.entries(proxyRes.headers)) {
          if (value !== undefined) {
            res.setHeader(key, value);
          }
        }
        proxyRes.pipe(res);
      }
    );

    proxyReq.on('error', () => {
      if (!res.headersSent) {
        res.status(503).json({
          detail: 'Forensic backend service is still initializing. Please retry in a few seconds.',
        });
      }
    });

    req.pipe(proxyReq);
  };
}

const ZIP_EXCLUDED_DIRS = new Set([
  'node_modules',
  'dist',
  '.venv',
  'venv',
  '.aistudio',
  '__pycache__',
  '.git',
  '.pytest_cache',
]);

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function collectCleanProjectFiles(dir: string, relBase = ''): Array<{ abs: string; rel: string }> {
  const results: Array<{ abs: string; rel: string }> = [];
  const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    const rel = relBase ? `${relBase}/${entry.name}` : entry.name;
    const abs = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (ZIP_EXCLUDED_DIRS.has(entry.name)) continue;
      if (rel === 'public/assets/aistudio' || rel === 'backend/tmp' || rel === 'backend/artifacts') continue;
      results.push(...collectCleanProjectFiles(abs, rel));
    } else if (entry.isFile()) {
      if (entry.name.startsWith('.env') && entry.name !== '.env.example') continue;
      if (/\.(db|sqlite3|pyc|zip)$/i.test(entry.name)) continue;
      if (rel.startsWith('reports/') && entry.name.toLowerCase().endsWith('.pdf')) continue;
      results.push({ abs, rel });
    }
  }
  return results;
}

function buildCleanSourceZip(): Buffer {
  const files = collectCleanProjectFiles(ROOT_DIR);
  const localChunks: Buffer[] = [];
  const centralChunks: Buffer[] = [];
  let offset = 0;

  for (const file of files) {
    const raw = fs.readFileSync(file.abs);
    const compressed = zlib.deflateRawSync(raw);
    const checksum = crc32(raw);
    const nameBuf = Buffer.from(`realitycheck-ai/${file.rel}`, 'utf8');

    const local = Buffer.alloc(30 + nameBuf.length);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(0x0800, 6);
    local.writeUInt16LE(8, 8);
    local.writeUInt16LE(0, 10);
    local.writeUInt16LE(0x5421, 12);
    local.writeUInt32LE(checksum, 14);
    local.writeUInt32LE(compressed.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    local.writeUInt16LE(0, 28);
    nameBuf.copy(local, 30);

    localChunks.push(local, compressed);

    const central = Buffer.alloc(46 + nameBuf.length);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(0x0800, 8);
    central.writeUInt16LE(8, 10);
    central.writeUInt16LE(0, 12);
    central.writeUInt16LE(0x5421, 14);
    central.writeUInt32LE(checksum, 16);
    central.writeUInt32LE(compressed.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt16LE(0, 30);
    central.writeUInt16LE(0, 32);
    central.writeUInt16LE(0, 34);
    central.writeUInt16LE(0, 36);
    central.writeUInt32LE(0, 38);
    central.writeUInt32LE(offset, 42);
    nameBuf.copy(central, 46);

    centralChunks.push(central);
    offset += local.length + compressed.length;
  }

  const centralDir = Buffer.concat(centralChunks);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(files.length, 8);
  eocd.writeUInt16LE(files.length, 10);
  eocd.writeUInt32LE(centralDir.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localChunks, centralDir, eocd]);
}

async function main(): Promise<void> {
  startFastApiBackend();

  const app = express();
  app.disable('x-powered-by');

  app.get('/download-source.zip', (_req, res) => {
    const zipBuffer = buildCleanSourceZip();
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', 'attachment; filename="realitycheck-ai-full.zip"');
    res.setHeader('Content-Length', String(zipBuffer.length));
    res.send(zipBuffer);
  });

  // Stream /api/* requests directly to FastAPI without buffering multipart uploads
  app.use('/api', createApiProxyMiddleware());

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.use((_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR !== 'true',
        watch: process.env.DISABLE_HMR === 'true' ? null : {},
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`REALITYCHECK AI server listening on http://localhost:${PORT}`);
  });
}

main().catch((err) => {
  console.error('[server] Fatal startup error:', err);
  stopFastApiBackend();
  process.exit(1);
});
