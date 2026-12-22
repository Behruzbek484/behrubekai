import express from 'express';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn, ChildProcess } from 'node:child_process';

const PORT = Number(process.env.PORT) || 3000;
const PYTHON_PORT = 8765;

let pythonProc: ChildProcess | null = null;
let bootstrapProc: ChildProcess | null = null;
let restartTimer: NodeJS.Timeout | null = null;
let isBootstrappingPython = false;
let isShuttingDown = false;
let pythonStartedAtMs = 0;
let pythonCrashCount = 0;
let pythonRestartHalted = false;
let lastPythonExitReason = '';
const MAX_PYTHON_RESTART_ATTEMPTS = 6;
const PYTHON_HEALTHY_UPTIME_MS = 30_000;

function pipeChildOutput(proc: ChildProcess) {
  proc.stdout?.on('data', (chunk) => {
    if (!isShuttingDown) process.stdout.write(chunk);
  });
  proc.stderr?.on('data', (chunk) => {
    if (!isShuttingDown) process.stderr.write(chunk);
  });
}

const IS_WINDOWS = process.platform === 'win32';

function getVenvPythonPath(): string {
  return IS_WINDOWS
    ? path.resolve(process.cwd(), '.venv', 'Scripts', 'python.exe')
    : path.resolve(process.cwd(), '.venv', 'bin', 'python');
}

function getVenvUvicornPath(): string {
  return IS_WINDOWS
    ? path.resolve(process.cwd(), '.venv', 'Scripts', 'uvicorn.exe')
    : path.resolve(process.cwd(), '.venv', 'bin', 'uvicorn');
}

function resolveLaunchPythonBin(): string {
  const customPy = (process.env.PYTHON_BIN || '').trim();
  if (customPy) return customPy;
  const venvPy = getVenvPythonPath();
  if (fs.existsSync(venvPy)) return venvPy;
  return IS_WINDOWS ? 'python' : 'python3';
}

function checkPortListening(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.get(
      { hostname: '127.0.0.1', port, path: '/api/status', timeout: 600 },
      (res) => {
        res.resume();
        resolve(true);
      }
    );
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

function startPythonBackendProcess() {
  if (isShuttingDown || pythonProc) {
    return;
  }
  if (restartTimer) {
    clearTimeout(restartTimer);
    restartTimer = null;
  }

  const pyBin = resolveLaunchPythonBin();
  const appPy = path.resolve(process.cwd(), 'backend', 'app.py');

  console.log(`[Server] Python Qwen3.5-2B Backend ishga tushirilmoqda (${pyBin}, 127.0.0.1:8765)...`);
  pythonStartedAtMs = Date.now();
  pythonRestartHalted = false;
  pythonProc = spawn(pyBin, [appPy], {
    cwd: process.cwd(),
    detached: !IS_WINDOWS,
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      PYTHONUNBUFFERED: '1',
      OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || '3',
      OPENBLAS_NUM_THREADS: process.env.OPENBLAS_NUM_THREADS || '3',
      GOMP_SPINCOUNT: '0',
      OMP_WAIT_POLICY: 'PASSIVE',
    },
  });
  pipeChildOutput(pythonProc);

  pythonProc.on('error', (err) => {
    console.error(`[Server] Python backend jarayonini ishga tushirishda xatolik: ${err.message}`);
  });

  pythonProc.on('exit', (code, signal) => {
    pythonProc = null;
    if (isShuttingDown) return;
    const uptimeMs = Date.now() - pythonStartedAtMs;
    if (uptimeMs >= PYTHON_HEALTHY_UPTIME_MS) {
      pythonCrashCount = 0;
    }
    pythonCrashCount += 1;
    lastPythonExitReason = `code=${code}, signal=${signal}`;
    if (pythonCrashCount > MAX_PYTHON_RESTART_ATTEMPTS) {
      pythonRestartHalted = true;
      console.error(
        `[Server] Python backend ketma-ket ${MAX_PYTHON_RESTART_ATTEMPTS} marta to'xtadi (${lastPythonExitReason}). Cheksiz qayta ishga tushirish to'xtatildi.`
      );
      return;
    }
    const backoffMs = Math.min(30_000, 2000 * Math.pow(2, pythonCrashCount - 1));
    console.warn(
      `[Server] Python backend to'xtadi (${lastPythonExitReason}, urinish ${pythonCrashCount}/${MAX_PYTHON_RESTART_ATTEMPTS}). ${Math.round(backoffMs / 1000)}s dan keyin qayta yoqiladi...`
    );
    restartTimer = setTimeout(() => {
      restartTimer = null;
      ensurePythonVenvAndStartBackend();
    }, backoffMs);
  });
}

function hasInstalledLlamaCpp(): boolean {
  const candidates: string[] = [];
  if (IS_WINDOWS) {
    candidates.push(path.resolve(process.cwd(), '.venv', 'Lib', 'site-packages'));
  } else {
    const venvLibDir = path.resolve(process.cwd(), '.venv', 'lib');
    if (fs.existsSync(venvLibDir)) {
      try {
        const pyDirs = fs.readdirSync(venvLibDir).filter((d) => d.startsWith('python'));
        for (const pyDir of pyDirs) {
          candidates.push(path.join(venvLibDir, pyDir, 'site-packages'));
        }
      } catch {
        // ignore
      }
    }
  }
  for (const sitePkg of candidates) {
    if (
      fs.existsSync(path.join(sitePkg, 'llama_cpp')) &&
      fs.existsSync(path.join(sitePkg, 'fastapi')) &&
      fs.existsSync(path.join(sitePkg, 'sklearn'))
    ) {
      return true;
    }
  }
  return false;
}

function ensurePythonVenvAndStartBackend() {
  if (isShuttingDown || pythonProc || isBootstrappingPython) {
    return;
  }

  if ((process.env.SKIP_PYTHON_SPAWN || '').trim() === '1') {
    console.log('[Server] SKIP_PYTHON_SPAWN=1: tashqi Python backend (127.0.0.1:8765) kutilmoqda.');
    return;
  }

  const venvPython = getVenvPythonPath();
  const venvUvicorn = getVenvUvicornPath();

  if (fs.existsSync(venvPython) && fs.existsSync(venvUvicorn) && hasInstalledLlamaCpp()) {
    startPythonBackendProcess();
    return;
  }

  // Agar Windows/lokal muhitda tashqi backend allaqachon 8765 portda ishlayotgan bo'lsa, qayta bootstrap qilmaymiz
  void checkPortListening(PYTHON_PORT).then((alreadyUp) => {
    if (alreadyUp || isShuttingDown || pythonProc || isBootstrappingPython) {
      if (alreadyUp) {
        console.log('[Server] 127.0.0.1:8765 da faol Python backend aniqlandi.');
      }
      return;
    }

    if (IS_WINDOWS) {
      // Windows'da mavjud tizim Python'i yoki .venv orqali to'g'ridan-to'g'ri ishga tushiramiz;
      // .venv yo'q bo'lsa cmd orqali yaratib paketlarni o'rnatamiz
      if (!fs.existsSync(venvPython)) {
        isBootstrappingPython = true;
        console.log('[Server] Windows .venv fonda tayyorlanmoqda (Port 3000 bloklanmaydi)...');
        const winBootstrap = [
          'python -m venv .venv',
          '.venv\\Scripts\\python.exe -m pip install -q --prefer-binary fastapi uvicorn pydantic psutil scikit-learn numpy',
          '(.venv\\Scripts\\python.exe -m pip install -q --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python || .venv\\Scripts\\python.exe -m pip install -q --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python)',
        ].join(' && ');
        bootstrapProc = spawn('cmd.exe', ['/d', '/s', '/c', winBootstrap], {
          cwd: process.cwd(),
          windowsHide: true,
          stdio: ['ignore', 'pipe', 'pipe'],
        });
        pipeChildOutput(bootstrapProc);
        bootstrapProc.on('exit', (code) => {
          bootstrapProc = null;
          isBootstrappingPython = false;
          if (code === 0) {
            console.log('[Server] Windows .venv muvaffaqiyatli tayyorlandi!');
            startPythonBackendProcess();
          } else {
            console.warn(`[Server] Windows .venv tayyorlash (code=${code}) — tizim Python bilan uriniladi...`);
            startPythonBackendProcess();
          }
        });
        return;
      }
      startPythonBackendProcess();
      return;
    }

    isBootstrappingPython = true;
    console.log('[Server] .venv fonda tayyorlanmoqda (Port 3000 bloklanmaydi)...');

    const bootstrapCmd = [
      'set -e',
      'if [ ! -x .venv/bin/python3 ]; then python3 -m venv --without-pip .venv; fi',
      'if [ ! -x .venv/bin/pip ]; then curl -sS https://bootstrap.pypa.io/get-pip.py | .venv/bin/python3 - --no-cache-dir; fi',
      '.venv/bin/pip install --no-cache-dir -q --prefer-binary fastapi uvicorn pydantic psutil scikit-learn numpy',
      '(.venv/bin/pip install --no-cache-dir -q --prefer-binary pillow rapidocr-onnxruntime || true)',
      '(.venv/bin/pip install --no-cache-dir -q --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python || .venv/bin/pip install --no-cache-dir -q --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python)',
    ].join(' && ');

    bootstrapProc = spawn('bash', ['-c', bootstrapCmd], {
      cwd: process.cwd(),
      detached: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    pipeChildOutput(bootstrapProc);

    bootstrapProc.on('exit', (code) => {
      bootstrapProc = null;
      isBootstrappingPython = false;
      if (code === 0) {
        console.log('[Server] .venv muvaffaqiyatli tayyorlandi!');
        startPythonBackendProcess();
      } else {
        console.error(`[Server] .venv tayyorlashda xatolik (code=${code}). 5s dan so'ng qayta uriniladi...`);
        if (!isShuttingDown) {
          restartTimer = setTimeout(() => {
            restartTimer = null;
            ensurePythonVenvAndStartBackend();
          }, 5000);
        }
      }
    });
  });
}

let activeHttpServer: http.Server | null = null;

function killProcGroupImmediate(proc: ChildProcess | null, sig: NodeJS.Signals = 'SIGKILL') {
  if (!proc) return;
  try {
    proc.stdout?.destroy();
    proc.stderr?.destroy();
  } catch {
    // ignore
  }
  if (proc.pid) {
    if (IS_WINDOWS) {
      try {
        spawn('taskkill', ['/F', '/T', '/PID', String(proc.pid)], {
          stdio: 'ignore',
          windowsHide: true,
        });
      } catch {
        // ignore
      }
    } else {
      try {
        process.kill(-proc.pid, sig);
      } catch {
        // ignore
      }
    }
  }
  try {
    proc.kill(sig);
  } catch {
    // ignore
  }
}

function killProcWithTimeout(proc: ChildProcess | null, timeoutMs = 300): Promise<void> {
  if (!proc) return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    proc.once('exit', done);
    killProcGroupImmediate(proc, 'SIGTERM');
    setTimeout(() => {
      if (!settled) {
        killProcGroupImmediate(proc, 'SIGKILL');
        done();
      }
    }, timeoutMs);
  });
}

async function gracefulShutdown(signalName: string) {
  if (isShuttingDown) return;
  isShuttingDown = true;

  if (restartTimer) {
    clearTimeout(restartTimer);
    restartTimer = null;
  }

  const bProc = bootstrapProc;
  const pProc = pythonProc;
  bootstrapProc = null;
  pythonProc = null;

  const closeHttp = activeHttpServer
    ? new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 300);
        try {
          (activeHttpServer as any).closeAllConnections?.();
        } catch {
          // ignore
        }
        activeHttpServer!.close(() => {
          clearTimeout(timer);
          resolve();
        });
      })
    : Promise.resolve();

  await Promise.all([
    closeHttp,
    killProcWithTimeout(bProc, 250),
    killProcWithTimeout(pProc, 300),
  ]);

  if (signalName) {
    process.exit(0);
  }
}

process.on('SIGTERM', () => {
  void gracefulShutdown('SIGTERM');
});

process.on('SIGINT', () => {
  void gracefulShutdown('SIGINT');
});

process.on('SIGHUP', () => {
  void gracefulShutdown('SIGHUP');
});

process.on('exit', () => {
  killProcGroupImmediate(bootstrapProc, 'SIGKILL');
  killProcGroupImmediate(pythonProc, 'SIGKILL');
});

async function startServer() {
  const app = express();

  app.get('/favicon.ico', (_req, res) => {
    res.status(204).end();
  });

  // Baseline security headers (never set X-Frame-Options because preview runs inside an iframe)
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
    next();
  });

  // Same-origin CSRF & sandboxed-iframe Origin guard for mutating /api/* routes
  const ALLOWED_LOCAL_ORIGIN_HOSTS = new Set([
    'localhost:3000',
    '127.0.0.1:3000',
    'localhost:5173',
    '127.0.0.1:5173',
  ]);
  const isAllowedMutationOrigin = (req: express.Request): boolean => {
    const method = (req.method || 'GET').toUpperCase();
    if (method === 'GET' || method === 'HEAD' || method === 'OPTIONS') {
      return true;
    }
    const rawOrigin = String(req.headers.origin || '').trim();
    if (!rawOrigin) {
      // Non-browser clients / same-origin requests without Origin header
      return true;
    }
    if (rawOrigin === 'null') {
      // Sandboxed preview iframes have opaque origin "null" and must never call /api/*
      return false;
    }
    let originHost = '';
    try {
      originHost = new URL(rawOrigin).host.toLowerCase();
    } catch {
      return false;
    }
    if (ALLOWED_LOCAL_ORIGIN_HOSTS.has(originHost)) {
      return true;
    }
    const reqHost = String(req.headers.host || '').split(',')[0].trim().toLowerCase();
    const fwdHost = String(req.headers['x-forwarded-host'] || '').split(',')[0].trim().toLowerCase();
    return Boolean((reqHost && originHost === reqHost) || (fwdHost && originHost === fwdHost));
  };

  // Proxy all /api/* requests directly to Python FastAPI + Qwen3.5-2B backend on 127.0.0.1:8765
  app.use('/api', (req, res) => {
    if (!isAllowedMutationOrigin(req)) {
      res.status(403).json({
        ok: false,
        error: "Ruxsat etilmagan manba (Origin) bloklandi.",
      });
      return;
    }

    req.socket?.setNoDelay(true);
    res.socket?.setNoDelay(true);
    req.setTimeout?.(0);
    res.setTimeout?.(0);

    const isBodylessMethod = req.method === 'GET' || req.method === 'HEAD';
    const isUploadRoute = req.originalUrl.startsWith('/api/projects/upload');
    const isOcrOrImageChatRoute =
      req.originalUrl.startsWith('/api/ocr/') ||
      (req.originalUrl.startsWith('/api/chat/stream') &&
        !req.originalUrl.startsWith('/api/chat/stream/status'));
    const MAX_API_BODY_BYTES = isUploadRoute
      ? 16 * 1024 * 1024
      : isOcrOrImageChatRoute
        ? 12 * 1024 * 1024
        : 4 * 1024 * 1024;
    const isStreamRoute =
      req.originalUrl.startsWith('/api/chat/stream') &&
      !req.originalUrl.startsWith('/api/chat/stream/status');
    const isTerminalOrProjectsRoute =
      req.originalUrl.startsWith('/api/terminal/exec') ||
      req.originalUrl.startsWith('/api/projects');
    const streamReqId = isStreamRoute
      ? (String(req.headers['x-stream-request-id'] || '').trim() ||
        `proxy-stream-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`)
      : '';
    const MAX_RETRY_BODY_BYTES = isTerminalOrProjectsRoute ? 2 * 1024 * 1024 : 256 * 1024;
    const declaredLenHeader = Number(req.headers['content-length'] || 0);
    if (!isBodylessMethod && Number.isFinite(declaredLenHeader) && declaredLenHeader > MAX_API_BODY_BYTES) {
      res.status(413).json({
        ok: false,
        error: `So'rov hajmi ruxsat etilgan limitdan (${Math.round(MAX_API_BODY_BYTES / (1024 * 1024))} MB) oshdi.`,
      });
      return;
    }
    let clientClosed = false;
    let activeProxyReq: http.ClientRequest | null = null;
    let activeProxyRes: http.IncomingMessage | null = null;
    let sseHeartbeatTimer: NodeJS.Timeout | null = null;

    const clearSseHeartbeat = () => {
      if (sseHeartbeatTimer) {
        clearInterval(sseHeartbeatTimer);
        sseHeartbeatTimer = null;
      }
    };

    // Vaqtinchalik tarmoq uzilishida (Network Error / proxy timeout / chat almashtirish)
    // backend LLM generatsiyasini o'ldirmaymiz — faqat HTTP obunachini yopamiz,
    // client `/api/chat/stream/resume` orqali darhol qayta ulanadi.
    // Haqiqiy to'xtatish faqat foydalanuvchi Stop tugmasini bosganda (`/api/chat/stop`) bajariladi.
    const handleClientDisconnect = () => {
      clientClosed = true;
      clearSseHeartbeat();
      if (activeProxyRes && !activeProxyRes.destroyed) {
        activeProxyRes.destroy();
      }
      if (!res.writableFinished && activeProxyReq && !activeProxyReq.destroyed) {
        activeProxyReq.destroy();
      }
    };

    req.on('aborted', handleClientDisconnect);
    res.on('close', handleClientDisconnect);

    const forwardRequest = (attempt: number, bufferedBody?: Buffer, prefixChunks?: Buffer[]) => {
      if (clientClosed) return;

      const canRetry = isBodylessMethod || bufferedBody !== undefined;
      const proxyHeaders: http.OutgoingHttpHeaders = {
        ...req.headers,
        host: `127.0.0.1:${PYTHON_PORT}`,
      };
      if (isStreamRoute && streamReqId) {
        proxyHeaders['x-stream-request-id'] = streamReqId;
      }
      if (bufferedBody !== undefined) {
        proxyHeaders['content-length'] = String(bufferedBody.length);
        delete proxyHeaders['transfer-encoding'];
      }

      const options: http.RequestOptions = {
        hostname: '127.0.0.1',
        port: PYTHON_PORT,
        path: req.originalUrl,
        method: req.method,
        headers: proxyHeaders,
      };

      const proxyReq = http.request(options, (proxyRes) => {
        activeProxyRes = proxyRes;
        if (clientClosed || res.writableEnded || res.headersSent) {
          proxyRes.resume();
          return;
        }
        if (
          isTerminalOrProjectsRoute &&
          proxyRes.statusCode === 429 &&
          canRetry &&
          attempt < 3 &&
          !res.headersSent &&
          !clientClosed
        ) {
          proxyRes.resume();
          const retryHdrSec = Number(proxyRes.headers['retry-after'] || 0);
          const delayMs = Math.min(
            1600,
            Math.max(250, retryHdrSec > 0 ? retryHdrSec * 1000 : 300 * (attempt + 1))
          );
          setTimeout(() => forwardRequest(attempt + 1, bufferedBody), delayMs);
          return;
        }
        const headers: Record<string, string | string[] | undefined> = {
          ...proxyRes.headers,
          'x-content-type-options': 'nosniff',
          'referrer-policy': 'no-referrer',
        };
        if (isStreamRoute) {
          headers['cache-control'] = 'no-cache, no-transform';
          headers['x-accel-buffering'] = 'no';
          headers['connection'] = 'keep-alive';
        }

        if (clientClosed || res.writableEnded || res.headersSent) {
          proxyRes.resume();
          return;
        }
        res.writeHead(proxyRes.statusCode || 200, headers);
        if (typeof (res as any).flushHeaders === 'function') {
          (res as any).flushHeaders();
        }

        let lastUpstreamWriteAt = Date.now();
        let lastChunkEndedCleanly = true;
        if (isStreamRoute) {
          clearSseHeartbeat();
          sseHeartbeatTimer = setInterval(() => {
            if (clientClosed || res.writableEnded || !res.headersSent) {
              clearSseHeartbeat();
              return;
            }
            if (!lastChunkEndedCleanly) return;
            if (Date.now() - lastUpstreamWriteAt < 7000) return;
            try {
              res.write(': keepalive\n\n');
              if (typeof (res as any).flush === 'function') {
                (res as any).flush();
              }
              lastUpstreamWriteAt = Date.now();
            } catch {
              clearSseHeartbeat();
            }
          }, 3500);
        }

        proxyRes.on('data', (chunk) => {
          if (clientClosed || res.writableEnded) return;
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          lastUpstreamWriteAt = Date.now();
          if (buf.length >= 2) {
            const b1 = buf[buf.length - 1];
            const b2 = buf[buf.length - 2];
            lastChunkEndedCleanly =
              (b2 === 10 && b1 === 10) ||
              (buf.length >= 4 &&
                buf[buf.length - 4] === 13 &&
                buf[buf.length - 3] === 10 &&
                b2 === 13 &&
                b1 === 10);
          } else {
            lastChunkEndedCleanly = false;
          }
          res.write(buf);
          if (typeof (res as any).flush === 'function') {
            (res as any).flush();
          }
        });

        proxyRes.on('error', () => {
          clearSseHeartbeat();
          if (!res.writableEnded) {
            res.end();
          }
        });

        proxyRes.on('end', () => {
          clearSseHeartbeat();
          if (!res.writableEnded) {
            res.end();
          }
        });
      });

      activeProxyReq = proxyReq;
      proxyReq.setTimeout(0);

      proxyReq.on('error', (err: NodeJS.ErrnoException) => {
        clearSseHeartbeat();
        if (clientClosed) return;
        const maxRetries = isBootstrappingPython ? 4 : 12;
        if (err.code === 'ECONNREFUSED' && canRetry && attempt < maxRetries && !res.headersSent) {
          setTimeout(() => forwardRequest(attempt + 1, bufferedBody), 350);
          return;
        }
        if (res.headersSent) {
          if (!res.writableEnded) res.end();
          return;
        }
        if (isStreamRoute) {
          res.writeHead(200, {
            'Content-Type': 'text/event-stream; charset=utf-8',
            'Cache-Control': 'no-cache, no-transform',
          });
          const streamMsg = pythonRestartHalted
            ? `Python backend ketma-ket xatolik tufayli to'xtatildi (${lastPythonExitReason || "noma'lum"}). Server loglarini tekshiring.`
            : "⏳ Qwen3.5-2B modeli ishga tushmoqda, iltimos bir necha soniyadan so'ng qayta yozing...";
          res.write(
            `data: ${JSON.stringify({
              type: 'token',
              text: streamMsg,
            })}\n\n`
          );
          res.write(`data: ${JSON.stringify({ type: 'done', finish_reason: pythonRestartHalted ? 'error' : 'loading' })}\n\n`);
          res.end();
          return;
        }
        if (isBodylessMethod) {
          res.status(200).json({
            ok: false,
            status: pythonRestartHalted ? 'error' : 'loading',
            bootstrapping: !pythonRestartHalted,
            error: pythonRestartHalted
              ? `Python backend ketma-ket xatolik sabab to'xtatildi (${lastPythonExitReason || "noma'lum"}).`
              : undefined,
            model_name: 'Qwen/Qwen3.5-2B (GGUF Q5_K_M)',
            sessions: [],
            projects: [],
            messages: [],
          });
          return;
        }
        res.status(200).json({
          ok: false,
          status: pythonRestartHalted ? 'error' : 'loading',
          bootstrapping: !pythonRestartHalted,
          error: pythonRestartHalted
            ? `Python backend to'xtatildi (${lastPythonExitReason || "noma'lum"}).`
            : `Backend ishga tushmoqda: ${err.message}`,
        });
      });

      if (isBodylessMethod) {
        proxyReq.end();
      } else if (bufferedBody !== undefined) {
        proxyReq.end(bufferedBody);
      } else {
        let streamedBytes = 0;
        if (prefixChunks && prefixChunks.length > 0) {
          for (const ch of prefixChunks) {
            streamedBytes += ch.length;
            proxyReq.write(ch);
          }
        }
        req.on('data', (chunk: Buffer) => {
          streamedBytes += Buffer.isBuffer(chunk) ? chunk.length : Buffer.byteLength(String(chunk));
          if (streamedBytes > MAX_API_BODY_BYTES) {
            req.unpipe(proxyReq);
            proxyReq.destroy();
            if (!res.headersSent) {
              res.status(413).json({
                ok: false,
                error: `So'rov hajmi ruxsat etilgan limitdan (${Math.round(MAX_API_BODY_BYTES / (1024 * 1024))} MB) oshdi.`,
              });
            }
          }
        });
        req.pipe(proxyReq);
      }
    };

    const declaredLen = Number(req.headers['content-length'] || 0);
    if (isBodylessMethod || (declaredLen > 0 && declaredLen > MAX_RETRY_BODY_BYTES)) {
      forwardRequest(0);
      return;
    }

    // Buffer small JSON/form payloads (including /api/chat/stream <= 256KB) so POST/PUT/DELETE can retry on transient ECONNREFUSED
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    let overflowed = false;

    const onData = (chunk: Buffer) => {
      if (overflowed) return;
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      chunks.push(buf);
      totalBytes += buf.length;
      if (totalBytes > MAX_RETRY_BODY_BYTES) {
        overflowed = true;
        req.pause();
        req.off('data', onData);
        req.off('end', onEnd);
        forwardRequest(0, undefined, chunks);
        req.resume();
        return;
      }
    };

    const onEnd = () => {
      if (overflowed || clientClosed) return;
      forwardRequest(0, Buffer.concat(chunks));
    };

    req.on('data', onData);
    req.on('end', onEnd);
  });

  const distDir = path.resolve(process.cwd(), 'dist');
  const distIndex = path.join(distDir, 'index.html');
  const useProdStatic = process.env.NODE_ENV === 'production' && fs.existsSync(distIndex);

  if (useProdStatic) {
    app.use(express.static(distDir, { index: false }));
    app.use('*', (_req, res) => {
      res.sendFile(distIndex);
    });
  } else {
    // Vite development middleware for the React frontend
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'custom',
    });

    app.use(vite.middlewares);

    app.use('*', async (req, res, next) => {
      const url = req.originalUrl;
      try {
        let template = fs.readFileSync(path.resolve(process.cwd(), 'index.html'), 'utf-8');
        template = await vite.transformIndexHtml(url, template);
        res.status(200).set({ 'Content-Type': 'text/html' }).end(template);
      } catch (e) {
        vite.ssrFixStacktrace(e as Error);
        next(e);
      }
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`[Server] Web App running at http://localhost:${PORT}`);
    // Port 3000 ochilgandan so'ng Python backendni asinxron tarzda ishga tushiramiz
    ensurePythonVenvAndStartBackend();
  });
  activeHttpServer = server;
  server.requestTimeout = 0;
  server.headersTimeout = 0;
}

startServer();
