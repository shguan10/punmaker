import { createReadStream, existsSync, statSync, copyFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { defineConfig, type Plugin, type ResolvedConfig } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * The lexicon is a 13 MB build artifact that is gitignored and lives next to
 * the engine that reads it, so it is served from there rather than copied into
 * `public/`: one file on disk, no chance of a stale duplicate.
 */
const LEXICON = fileURLToPath(new URL('../packages/core/lexicon.bin', import.meta.url));
const MISSING = 'lexicon.bin has not been built — run `npm run data` at the repo root';

function lexicon(): Plugin {
  let config: ResolvedConfig;
  return {
    name: 'punmaker-lexicon',
    configResolved(c) { config = c; },
    configureServer(server) {
      server.middlewares.use('/lexicon.bin', (_req, res) => {
        if (!existsSync(LEXICON)) { res.statusCode = 503; res.end(MISSING); return; }
        res.setHeader('content-type', 'application/octet-stream');
        res.setHeader('content-length', String(statSync(LEXICON).size));
        createReadStream(LEXICON).pipe(res);
      });
    },
    closeBundle() {
      if (config.command !== 'build') return;
      if (!existsSync(LEXICON)) { this.warn(MISSING); return; }
      copyFileSync(LEXICON, join(config.build.outDir, 'lexicon.bin'));
    },
  };
}

export default defineConfig({
  plugins: [react(), lexicon()],
  build: { target: 'es2022' },
  worker: { format: 'es' },
});
