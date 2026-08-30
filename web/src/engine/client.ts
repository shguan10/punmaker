/**
 * Promise-shaped front end for the worker: one in-flight id per query, and a
 * status stream for the one-off load of the lexicon.
 */
import type { PunOptions, ReadyInfo, WireReport, WorkerRequest, WorkerResponse } from './protocol';

export type EngineStatus =
  | { phase: 'loading'; loaded: number; total: number }
  | { phase: 'ready'; info: ReadyInfo }
  | { phase: 'error'; message: string };

type Pending = { resolve: (r: WireReport) => void; reject: (e: Error) => void };

export class EngineClient {
  private readonly worker: Worker;
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;

  constructor(lexiconUrl: string, onStatus: (s: EngineStatus) => void) {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      switch (msg.type) {
        case 'progress': onStatus({ phase: 'loading', loaded: msg.loaded, total: msg.total }); break;
        case 'ready': onStatus({ phase: 'ready', info: msg.info }); break;
        case 'result': {
          this.pending.get(msg.id)?.resolve(msg.report);
          this.pending.delete(msg.id);
          break;
        }
        case 'failed': {
          if (msg.id === null) { onStatus({ phase: 'error', message: msg.message }); break; }
          this.pending.get(msg.id)?.reject(new Error(msg.message));
          this.pending.delete(msg.id);
          break;
        }
      }
    };
    this.worker.onerror = (ev) => onStatus({ phase: 'error', message: ev.message || 'worker failed' });
    this.send({ type: 'init', url: lexiconUrl });
  }

  query(text: string, opts: PunOptions): Promise<WireReport> {
    const id = this.nextId++;
    return new Promise<WireReport>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.send({ type: 'query', id, text, opts });
    });
  }

  dispose(): void {
    for (const p of this.pending.values()) p.reject(new Error('disposed'));
    this.pending.clear();
    this.worker.terminate();
  }

  private send(msg: WorkerRequest): void { this.worker.postMessage(msg); }
}
