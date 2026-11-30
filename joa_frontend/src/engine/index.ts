/**
 * Entry point for the classic page scripts (translate/index.html, how/index.html):
 *   const sock = window.SignifyEngine.createLocalBridge({ video })   // instead of new WebSocket(url)
 */
import { LocalBridge, type LocalBridgeOptions } from './local-bridge';
import { LETTERS_ENABLED } from './config';

export interface SignifyEngineApi {
  createLocalBridge(opts?: LocalBridgeOptions): LocalBridge;
  lettersEnabled: boolean;
  /** Why the browser engine cannot run here, or null. */
  unsupportedReason(): string | null;
}

function unsupportedReason(): string | null {
  if (typeof WebAssembly !== 'object') return 'This browser has no WebAssembly support.';
  if (typeof Worker !== 'function' || typeof OffscreenCanvas !== 'function') return 'This browser is too old for on-device recognition (needs Web Workers and OffscreenCanvas).';
  if (typeof createImageBitmap !== 'function') return 'This browser cannot hand camera frames to a worker (createImageBitmap).';
  return null;
}

const api: SignifyEngineApi = {
  createLocalBridge: (opts) => new LocalBridge(opts),
  lettersEnabled: LETTERS_ENABLED,
  unsupportedReason,
};

(window as unknown as { SignifyEngine: SignifyEngineApi }).SignifyEngine = api;
window.dispatchEvent(new Event('signify-engine-ready'));
export default api;
