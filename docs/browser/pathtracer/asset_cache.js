// Browser-local IndexedDB cache and streaming URL fetcher for TinyPathTracer WebGPU.
// Use the upstream URL as the cache key across download mirrors
// so previous downloads remain usable even if the page moves.

const DB_NAME = 'tds-pathtracer-cache-v1';
const STORE_NAME = 'assets';

function openCacheDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function getCachedAsset(url) {
  try {
    const db = await openCacheDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(url);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

export async function putCachedAsset(url, arrayBuffer) {
  try {
    const db = await openCacheDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(arrayBuffer, url);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (e) {
    console.warn('[cache] Could not store asset in IndexedDB:', e);
  }
}

async function fetchWithProgress(fetchUrl, label, onProgress, signal) {
  const resp = await fetch(fetchUrl, { signal });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} ${resp.statusText} for ${fetchUrl}`);
  }
  const total = parseInt(resp.headers.get('content-length') || '0', 10);
  if (!resp.body || !resp.body.getReader) {
    const buf = await resp.arrayBuffer();
    if (onProgress) onProgress(label, `${(buf.byteLength / 1e6).toFixed(1)} MB`, 1);
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let got = 0;
  let lastUi = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.byteLength;
    const now = performance.now();
    if (onProgress && (now - lastUi > 60 || (total > 0 && got >= total))) {
      lastUi = now;
      if (total > 0) {
        const frac = Math.min(1, got / total);
        onProgress(label, `${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB (${Math.round(frac * 100)}%)`, frac);
      } else {
        onProgress(label, `${(got / 1e6).toFixed(1)} MB`, null);
      }
    }
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out.buffer;
}

export async function fetchCachedAsset(url, label, onProgress, signal, offline = false, mirrors = []) {
  const cached = await getCachedAsset(url);
  if (cached) return cached;
  if (offline && new URL(url, import.meta.url).origin !== location.origin) {
    throw new Error('This scene has not been cached yet.');
  }
  for (const source of [...mirrors, url]) {
    if (signal?.aborted) throw signal.reason;
    try {
      const data = await fetchWithProgress(source, label, onProgress, signal);
      await putCachedAsset(url, data);
      return data;
    } catch (error) {
      if (signal?.aborted || source === url) throw error;
    }
  }
}
