function getStorage(): Storage | null {
  try {
    return typeof window !== "undefined" && window.localStorage ? window.localStorage : null;
  } catch {
    return null;
  }
}

export function storageGet(key: string): string | null {
  try {
    return getStorage()?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

export function storageSet(key: string, value: string): void {
  try {
    getStorage()?.setItem(key, value);
  } catch {
    // Ignore storage quota or private-mode restrictions.
  }
}

export function storageRemove(key: string): void {
  try {
    getStorage()?.removeItem(key);
  } catch {
    // Ignore private-mode restrictions.
  }
}
