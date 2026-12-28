/**
 * Multi-tab authentication coordination using Web Locks and BroadcastChannel.
 *
 * Security invariant: broadcast messages NEVER contain access tokens, refresh
 * tokens, cookies, passwords, or email addresses.
 */

export const AUTH_LOCK_NAME = "nexus_auth_refresh";
export const AUTH_CHANNEL_NAME = "nexus_auth_sync";

export type AuthSyncEvent =
  | { type: "logout"; tabId: string; timestamp: number }
  | { type: "login"; userId: string; tabId: string; timestamp: number }
  | { type: "account_switch"; userId: string; tabId: string; timestamp: number };

export interface LockManagerLike {
  request<T>(name: string, callback: () => Promise<T>): Promise<T>;
}

export interface BroadcastChannelLike {
  onmessage: ((event: MessageEvent<unknown>) => void) | null;
  postMessage(message: unknown): void;
  close(): void;
}

export interface AuthTabSyncOptions {
  locks?: LockManagerLike | null;
  createChannel?: (name: string) => BroadcastChannelLike | null;
  tabId?: string;
}

function defaultTabId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `tab-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function getDefaultLocks(): LockManagerLike | null {
  if (typeof navigator === "undefined") {
    return null;
  }
  const locks = (navigator as { locks?: LockManagerLike }).locks;
  if (locks && typeof locks.request === "function") {
    return locks;
  }
  return null;
}

function defaultCreateChannel(name: string): BroadcastChannelLike | null {
  if (typeof BroadcastChannel !== "function") {
    return null;
  }
  try {
    return new BroadcastChannel(name);
  } catch {
    return null;
  }
}

export function isValidAuthSyncEvent(raw: unknown): raw is AuthSyncEvent {
  if (!raw || typeof raw !== "object") {
    return false;
  }
  const candidate = raw as Record<string, unknown>;
  // Reject any unexpected token-bearing payload defensively.
  if (
    "access_token" in candidate ||
    "accessToken" in candidate ||
    "refresh_token" in candidate ||
    "refreshToken" in candidate ||
    "token" in candidate
  ) {
    return false;
  }
  if (typeof candidate.tabId !== "string" || candidate.tabId.length === 0) {
    return false;
  }
  if (typeof candidate.timestamp !== "number" || !Number.isFinite(candidate.timestamp)) {
    return false;
  }
  if (candidate.type === "logout") {
    return true;
  }
  if (
    (candidate.type === "login" || candidate.type === "account_switch") &&
    typeof candidate.userId === "string" &&
    candidate.userId.length > 0
  ) {
    return true;
  }
  return false;
}

export async function runWithAuthLock<T>(
  locks: LockManagerLike | null | undefined,
  callback: () => Promise<T>,
  lockName = AUTH_LOCK_NAME,
): Promise<T> {
  if (locks && typeof locks.request === "function") {
    return locks.request(lockName, callback);
  }
  return callback();
}

export function createAuthTabSync(options: AuthTabSyncOptions = {}) {
  const tabId = options.tabId ?? defaultTabId();
  const locks = options.locks === undefined ? getDefaultLocks() : options.locks;
  const createChannel = options.createChannel ?? defaultCreateChannel;
  const listeners = new Set<(event: AuthSyncEvent) => void>();

  let channel: BroadcastChannelLike | null = null;
  try {
    channel = createChannel(AUTH_CHANNEL_NAME);
  } catch {
    channel = null;
  }

  if (channel) {
    channel.onmessage = (messageEvent: MessageEvent<unknown>) => {
      if (!isValidAuthSyncEvent(messageEvent.data)) {
        return;
      }
      if (messageEvent.data.tabId === tabId) {
        return;
      }
      for (const listener of listeners) {
        listener(messageEvent.data);
      }
    };
  }

  function broadcast(
    payload:
      | { type: "logout" }
      | { type: "login"; userId: string }
      | { type: "account_switch"; userId: string },
  ): void {
    if (!channel) {
      return;
    }
    const event: AuthSyncEvent =
      payload.type === "logout"
        ? { type: "logout", tabId, timestamp: Date.now() }
        : { type: payload.type, userId: payload.userId, tabId, timestamp: Date.now() };
    try {
      channel.postMessage(event);
    } catch {
      // Ignore closed/restricted channel errors safely.
    }
  }

  function subscribe(listener: (event: AuthSyncEvent) => void): () => void {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }

  function withLock<T>(callback: () => Promise<T>): Promise<T> {
    return runWithAuthLock(locks, callback);
  }

  function close(): void {
    listeners.clear();
    if (channel) {
      try {
        channel.onmessage = null;
        channel.close();
      } catch {
        // Ignore close errors safely.
      }
      channel = null;
    }
  }

  return {
    tabId,
    hasWebLocks: locks !== null,
    hasBroadcastChannel: channel !== null,
    broadcast,
    subscribe,
    withLock,
    close,
  };
}

export type AuthTabSync = ReturnType<typeof createAuthTabSync>;
