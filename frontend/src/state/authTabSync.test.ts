import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  createAuthTabSync,
  isValidAuthSyncEvent,
  runWithAuthLock,
  type AuthSyncEvent,
  type BroadcastChannelLike,
  type LockManagerLike,
} from "./authTabSync.ts";

class MockBroadcastHub {
  channels = new Set<MockBroadcastChannel>();

  create(name: string): BroadcastChannelLike {
    void name;
    const ch = new MockBroadcastChannel(this);
    this.channels.add(ch);
    return ch;
  }
}

class MockBroadcastChannel implements BroadcastChannelLike {
  onmessage: ((event: MessageEvent<unknown>) => void) | null = null;
  private hub: MockBroadcastHub;

  constructor(hub: MockBroadcastHub) {
    this.hub = hub;
  }

  postMessage(message: unknown): void {
    for (const peer of this.hub.channels) {
      if (peer !== this && peer.onmessage) {
        peer.onmessage({ data: message } as MessageEvent<unknown>);
      }
    }
  }

  close(): void {
    this.hub.channels.delete(this);
  }
}

function createMockLockManager(): LockManagerLike {
  let chain: Promise<void> = Promise.resolve();
  return {
    async request<T>(_name: string, callback: () => Promise<T>): Promise<T> {
      const waitFor = chain;
      let release!: () => void;
      chain = new Promise<void>((resolve) => {
        release = resolve;
      });
      await waitFor;
      try {
        return await callback();
      } finally {
        release();
      }
    },
  };
}

describe("authTabSync", () => {
  it("propagates logout, login, and account_switch events without tokens", () => {
    const hub = new MockBroadcastHub();
    const tabA = createAuthTabSync({
      locks: null,
      createChannel: (name) => hub.create(name),
      tabId: "tab-a",
    });
    const tabB = createAuthTabSync({
      locks: null,
      createChannel: (name) => hub.create(name),
      tabId: "tab-b",
    });

    const receivedA: AuthSyncEvent[] = [];
    const receivedB: AuthSyncEvent[] = [];
    tabA.subscribe((e) => receivedA.push(e));
    tabB.subscribe((e) => receivedB.push(e));

    tabA.broadcast({ type: "login", userId: "user-1" });
    tabA.broadcast({ type: "account_switch", userId: "user-2" });
    tabA.broadcast({ type: "logout" });

    assert.equal(receivedA.length, 0);
    assert.deepEqual(
      receivedB.map((e) => e.type),
      ["login", "account_switch", "logout"],
    );
    for (const evt of receivedB) {
      assert.equal("access_token" in evt, false);
      assert.equal("refresh_token" in evt, false);
      assert.equal("token" in evt, false);
    }

    tabA.close();
    tabB.close();
  });

  it("rejects malformed or token-bearing broadcast payloads", () => {
    assert.equal(
      isValidAuthSyncEvent({
        type: "logout",
        tabId: "tab-1",
        timestamp: Date.now(),
        access_token: "leaked",
      }),
      false,
    );
    assert.equal(
      isValidAuthSyncEvent({
        type: "login",
        tabId: "tab-1",
        timestamp: Date.now(),
      }),
      false,
    );
    assert.equal(
      isValidAuthSyncEvent({
        type: "logout",
        tabId: "tab-1",
        timestamp: Date.now(),
      }),
      true,
    );
  });

  it("serializes concurrent work using the provided Web Lock manager", async () => {
    const locks = createMockLockManager();
    const order: string[] = [];

    const p1 = runWithAuthLock(locks, async () => {
      order.push("start-1");
      await new Promise((r) => setTimeout(r, 15));
      order.push("end-1");
    });
    const p2 = runWithAuthLock(locks, async () => {
      order.push("start-2");
      order.push("end-2");
    });

    await Promise.all([p1, p2]);
    assert.deepEqual(order, ["start-1", "end-1", "start-2", "end-2"]);
  });

  it("falls back safely when BroadcastChannel and Web Locks are unavailable", async () => {
    const sync = createAuthTabSync({
      locks: null,
      createChannel: () => {
        throw new Error("Blocked in sandbox");
      },
      tabId: "fallback-tab",
    });

    assert.equal(sync.hasWebLocks, false);
    assert.equal(sync.hasBroadcastChannel, false);
    sync.broadcast({ type: "logout" });
    const value = await sync.withLock(async () => "ok");
    assert.equal(value, "ok");
    sync.close();
  });
});
