declare module "node:test" {
  export function describe(name: string, fn: () => void | Promise<void>): void;
  export function it(name: string, fn: () => void | Promise<void>): void;
}

declare module "node:assert/strict" {
  const assert: {
    (value: unknown, message?: string | Error): asserts value;
    equal<T>(actual: T, expected: T, message?: string | Error): void;
    notEqual<T>(actual: T, expected: T, message?: string | Error): void;
    deepEqual<T>(actual: T, expected: T, message?: string | Error): void;
    ok(value: unknown, message?: string | Error): asserts value;
    match(value: string, regExp: RegExp, message?: string | Error): void;
    throws(block: () => unknown, error?: unknown, message?: string | Error): void;
    doesNotThrow(block: () => unknown, message?: string | Error): void;
    rejects(
      block: (() => Promise<unknown>) | Promise<unknown>,
      error?: unknown,
      message?: string | Error,
    ): Promise<void>;
  };
  export default assert;
}

declare module "node:fs" {
  export function readFileSync(path: string, encoding: "utf8" | "utf-8"): string;
}

declare module "node:path" {
  export function resolve(...paths: string[]): string;
}

declare const process: {
  cwd(): string;
  env: Record<string, string | undefined>;
};
