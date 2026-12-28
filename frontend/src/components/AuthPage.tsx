import { useState, type FormEvent } from "react";

import { ApiClientError } from "../api/client.ts";
import { useAuth } from "../context/AuthContext.tsx";

interface AuthPageProps {
  mode: "login" | "register";
  onNavigate: (path: "/login" | "/register" | "/") => void;
}

export function AuthPage({ mode, onNavigate }: AuthPageProps) {
  const { login, register, sessionNotice, clearSessionNotice } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [organizationName, setOrganizationName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const isRegister = mode === "register";

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    clearSessionNotice();

    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      setError("Please enter your email address.");
      return;
    }
    if (isRegister && !name.trim()) {
      setError("Please enter your full name.");
      return;
    }
    if (isRegister && password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    if (!password) {
      setError("Please enter your password.");
      return;
    }

    setSubmitting(true);
    try {
      if (isRegister) {
        await register({
          name: name.trim(),
          email: trimmedEmail,
          password,
          organization_name: organizationName.trim() || undefined,
        });
      } else {
        await login({ email: trimmedEmail, password });
      }
      onNavigate("/");
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(err.message);
      } else {
        setError("Unable to reach the authentication service.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  function switchMode(target: "/login" | "/register") {
    setError(null);
    clearSessionNotice();
    onNavigate(target);
  }

  return (
    <div className="mx-auto flex min-h-screen max-w-md flex-col justify-center px-6 py-12">
      <div className="mb-8 flex flex-col items-center text-center">
        <img
          src="/nexus-mark.svg"
          alt="Nexus AI logo"
          className="h-12 w-12 rounded-2xl shadow-lg shadow-indigo-500/20"
        />
        <h1 className="mt-4 text-2xl font-semibold tracking-tight text-white">Nexus AI</h1>
        <p className="mt-1 text-sm text-slate-400">
          {isRegister
            ? "Create your enterprise workspace account"
            : "Sign in to your organization workspace"}
        </p>
      </div>

      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-7 shadow-2xl shadow-slate-950/60 backdrop-blur-sm">
        <div className="mb-6 grid grid-cols-2 rounded-xl border border-slate-800 bg-slate-950/70 p-1">
          <button
            type="button"
            onClick={() => switchMode("/login")}
            className={`cursor-pointer rounded-lg py-2 text-xs font-medium transition ${
              !isRegister ? "bg-indigo-600 text-white shadow" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => switchMode("/register")}
            className={`cursor-pointer rounded-lg py-2 text-xs font-medium transition ${
              isRegister ? "bg-indigo-600 text-white shadow" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Create Account
          </button>
        </div>

        {sessionNotice && (
          <div className="mb-4 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
            {sessionNotice}
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="mb-4 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200"
          >
            {error}
          </div>
        )}

        <form onSubmit={(event) => void handleSubmit(event)} className="space-y-4">
          {isRegister && (
            <div>
              <label htmlFor="name" className="mb-1.5 block text-xs font-medium text-slate-300">
                Full name
              </label>
              <input
                id="name"
                type="text"
                autoComplete="name"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Alex Morgan"
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20"
              />
            </div>
          )}

          <div>
            <label htmlFor="email" className="mb-1.5 block text-xs font-medium text-slate-300">
              Work email
            </label>
            <input
              id="email"
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@company.com"
              className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>

          <div>
            <label htmlFor="password" className="mb-1.5 block text-xs font-medium text-slate-300">
              Password
            </label>
            <input
              id="password"
              type="password"
              autoComplete={isRegister ? "new-password" : "current-password"}
              required
              minLength={isRegister ? 8 : 1}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={isRegister ? "At least 8 characters" : "Enter your password"}
              className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>

          {isRegister && (
            <div>
              <label
                htmlFor="organization"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                Organization name <span className="text-slate-500">(optional)</span>
              </label>
              <input
                id="organization"
                type="text"
                value={organizationName}
                onChange={(e) => setOrganizationName(e.target.value)}
                placeholder="Acme Engineering"
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20"
              />
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="w-full cursor-pointer rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white shadow-lg shadow-indigo-600/20 transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {submitting
              ? isRegister
                ? "Creating account..."
                : "Signing in..."
              : isRegister
                ? "Create Account"
                : "Sign In"}
          </button>
        </form>
      </section>

      <p className="mt-6 text-center text-xs text-slate-500">
        Access tokens stay in memory only · Refresh sessions use HttpOnly cookies
      </p>
    </div>
  );
}
