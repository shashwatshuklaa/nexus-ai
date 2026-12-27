import type { ReactNode } from "react";

import { StatusBadge, type BadgeTone } from "./StatusBadge.tsx";

interface ServiceCardProps {
  title: string;
  subtitle: string;
  statusLabel: string;
  tone: BadgeTone;
  children: ReactNode;
}

export function ServiceCard({
  title,
  subtitle,
  statusLabel,
  tone,
  children,
}: ServiceCardProps) {
  return (
    <section className="rounded-2xl border border-slate-800/90 bg-slate-900/70 p-6 shadow-xl shadow-slate-950/40 backdrop-blur-sm">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800/80 pb-4">
        <div>
          <h2 className="text-base font-semibold text-white">{title}</h2>
          <p className="mt-1 text-sm text-slate-400">{subtitle}</p>
        </div>
        <StatusBadge label={statusLabel} tone={tone} />
      </div>
      <div className="mt-5">{children}</div>
    </section>
  );
}
