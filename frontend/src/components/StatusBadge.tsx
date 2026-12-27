export type BadgeTone = "healthy" | "warning" | "offline" | "checking";

interface StatusBadgeProps {
  label: string;
  tone: BadgeTone;
}

const TONE_STYLES: Record<BadgeTone, string> = {
  healthy: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  warning: "border-amber-500/30 bg-amber-500/10 text-amber-300",
  offline: "border-rose-500/30 bg-rose-500/10 text-rose-300",
  checking: "border-slate-600/50 bg-slate-800/80 text-slate-300",
};

const DOT_STYLES: Record<BadgeTone, string> = {
  healthy: "bg-emerald-400",
  warning: "bg-amber-400",
  offline: "bg-rose-400",
  checking: "bg-slate-400 animate-pulse",
};

export function StatusBadge({ label, tone }: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium tracking-wide ${TONE_STYLES[tone]}`}
    >
      <span className={`h-2 w-2 rounded-full ${DOT_STYLES[tone]}`} aria-hidden="true" />
      {label}
    </span>
  );
}
