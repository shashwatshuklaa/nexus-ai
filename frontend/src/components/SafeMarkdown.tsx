import type { ReactNode } from "react";

interface SafeMarkdownProps {
  text: string;
  verifiedCitationIds?: ReadonlySet<string>;
  onCitationClick?: (citationId: string) => void;
}

const INLINE_TOKEN_RE = /(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`\n]+`|\[C\d+\])/g;

function renderInline(
  line: string,
  keyPrefix: string,
  verifiedCitationIds?: ReadonlySet<string>,
  onCitationClick?: (citationId: string) => void,
): ReactNode[] {
  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let partIdx = 0;
  INLINE_TOKEN_RE.lastIndex = 0;

  let match: RegExpExecArray | null;
  while ((match = INLINE_TOKEN_RE.exec(line)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(line.slice(lastIndex, match.index));
    }
    const token = match[0];
    const key = `${keyPrefix}-${partIdx}`;
    partIdx += 1;

    if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
      nodes.push(
        <strong key={key} className="font-semibold text-white">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (token.startsWith("*") && token.endsWith("*") && token.length > 2) {
      nodes.push(
        <em key={key} className="italic text-slate-100">
          {token.slice(1, -1)}
        </em>,
      );
    } else if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
      nodes.push(
        <code
          key={key}
          className="rounded border border-slate-700/80 bg-slate-950/80 px-1 py-0.5 font-mono text-[11px] text-indigo-200"
        >
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith("[C") && token.endsWith("]")) {
      const cid = token.slice(1, -1).toUpperCase();
      if (verifiedCitationIds?.has(cid) && onCitationClick) {
        nodes.push(
          <button
            key={key}
            type="button"
            onClick={() => onCitationClick(cid)}
            className="mx-0.5 inline-flex cursor-pointer items-center rounded border border-indigo-400/40 bg-indigo-500/20 px-1.5 py-0.5 align-baseline font-mono text-[10px] font-semibold text-indigo-200 transition hover:border-indigo-300/70 hover:bg-indigo-500/30 focus:outline-none focus:ring-2 focus:ring-indigo-400/50"
          >
            [{cid}]
          </button>,
        );
      } else {
        nodes.push(
          <span key={key} className="font-mono text-[11px] text-slate-400">
            {token}
          </span>,
        );
      }
    } else {
      nodes.push(token);
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < line.length) {
    nodes.push(line.slice(lastIndex));
  }
  return nodes;
}

/**
 * Minimal pure-React Markdown renderer (zero raw HTML injection).
 * All HTML/script tags and unsafe link schemes render strictly as escaped plain text.
 */
export function SafeMarkdown({
  text,
  verifiedCitationIds,
  onCitationClick,
}: SafeMarkdownProps) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (line.trim().startsWith("```")) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) {
        i += 1;
      }
      blocks.push(
        <pre
          key={`code-${i}`}
          className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 font-mono text-[11px] leading-relaxed text-slate-200"
        >
          <code>{codeLines.join("\n")}</code>
        </pre>,
      );
      continue;
    }

    if (line.trim() === "") {
      i += 1;
      continue;
    }

    if (/^[-*]\s+/.test(line.trim())) {
      const items: string[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*]\s+/, ""));
        i += 1;
      }
      blocks.push(
        <ul key={`ul-${i}`} className="list-disc space-y-1 pl-5">
          {items.map((item, idx) => (
            <li key={idx}>
              {renderInline(item, `ul-${i}-${idx}`, verifiedCitationIds, onCitationClick)}
            </li>
          ))}
        </ul>,
      );
      continue;
    }

    if (/^\d+\.\s+/.test(line.trim())) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i += 1;
      }
      blocks.push(
        <ol key={`ol-${i}`} className="list-decimal space-y-1 pl-5">
          {items.map((item, idx) => (
            <li key={idx}>
              {renderInline(item, `ol-${i}-${idx}`, verifiedCitationIds, onCitationClick)}
            </li>
          ))}
        </ol>,
      );
      continue;
    }

    const headingMatch = /^#{1,4}\s+(.+)$/.exec(line.trim());
    if (headingMatch) {
      blocks.push(
        <p key={`h-${i}`} className="font-semibold text-white">
          {renderInline(headingMatch[1], `h-${i}`, verifiedCitationIds, onCitationClick)}
        </p>,
      );
      i += 1;
      continue;
    }

    const paraLines: string[] = [line];
    i += 1;
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].trim().startsWith("```") &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !/^#{1,4}\s+/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    blocks.push(
      <p key={`p-${i}`} className="whitespace-pre-wrap break-words">
        {paraLines.map((pLine, idx) => (
          <span key={idx}>
            {idx > 0 && "\n"}
            {renderInline(pLine, `p-${i}-${idx}`, verifiedCitationIds, onCitationClick)}
          </span>
        ))}
      </p>,
    );
  }

  return <div className="space-y-2 leading-relaxed">{blocks}</div>;
}
