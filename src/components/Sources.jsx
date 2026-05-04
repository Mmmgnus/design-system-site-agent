import { useState } from "react";

/**
 * Expandable source references showing the raw tool data the LLM used.
 * Lets users fact-check every claim.
 */
export function Sources({ messages, messageIndex }) {
  // Find the tool message that precedes this assistant message
  const toolMsg = findPrecedingToolMessage(messages, messageIndex);
  if (!toolMsg || !toolMsg.calls?.length) return null;

  const sourceCalls = toolMsg.calls.filter(c => c.source);
  if (sourceCalls.length === 0) return null;

  return (
    <div className="mt-3">
      <div className="flex flex-wrap gap-1.5">
        {sourceCalls.map((call, i) => (
          <SourceChip key={i} call={call} index={i + 1} />
        ))}
      </div>
    </div>
  );
}

function SourceChip({ call, index }) {
  const [open, setOpen] = useState(false);

  const label = {
    get_component: `${call.arg} component`,
    get_tokens: `${call.arg} tokens`,
    get_guidelines: `${call.arg} guidelines`,
  }[call.name] || call.arg;

  return (
    <div>
      <button
        onClick={() => setOpen(!open)}
        className="inline-flex items-center gap-1.5 text-[10px] font-mono text-[var(--text-muted)] px-2 py-1 rounded-md border border-[var(--border-1)] bg-[var(--bg-1)] hover:bg-[var(--bg-2)] hover:text-[var(--text-secondary)] hover:border-[var(--border-2)] transition-colors cursor-pointer"
      >
        <span className="text-[var(--accent)] font-semibold">[{index}]</span>
        <span>{label}</span>
        <span className="text-[var(--text-muted)]">{open ? "▾" : "▸"}</span>
      </button>

      {open && (
        <div className="mt-1.5 animate-in">
          <div className="rounded-lg border border-[var(--border-1)] bg-[var(--bg-0)] overflow-hidden">
            <div className="px-3 py-1.5 border-b border-[var(--border-1)] bg-[var(--bg-1)] flex items-center justify-between">
              <span className="text-[10px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                Source: {call.name}("{call.arg}")
              </span>
              <span className="text-[9px] font-mono text-[var(--text-muted)]">
                Data the LLM received
              </span>
            </div>
            <pre className="p-3 text-[11px] font-mono text-[var(--text-secondary)] leading-relaxed overflow-x-auto max-h-[300px] overflow-y-auto whitespace-pre-wrap">
              {call.source}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * Find the tool message that directly precedes a given assistant message index.
 */
function findPrecedingToolMessage(messages, assistantIndex) {
  // Walk backward from the assistant message to find the nearest tool message
  for (let i = assistantIndex - 1; i >= 0; i--) {
    if (messages[i].role === "tool") return messages[i];
    if (messages[i].role === "user") break; // stop at previous user message
  }
  return null;
}
