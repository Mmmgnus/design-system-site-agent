import { useMemo, useState } from "react";
import { marked } from "marked";
import { hasGroveComponents, ComponentPreview } from "./ComponentPreview.jsx";

marked.setOptions({ breaks: true, gfm: true });

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {}
  };

  return (
    <button
      onClick={handleCopy}
      className="text-[10px] font-mono text-[var(--text-muted)] px-2 py-1 rounded-md border border-[var(--border-1)] bg-[var(--bg-1)] hover:bg-[var(--bg-2)] hover:text-[var(--text-secondary)] transition-colors cursor-pointer"
    >
      {copied ? "✓ Copied" : "Copy"}
    </button>
  );
}

function PreviewBlock({ code, rawMarkdown }) {
  const [showCode, setShowCode] = useState(false);

  return (
    <div className="my-3 animate-in">
      <ComponentPreview code={code} />
      <div className="flex gap-1.5 mt-1.5">
        <button
          onClick={() => setShowCode(!showCode)}
          className="text-[10px] font-mono text-[var(--text-muted)] px-2 py-1 rounded-md border border-[var(--border-1)] bg-[var(--bg-1)] hover:bg-[var(--bg-2)] hover:text-[var(--text-secondary)] transition-colors cursor-pointer"
        >
          {showCode ? "Hide code" : "View code"}
        </button>
        {showCode && <CopyButton text={code} />}
      </div>
      {showCode && (
        <div className="mt-2 markdown animate-in" dangerouslySetInnerHTML={{ __html: marked.parse(rawMarkdown) }} />
      )}
    </div>
  );
}

export function Markdown({ children, className = "" }) {
  const parts = useMemo(() => {
    if (!children) return [];

    const segments = [];
    const codeBlockRegex = /```\w*\n([\s\S]*?)```/g;
    let lastIndex = 0;
    let match;

    while ((match = codeBlockRegex.exec(children)) !== null) {
      if (match.index > lastIndex) {
        const text = children.slice(lastIndex, match.index);
        if (text.trim()) segments.push({ type: "markdown", content: text });
      }

      const code = match[1].trim();
      if (hasGroveComponents(code)) {
        segments.push({ type: "preview", code, raw: match[0] });
      } else {
        // Regular code block — add with copy button
        segments.push({ type: "codeblock", code, raw: match[0] });
      }

      lastIndex = match.index + match[0].length;
    }

    if (lastIndex < children.length) {
      const remaining = children.slice(lastIndex);
      if (remaining.trim()) segments.push({ type: "markdown", content: remaining });
    }

    if (segments.length === 0) segments.push({ type: "markdown", content: children });

    return segments;
  }, [children]);

  return (
    <div className={`markdown ${className}`}>
      {parts.map((part, i) => {
        if (part.type === "preview") {
          return <PreviewBlock key={`p-${i}`} code={part.code} rawMarkdown={part.raw} />;
        }
        if (part.type === "codeblock") {
          return (
            <div key={`c-${i}`} className="my-2">
              <div className="markdown" dangerouslySetInnerHTML={{ __html: marked.parse(part.raw) }} />
              <div className="mt-1"><CopyButton text={part.code} /></div>
            </div>
          );
        }
        return (
          <div key={`m-${i}`} dangerouslySetInnerHTML={{ __html: marked.parse(part.content) }} />
        );
      })}
    </div>
  );
}
