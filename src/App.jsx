import { useState, useRef, useEffect } from "react";
import { useBonsai } from "./ai/useBonsai.js";
import { Markdown } from "./components/Markdown.jsx";
import { Badge, Button, Card, Input, Toggle, Avatar } from "./components/DesignSystem.jsx";
import {
  ColorBlock,
  SpacingBlock,
  TypographyBlock,
  RadiiBlock,
  ComponentInfoBlock,
  MentionedTokensBlock,
} from "./components/ContentBlocks.jsx";
import { Sources } from "./components/Sources.jsx";

const TOOL_LABELS = {
  get_component: (arg) => `${arg}`,
  get_tokens: (arg) => `${arg} tokens`,
  get_guidelines: (arg) => `${arg}`,
  get_pattern: (arg) => `${arg} pattern`,
  review_code: () => `code review`,
  fallback: () => `general`,
};

const SUGGESTIONS = [
  { label: "📊 Dashboard", query: "Show me a dashboard pattern with stat cards and activity feed" },
  { label: "🔘 Button rules", query: "What are the Button component rules and when to use each variant?" },
  { label: "📝 Login form", query: "Build me a login form with proper validation patterns" },
  { label: "🎨 Color system", query: "Walk me through the color token system" },
  { label: "🏗️ Build a toast", query: "How do I build a toast notification component?" },
  { label: "⚙️ Settings page", query: "Show me the settings page pattern with toggles" },
];

const FOLLOW_UPS = {
  Button: ["Show me a button group pattern", "Can I use two primary buttons?", "Show me danger button usage"],
  Badge: ["Can I use Badge inside a toast?", "What badge variants are there?", "Show me a data table with badges"],
  Card: ["How deep can I nest cards?", "Show me a dashboard pattern", "Build me a stat card"],
  Input: ["Show me a form with validation", "How to layout multi-column forms?"],
  Toggle: ["Show me a settings page pattern", "When to use toggle vs checkbox?"],
  Avatar: ["Show me an avatar stack", "Build a user profile card"],
  colors: ["What's the accent color?", "Show me semantic colors", "Which background for a card?"],
  spacing: ["What spacing inside a toast?", "How much space between form fields?"],
  default: ["Show me the typography scale", "Review my code for issues", "Build me a navigation sidebar"],
};

function getFollowUps(messages) {
  const lastTool = [...messages].reverse().find(m => m.role === "tool");
  if (lastTool?.calls?.length) {
    const lastCall = lastTool.calls[lastTool.calls.length - 1];
    return FOLLOW_UPS[lastCall.arg] || FOLLOW_UPS.default;
  }
  return FOLLOW_UPS.default;
}

export default function App() {
  const {
    status, progress, loadInfo, error, messages, tps, isStreaming,
    thinkingSeconds, phase, initialize, send, interrupt, reset,
  } = useBonsai();

  const [input, setInput] = useState("");
  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  const isThinking = status === "generating" && !isStreaming;

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: isStreaming ? "auto" : "smooth" });
  }, [messages, isStreaming, isThinking, thinkingSeconds, phase]);

  useEffect(() => {
    if (status === "ready") setTimeout(() => inputRef.current?.focus(), 100);
  }, [status]);

  const handleSend = () => {
    const text = input.trim();
    if (!text || status === "generating") return;
    setInput("");
    send(text);
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSend(); }
  };

  // ── Welcome ──
  if (status === "idle" || status === "checking" || status === "loading") {
    return (
      <div className="min-h-screen bg-[var(--bg-0)] flex items-center justify-center">
        <div className="max-w-md w-full px-6 text-center space-y-8">
          <div className="space-y-3 animate-in">
            <div className="text-5xl mb-2">🌿</div>
            <h1 className="text-3xl font-bold tracking-tight text-[var(--text-primary)]">Grove</h1>
            <p className="text-sm text-[var(--text-secondary)] leading-relaxed max-w-xs mx-auto">
              A design system you talk to.<br />Powered by Gemma 4 E2B in your browser.
            </p>
          </div>

          {status === "loading" ? (
            <div className="space-y-3 animate-in">
              <div className="h-1.5 bg-[var(--bg-3)] rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-[var(--accent-dim)] to-[var(--accent)] rounded-full transition-all duration-300"
                  style={{ width: `${Math.min(progress, 100)}%` }}
                />
              </div>
              <div className="flex justify-between text-[11px] font-mono text-[var(--text-muted)]">
                <span>{loadInfo}</span>
                <span>{Math.round(progress)}%</span>
              </div>
            </div>
          ) : (
            <div className="space-y-4 animate-in">
              <button
                onClick={initialize}
                disabled={status === "checking"}
                className="px-8 py-3.5 rounded-xl bg-[var(--accent)] text-[var(--bg-0)] text-sm font-semibold hover:brightness-110 hover:scale-[1.02] transition-all disabled:opacity-50 cursor-pointer shadow-lg shadow-[var(--accent)]/10"
              >
                {status === "checking" ? "Checking WebGPU…" : "Start · loads ~3.1 GB model"}
              </button>
              <div className="flex flex-wrap justify-center gap-1.5">
                {["WebGPU", "q4f16", "Gemma 4 E2B", "Zero backend"].map(t => (
                  <span key={t} className="text-[10px] font-mono text-[var(--text-muted)] px-2 py-0.5 rounded-full border border-[var(--border-1)]">{t}</span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    );
  }

  // ── Error ──
  if (status === "error") {
    return (
      <div className="min-h-screen bg-[var(--bg-0)] flex items-center justify-center">
        <div className="max-w-sm w-full px-6 text-center space-y-4">
          <div className="text-3xl">⚠️</div>
          <p className="text-sm text-[var(--error)]">{error}</p>
          <button onClick={initialize} className="px-4 py-2 rounded-lg bg-[var(--bg-3)] text-[var(--text-primary)] text-sm border border-[var(--border-2)] hover:bg-[var(--border-1)] transition-colors cursor-pointer">
            Try again
          </button>
        </div>
      </div>
    );
  }

  // ── Chat ──
  const isEmpty = messages.length === 0 && !isThinking;
  const showFollowUps = status === "ready" && messages.length > 0 && !isThinking;

  let statusText = "";
  if (isStreaming && tps) statusText = `${tps.toFixed(1)} tok/s`;
  if (phase === "thinking") statusText = `Selecting tools… ${thinkingSeconds}s`;
  if (phase === "tools") statusText = "Fetching…";
  if (phase === "answering" && !isStreaming) statusText = "Generating…";

  return (
    <div className="min-h-screen bg-[var(--bg-0)] flex flex-col">
      {/* Header */}
      <header className="shrink-0 border-b border-[var(--border-1)]">
        <div className="max-w-3xl mx-auto px-4 h-11 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="text-sm">🌿</span>
            <span className="text-xs font-semibold text-[var(--text-primary)] tracking-tight">Grove</span>
          </div>
          <div className="flex items-center gap-3">
            {statusText && (
              <span className="text-[10px] font-mono text-[var(--warning)] tracking-wider animate-pulse">
                {statusText}
              </span>
            )}
            {messages.length > 0 && (
              <button onClick={reset} className="text-[10px] font-mono text-[var(--text-muted)] tracking-wider px-2 py-0.5 rounded border border-[var(--border-1)] hover:bg-[var(--bg-2)] transition-colors cursor-pointer">
                New
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Messages */}
      <main className="flex-1 overflow-y-auto">
        <div className="max-w-3xl mx-auto px-4">

          {/* Empty state */}
          {isEmpty && (
            <div className="flex flex-col items-center justify-center min-h-[calc(100vh-7rem)] text-center">
              <div className="space-y-4 mb-10 animate-in">
                <h2 className="text-xl font-semibold text-[var(--text-primary)] tracking-tight">
                  What do you want to build?
                </h2>
                <p className="text-xs text-[var(--text-muted)] max-w-sm">
                  Ask about components, tokens, or patterns — the design system comes to you.
                </p>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 max-w-md animate-in" style={{ animationDelay: "0.1s" }}>
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s.label}
                    onClick={() => send(s.query)}
                    className="text-left text-xs text-[var(--text-secondary)] px-3 py-2.5 rounded-lg border border-[var(--border-1)] bg-[var(--bg-1)] hover:bg-[var(--bg-2)] hover:border-[var(--border-2)] hover:translate-y-[-1px] transition-all cursor-pointer"
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Message list */}
          {!isEmpty && (
            <div className="py-6 space-y-5">
              {messages.map((m, i) => {

                // Tool call pills
                if (m.role === "tool") {
                  return (
                    <div key={i} className="flex justify-center animate-in">
                      <div className="inline-flex items-center gap-2.5 px-3 py-1.5 rounded-full bg-[var(--bg-1)] border border-[var(--border-1)] text-[10px] font-mono">
                        {m.calls.map((call, j) => (
                          <span key={j} className="flex items-center gap-1">
                            {call.resolved
                              ? <span className="text-[var(--accent)]">✓</span>
                              : <span className="text-[var(--warning)] animate-pulse">●</span>
                            }
                            <span className="text-[var(--text-muted)]">
                              {(TOOL_LABELS[call.name] || (() => call.arg))(call.arg)}
                            </span>
                          </span>
                        ))}
                      </div>
                    </div>
                  );
                }

                // Content blocks
                if (m.role === "blocks") {
                  return (
                    <div key={i} className="space-y-2 animate-in">
                      {m.blocks.map((block, j) => {
                        if (block.type === "tokens") {
                          if (block.category === "colors") return <ColorBlock key={j} category="all" />;
                          if (block.category === "spacing") return <SpacingBlock key={j} />;
                          if (block.category === "typography") return <TypographyBlock key={j} />;
                          if (block.category === "radii") return <RadiiBlock key={j} />;
                        }
                        if (block.type === "component") {
                          return <ComponentInfoBlock key={j} {...block} />;
                        }
                        return null;
                      })}
                    </div>
                  );
                }

                // User message — quiet, right-aligned
                if (m.role === "user") {
                  return (
                    <div key={i} className="flex justify-end animate-in">
                      <div className="max-w-[65%] text-right">
                        <span className="text-sm text-[var(--text-primary)]">{m.content}</span>
                      </div>
                    </div>
                  );
                }

                // Assistant — full width, the star of the show
                return (
                  <div key={i} className="animate-in">
                    <div className="text-[var(--text-primary)] text-sm leading-relaxed">
                      <Markdown>{m.content}</Markdown>
                      {isStreaming && i === messages.length - 1 && (
                        <span className="inline-block w-1.5 h-4 bg-[var(--accent)] ml-0.5 align-text-bottom animate-pulse" />
                      )}
                    </div>
                    {m.content && !isStreaming && (
                      <MentionedTokensBlock text={m.content} />
                    )}
                    {m.content && !isStreaming && (
                      <Sources messages={messages} messageIndex={i} />
                    )}
                  </div>
                );
              })}

              {/* Thinking */}
              {isThinking && (
                <div className="flex items-center gap-2.5 animate-in">
                  <div className="flex gap-1">
                    {[0, 1, 2].map((j) => (
                      <span key={j} className="w-1 h-1 rounded-full bg-[var(--accent)] animate-bounce" style={{ animationDelay: `${j * 0.15}s` }} />
                    ))}
                  </div>
                  <span className="text-[11px] font-mono text-[var(--text-muted)]">
                    {phase === "thinking" ? "Selecting tools…" : phase === "tools" ? "Fetching…" : phase === "answering" ? "Writing…" : "Thinking…"}
                  </span>
                </div>
              )}

              {/* Follow-up suggestions */}
              {showFollowUps && (
                <div className="flex flex-wrap gap-1.5 animate-in" style={{ animationDelay: "0.2s" }}>
                  {getFollowUps(messages).map((q) => (
                    <button
                      key={q}
                      onClick={() => send(q)}
                      className="text-[11px] text-[var(--text-muted)] px-2.5 py-1 rounded-full border border-[var(--border-1)] hover:bg-[var(--bg-1)] hover:text-[var(--text-secondary)] hover:border-[var(--border-2)] transition-all cursor-pointer"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </div>
      </main>

      {/* Input */}
      <footer className="shrink-0 border-t border-[var(--border-1)]">
        <div className="max-w-3xl mx-auto px-4 py-2.5">
          <div className="flex gap-2">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask about components, tokens, patterns…"
              rows={1}
              className="flex-1 bg-[var(--bg-1)] text-[var(--text-primary)] text-sm border border-[var(--border-1)] rounded-xl px-4 py-2.5 outline-none resize-none min-h-[40px] max-h-[120px] focus:border-[var(--accent)]/40 placeholder:text-[var(--text-muted)] transition-colors"
            />
            {status === "generating" ? (
              <button onClick={interrupt} className="px-3 py-2.5 rounded-xl bg-[var(--bg-2)] text-[var(--text-secondary)] text-xs border border-[var(--border-2)] hover:bg-[var(--border-1)] transition-colors cursor-pointer shrink-0">
                Stop
              </button>
            ) : (
              <button onClick={handleSend} disabled={!input.trim()} className="px-3 py-2.5 rounded-xl bg-[var(--accent)] text-[var(--bg-0)] text-xs font-medium hover:brightness-110 transition-all disabled:opacity-15 cursor-pointer shrink-0">
                ↵
              </button>
            )}
          </div>
          <div className="text-center mt-1.5">
            <span className="text-[9px] font-mono text-[var(--text-muted)]/40 tracking-wider">
              Gemma 4 E2B · q4f16 · WebGPU
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}
