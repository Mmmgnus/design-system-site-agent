import { useState, useRef, useCallback, useEffect } from "react";

/**
 * React hook for interacting with the Bonsai 1-bit LLM via WebGPU.
 *
 * Now supports a two-phase tool-use flow:
 *   Phase 1 ("thinking"): LLM decides which tools to call
 *   Phase 2 ("streaming"): LLM generates answer with tool results
 */
export function useBonsai() {
  const workerRef = useRef(null);
  const messagesRef = useRef([]);
  const thinkingTimerRef = useRef(null);

  const [status, setStatus] = useState("idle");
  const [progress, setProgress] = useState(0);
  const [loadInfo, setLoadInfo] = useState("");
  const [error, setError] = useState(null);
  const [messages, setMessages] = useState([]);
  const [tps, setTps] = useState(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [thinkingSeconds, setThinkingSeconds] = useState(0);
  const [phase, setPhase] = useState(null); // null | "thinking" | "answering"

  useEffect(() => {
    const worker = new Worker(new URL("./worker.js", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;

    const onMessage = (e) => {
      const d = e.data;
      switch (d.status) {
        case "webgpu-ok":
          setStatus("loading");
          worker.postMessage({ type: "load" });
          break;
        case "loading":
          setLoadInfo(d.data);
          break;
        case "progress":
          setProgress(d.progress);
          break;
        case "ready":
          setStatus("ready");
          setPhase(null);
          break;
        case "start":
          // Answer generation started — add empty assistant message
          clearInterval(thinkingTimerRef.current);
          thinkingTimerRef.current = null;
          setPhase("answering");
          setIsStreaming(true);
          setTps(null);
          setMessages((m) => [...m, { role: "assistant", content: "" }]);
          break;
        case "retry":
          // Answer was uncertain — remove the last assistant message for a fresh attempt
          console.log("[Grove AI] Retrying with more context…");
          setIsStreaming(false);
          setPhase("tools");
          setMessages((m) => {
            const copy = [...m];
            // Remove the last assistant message
            if (copy.length > 0 && copy[copy.length - 1].role === "assistant") {
              copy.pop();
            }
            return copy;
          });
          break;
        case "update":
          // Check if this is a phase update
          if (d.phase === "thinking") {
            setPhase("thinking");
            return;
          }
          if (d.phase === "tools") {
            setPhase("tools");
            return;
          }
          if (d.tps != null) setTps(d.tps);
          setMessages((m) => {
            const copy = [...m];
            const last = copy[copy.length - 1];
            copy[copy.length - 1] = { ...last, content: last.content + d.output };
            return copy;
          });
          break;
        case "tool_call_streaming":
          // A tool call was detected during Pass 1 streaming
          setPhase("tools");
          setMessages((m) => {
            // Find or create the tool message
            const last = m[m.length - 1];
            if (last?.role === "tool") {
              // Add to existing tool message
              const copy = [...m];
              copy[copy.length - 1] = {
                ...last,
                calls: [...last.calls, d.call],
              };
              return copy;
            }
            // Create new tool message
            return [...m, { role: "tool", calls: [d.call] }];
          });
          break;
        case "tool_result":
          // A tool finished executing — update its status and store source
          setMessages((m) => {
            const copy = [...m];
            const toolMsg = copy.find(msg => msg.role === "tool");
            if (toolMsg) {
              toolMsg.calls = toolMsg.calls.map(c =>
                c.name === d.call.name && c.arg === d.call.arg
                  ? { ...c, resolved: true, preview: d.preview, source: d.source }
                  : c
              );
            }
            return [...copy]; // force re-render
          });
          break;
        case "tool_calls":
          // Legacy batch tool calls (fallback)
          setPhase("tools");
          setMessages((m) => [...m, { role: "tool", calls: d.calls }]);
          break;
        case "content_blocks":
          // Rich visual blocks from tool results
          setMessages((m) => [...m, { role: "blocks", blocks: d.blocks }]);
          break;
        case "complete":
          clearInterval(thinkingTimerRef.current);
          thinkingTimerRef.current = null;
          setIsStreaming(false);
          setPhase(null);
          setStatus("ready");
          break;
        case "error":
          clearInterval(thinkingTimerRef.current);
          thinkingTimerRef.current = null;
          setError(d.data);
          setStatus("error");
          setIsStreaming(false);
          setPhase(null);
          break;
      }
    };

    worker.addEventListener("message", onMessage);
    return () => {
      clearInterval(thinkingTimerRef.current);
      worker.removeEventListener("message", onMessage);
      worker.terminate();
    };
  }, []);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  const initialize = useCallback(() => {
    setStatus("checking");
    setError(null);
    workerRef.current?.postMessage({ type: "check" });
  }, []);

  const send = useCallback((text) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const next = [...messagesRef.current, { role: "user", content: trimmed }];
    setMessages(next);
    setStatus("generating");
    setPhase("thinking");

    setThinkingSeconds(0);
    clearInterval(thinkingTimerRef.current);
    thinkingTimerRef.current = setInterval(() => {
      setThinkingSeconds((s) => s + 1);
    }, 1000);

    // Only send user/assistant messages to worker (filter out tool display messages)
    const chatMessages = next.filter(m => m.role === "user" || m.role === "assistant");
    workerRef.current?.postMessage({ type: "generate", data: chatMessages });
  }, []);

  const interrupt = useCallback(() => {
    clearInterval(thinkingTimerRef.current);
    thinkingTimerRef.current = null;
    workerRef.current?.postMessage({ type: "interrupt" });
  }, []);

  const reset = useCallback(() => {
    clearInterval(thinkingTimerRef.current);
    thinkingTimerRef.current = null;
    setMessages([]);
    messagesRef.current = [];
    setTps(null);
    setIsStreaming(false);
    setThinkingSeconds(0);
    setPhase(null);
    workerRef.current?.postMessage({ type: "reset" });
  }, []);

  return {
    status,
    progress,
    loadInfo,
    error,
    messages,
    tps,
    isStreaming,
    thinkingSeconds,
    phase,
    initialize,
    send,
    interrupt,
    reset,
  };
}
