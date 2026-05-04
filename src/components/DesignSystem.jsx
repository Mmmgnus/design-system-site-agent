/**
 * Grove Design System — Core Components
 *
 * A minimal component library for the prototype.
 * Each component uses CSS variables from the design tokens.
 */
import { useState } from "react";

// ─── Button ───────────────────────────────────────────────
export function Button({
  children,
  variant = "primary",
  size = "md",
  disabled = false,
  onClick,
  className = "",
  ...props
}) {
  const base =
    "inline-flex items-center justify-center gap-2 font-medium rounded-lg transition-all duration-200 cursor-pointer select-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]";

  const variants = {
    primary:
      "bg-[var(--accent)] text-[var(--bg-0)] hover:brightness-110 active:brightness-95",
    secondary:
      "bg-[var(--bg-3)] text-[var(--text-primary)] border border-[var(--border-2)] hover:bg-[var(--border-1)] active:bg-[var(--bg-2)]",
    ghost:
      "bg-transparent text-[var(--text-secondary)] hover:bg-[var(--bg-2)] hover:text-[var(--text-primary)]",
    danger:
      "bg-red-500/10 text-[var(--error)] border border-red-500/20 hover:bg-red-500/20",
  };

  const sizes = {
    sm: "text-xs px-3 py-1.5",
    md: "text-sm px-4 py-2",
    lg: "text-base px-6 py-2.5",
  };

  return (
    <button
      className={`${base} ${variants[variant]} ${sizes[size]} ${disabled ? "opacity-40 cursor-not-allowed" : ""} ${className}`}
      disabled={disabled}
      onClick={onClick}
      {...props}
    >
      {children}
    </button>
  );
}

// ─── Badge ────────────────────────────────────────────────
export function Badge({ children, variant = "default", className = "" }) {
  const variants = {
    default:
      "bg-[var(--bg-3)] text-[var(--text-secondary)] border-[var(--border-1)]",
    accent:
      "bg-[var(--accent-bg)] text-[var(--accent)] border-[var(--accent-border)]",
    info: "bg-blue-500/10 text-[var(--info)] border-blue-500/20",
    warning: "bg-yellow-500/10 text-[var(--warning)] border-yellow-500/20",
    error: "bg-red-500/10 text-[var(--error)] border-red-500/20",
  };

  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 text-xs font-medium rounded-md border ${variants[variant]} ${className}`}
    >
      {children}
    </span>
  );
}

// ─── Card ─────────────────────────────────────────────────
export function Card({ children, className = "", ...props }) {
  return (
    <div
      className={`bg-[var(--bg-1)] border border-[var(--border-1)] rounded-xl p-6 ${className}`}
      {...props}
    >
      {children}
    </div>
  );
}

// ─── Input ────────────────────────────────────────────────
export function Input({
  label,
  placeholder,
  value,
  onChange,
  className = "",
  ...props
}) {
  return (
    <div className={`flex flex-col gap-1.5 ${className}`}>
      {label && (
        <label className="text-xs font-medium text-[var(--text-secondary)] tracking-wide uppercase">
          {label}
        </label>
      )}
      <input
        className="bg-[var(--bg-0)] text-[var(--text-primary)] border border-[var(--border-1)] rounded-lg px-3 py-2 text-sm outline-none transition-colors focus:border-[var(--accent)] placeholder:text-[var(--text-muted)]"
        placeholder={placeholder}
        value={value}
        onChange={onChange}
        {...props}
      />
    </div>
  );
}

// ─── Toggle ───────────────────────────────────────────────
export function Toggle({ checked, onChange, label }) {
  return (
    <label className="inline-flex items-center gap-3 cursor-pointer select-none">
      <button
        role="switch"
        aria-checked={checked}
        onClick={() => onChange?.(!checked)}
        className={`relative w-10 h-5.5 rounded-full transition-colors duration-200 ${
          checked ? "bg-[var(--accent)]" : "bg-[var(--border-2)]"
        }`}
      >
        <span
          className={`absolute top-0.5 left-0.5 w-4.5 h-4.5 rounded-full bg-white transition-transform duration-200 shadow-sm ${
            checked ? "translate-x-[18px]" : ""
          }`}
        />
      </button>
      {label && (
        <span className="text-sm text-[var(--text-secondary)]">{label}</span>
      )}
    </label>
  );
}

// ─── Avatar ───────────────────────────────────────────────
export function Avatar({ name, size = "md", className = "" }) {
  const sizes = { sm: "w-7 h-7 text-xs", md: "w-9 h-9 text-sm", lg: "w-12 h-12 text-base" };
  const initials = name
    ?.split(" ")
    .map((w) => w[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  return (
    <div
      className={`inline-flex items-center justify-center rounded-full bg-[var(--accent-bg)] text-[var(--accent)] font-semibold ${sizes[size]} ${className}`}
    >
      {initials}
    </div>
  );
}

// ─── CodeBlock ────────────────────────────────────────────
export function CodeBlock({ children, language = "jsx" }) {
  return (
    <pre className="bg-[var(--bg-0)] border border-[var(--border-1)] rounded-lg p-4 overflow-x-auto">
      <code className="text-sm leading-relaxed text-[var(--text-secondary)]">
        {children}
      </code>
    </pre>
  );
}

// ─── TokenSwatch ──────────────────────────────────────────
export function TokenSwatch({ name, value, cssVar }) {
  return (
    <div className="flex items-center gap-3">
      <div
        className="w-10 h-10 rounded-lg border border-[var(--border-1)] shrink-0"
        style={{ background: value }}
      />
      <div className="min-w-0">
        <div className="text-sm font-medium text-[var(--text-primary)] truncate">
          {name}
        </div>
        <div className="text-xs font-mono text-[var(--text-muted)]">{cssVar}</div>
      </div>
    </div>
  );
}
