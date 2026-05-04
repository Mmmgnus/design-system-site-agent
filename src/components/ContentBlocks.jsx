/**
 * Rich visual blocks for design system content.
 * Rendered from tool result data, not from LLM text.
 */

// ─── Color Swatch ────────────────────────────────────────
function Swatch({ name, value, token }) {
  return (
    <div className="flex items-center gap-3 group">
      <div
        className="w-10 h-10 rounded-lg border border-[var(--border-1)] shrink-0 transition-transform group-hover:scale-110"
        style={{ background: value }}
      />
      <div className="min-w-0">
        <div className="text-sm font-medium text-[var(--text-primary)] truncate">{name}</div>
        <div className="flex items-center gap-2">
          <code className="text-[11px] font-mono text-[var(--accent)]">{token}</code>
          <span className="text-[10px] font-mono text-[var(--text-muted)]">{value}</span>
        </div>
      </div>
    </div>
  );
}

export function ColorBlock({ category }) {
  const groups = COLOR_DATA[category] || COLOR_DATA.all;

  return (
    <div className="rounded-xl border border-[var(--border-1)] bg-[var(--bg-1)] overflow-hidden my-3">
      {groups.map((group) => (
        <div key={group.title} className="p-4 border-b border-[var(--border-1)] last:border-b-0">
          <div className="text-[10px] font-mono text-[var(--text-muted)] uppercase tracking-wider mb-3">
            {group.title}
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {group.tokens.map((t) => (
              <Swatch key={t.token} {...t} />
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

const COLOR_DATA = {
  all: [
    {
      title: "Surfaces",
      tokens: [
        { name: "Background", value: "#09090b", token: "--bg-0" },
        { name: "Surface", value: "#111113", token: "--bg-1" },
        { name: "Elevated", value: "#19191d", token: "--bg-2" },
        { name: "Hover", value: "#222228", token: "--bg-3" },
      ],
    },
    {
      title: "Text",
      tokens: [
        { name: "Primary", value: "#fafafa", token: "--text-primary" },
        { name: "Secondary", value: "#a1a1aa", token: "--text-secondary" },
        { name: "Muted", value: "#71717a", token: "--text-muted" },
      ],
    },
    {
      title: "Accent",
      tokens: [
        { name: "Accent", value: "#86efac", token: "--accent" },
        { name: "Accent Dim", value: "#4ade80", token: "--accent-dim" },
        { name: "Accent BG", value: "rgba(134,239,172,0.08)", token: "--accent-bg" },
      ],
    },
    {
      title: "Semantic",
      tokens: [
        { name: "Info", value: "#93c5fd", token: "--info" },
        { name: "Warning", value: "#fcd34d", token: "--warning" },
        { name: "Error", value: "#fca5a5", token: "--error" },
        { name: "Success", value: "#86efac", token: "--success" },
      ],
    },
    {
      title: "Borders",
      tokens: [
        { name: "Default", value: "#27272a", token: "--border-1" },
        { name: "Emphasis", value: "#3f3f46", token: "--border-2" },
      ],
    },
  ],
};

// ─── Spacing Scale ───────────────────────────────────────

const SPACING_SCALE = [
  { value: 4, tw: "1", label: "Icon gap, tight padding" },
  { value: 8, tw: "2", label: "Related items, inline spacing" },
  { value: 12, tw: "3", label: "Input padding, button icon gap" },
  { value: 16, tw: "4", label: "Group separation, compact cards" },
  { value: 24, tw: "6", label: "Card padding, content areas" },
  { value: 32, tw: "8", label: "Section separation" },
  { value: 48, tw: "12", label: "Major section breaks" },
  { value: 64, tw: "16", label: "Page-level rhythm" },
  { value: 96, tw: "24", label: "Hero spacing" },
];

export function SpacingBlock() {
  return (
    <div className="rounded-xl border border-[var(--border-1)] bg-[var(--bg-1)] p-4 my-3 space-y-2">
      <div className="text-[10px] font-mono text-[var(--text-muted)] uppercase tracking-wider mb-3">
        Spacing · 4px grid
      </div>
      {SPACING_SCALE.map((s) => (
        <div key={s.value} className="flex items-center gap-3">
          <div className="w-16 shrink-0 flex items-center">
            <div
              className="h-3 rounded-sm bg-[var(--accent)]"
              style={{ width: Math.min(s.value, 96), opacity: 0.15 + (s.value / 96) * 0.85 }}
            />
          </div>
          <code className="text-[11px] font-mono text-[var(--accent)] w-16 shrink-0">
            {s.value}px
          </code>
          <code className="text-[11px] font-mono text-[var(--text-muted)] w-10 shrink-0">
            {s.tw}
          </code>
          <span className="text-xs text-[var(--text-secondary)]">{s.label}</span>
        </div>
      ))}
    </div>
  );
}

// ─── Typography Scale ────────────────────────────────────

const TYPE_SCALE = [
  { size: "text-2xl", px: 24, label: "Page headings", weight: "700" },
  { size: "text-xl", px: 20, label: "Section titles", weight: "600" },
  { size: "text-lg", px: 18, label: "Sub-headings", weight: "600" },
  { size: "text-base", px: 16, label: "Primary body", weight: "400" },
  { size: "text-sm", px: 14, label: "Body, buttons, inputs", weight: "400" },
  { size: "text-xs", px: 12, label: "Captions, badges, labels", weight: "500" },
];

export function TypographyBlock() {
  return (
    <div className="rounded-xl border border-[var(--border-1)] bg-[var(--bg-1)] p-4 my-3 space-y-4">
      <div className="text-[10px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
        Typography · Inter + JetBrains Mono
      </div>
      {TYPE_SCALE.map((t) => (
        <div key={t.size} className="flex items-baseline gap-4">
          <span
            className="text-[var(--text-primary)] shrink-0"
            style={{ fontSize: t.px, fontWeight: t.weight, lineHeight: 1.2 }}
          >
            Aa
          </span>
          <div className="flex items-baseline gap-2 min-w-0">
            <code className="text-[11px] font-mono text-[var(--accent)]">{t.size}</code>
            <span className="text-[11px] font-mono text-[var(--text-muted)]">{t.px}px · {t.weight}</span>
            <span className="text-xs text-[var(--text-secondary)]">{t.label}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

// ─── Radii Scale ─────────────────────────────────────────

export function RadiiBlock() {
  const radii = [
    { name: "rounded-lg", px: 8, label: "Small elements" },
    { name: "rounded-xl", px: 12, label: "Cards, panels" },
    { name: "rounded-2xl", px: 16, label: "Modals, overlays" },
    { name: "rounded-full", px: "50%", label: "Avatars, pills" },
  ];

  return (
    <div className="rounded-xl border border-[var(--border-1)] bg-[var(--bg-1)] p-4 my-3">
      <div className="text-[10px] font-mono text-[var(--text-muted)] uppercase tracking-wider mb-4">
        Border Radius
      </div>
      <div className="flex items-end gap-4">
        {radii.map((r) => (
          <div key={r.name} className="flex flex-col items-center gap-2">
            <div
              className="w-14 h-14 border-2 border-[var(--accent)] bg-[var(--accent-bg)]"
              style={{ borderRadius: r.px }}
            />
            <code className="text-[10px] font-mono text-[var(--accent)]">{r.name}</code>
            <span className="text-[10px] text-[var(--text-muted)]">{r.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ─── Component Info Card ─────────────────────────────────

export function ComponentInfoBlock({ name, props, doList, dontList, example }) {
  return (
    <div className="rounded-xl border border-[var(--border-1)] bg-[var(--bg-1)] overflow-hidden my-3">
      {/* Header */}
      <div className="px-4 py-3 border-b border-[var(--border-1)] bg-[var(--bg-2)] flex items-center gap-3">
        <span className="text-sm font-semibold text-[var(--text-primary)]">{name}</span>
        <code className="text-[10px] font-mono text-[var(--text-muted)] bg-[var(--bg-0)] px-2 py-0.5 rounded">
          {props}
        </code>
      </div>

      {/* Rules */}
      <div className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <div className="text-[10px] font-mono text-[var(--accent)] uppercase tracking-wider mb-2">✓ Do</div>
          <ul className="space-y-1">
            {doList.map((r, i) => (
              <li key={i} className="text-xs text-[var(--text-secondary)] leading-relaxed flex gap-1.5">
                <span className="text-[var(--accent)] shrink-0">·</span>
                {r}
              </li>
            ))}
          </ul>
        </div>
        <div>
          <div className="text-[10px] font-mono text-[var(--error)] uppercase tracking-wider mb-2">✗ Don't</div>
          <ul className="space-y-1">
            {dontList.map((r, i) => (
              <li key={i} className="text-xs text-[var(--text-secondary)] leading-relaxed flex gap-1.5">
                <span className="text-[var(--error)] shrink-0">·</span>
                {r}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}

// ─── Token Lookup Map ────────────────────────────────────
// Flat map of every token for quick lookup by CSS variable name.

const ALL_TOKENS = {};
for (const group of COLOR_DATA.all) {
  for (const t of group.tokens) {
    ALL_TOKENS[t.token] = { ...t, category: group.title };
  }
}

/**
 * Extracts --token-name references from text and renders only those as swatches.
 */
export function MentionedTokensBlock({ text }) {
  if (!text) return null;

  // Find all --token-name patterns
  const tokenRegex = /--([\w-]+)/g;
  const mentioned = new Set();
  let match;
  while ((match = tokenRegex.exec(text)) !== null) {
    mentioned.add(`--${match[1]}`);
  }

  // Look up each mentioned token
  const found = [];
  for (const token of mentioned) {
    if (ALL_TOKENS[token]) {
      found.push(ALL_TOKENS[token]);
    }
  }

  if (found.length === 0) return null;

  // Group by category
  const groups = {};
  for (const t of found) {
    if (!groups[t.category]) groups[t.category] = [];
    groups[t.category].push(t);
  }

  return (
    <div className="rounded-xl border border-[var(--border-1)] bg-[var(--bg-1)] overflow-hidden my-3">
      {Object.entries(groups).map(([category, tokens]) => (
        <div key={category} className="p-3 border-b border-[var(--border-1)] last:border-b-0">
          <div className="text-[10px] font-mono text-[var(--text-muted)] uppercase tracking-wider mb-2">
            {category}
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {tokens.map((t) => (
              <Swatch key={t.token} {...t} />
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
