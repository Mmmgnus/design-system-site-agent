/**
 * Grove AI Web Worker — Gemma 4 E2B · Agentic Architecture
 *
 * Leverages Gemma 4's native function-calling protocol for a proper
 * agentic tool-use loop:
 *
 *   1. User asks question
 *   2. Model sees tools + full conversation history (including prior tool results)
 *   3. Model either:
 *      a) Outputs tool calls → worker executes → injects results → model continues
 *      b) Outputs a direct answer (no tools needed)
 *   4. Loop repeats until model produces a final text answer (max 3 rounds)
 *
 * No more:
 *   - Two-pass generation hack
 *   - Keyword regex fallbacks
 *   - Retry-on-uncertainty logic
 *   - Conversation amnesia between turns
 */
import {
  AutoProcessor,
  Gemma4ForConditionalGeneration,
  TextStreamer,
  InterruptableStoppingCriteria,
} from "@huggingface/transformers";

const MODEL_ID = "onnx-community/gemma-4-E2B-it-ONNX";
const MODEL_DTYPE = "q4f16";
const MAX_ANSWER_TOKENS = 1024;

// ─── Tool Definitions (OpenAI-compatible for Gemma 4) ────

const TOOLS = [
  {
    type: "function",
    function: {
      name: "get_component",
      description:
        "Get full usage rules, props, do/don't guidelines, composition patterns, and examples for a design system component. Call this whenever the user mentions or needs a specific component.",
      parameters: {
        type: "object",
        properties: {
          name: {
            type: "string",
            description: "Component name",
            enum: ["Button", "Badge", "Card", "Input", "Toggle", "Avatar"],
          },
        },
        required: ["name"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "get_tokens",
      description:
        "Get design token values for a category. Call for any question about colors, spacing, sizing, typography, or border radius.",
      parameters: {
        type: "object",
        properties: {
          category: {
            type: "string",
            description: "Token category",
            enum: ["colors", "spacing", "typography", "radii"],
          },
        },
        required: ["category"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "get_guidelines",
      description:
        "Get design guidelines. Use 'new-component' when building components not in the library (toast, alert, modal, popover, banner, etc.). Use other topics for general guidance.",
      parameters: {
        type: "object",
        properties: {
          topic: {
            type: "string",
            description: "Guideline topic",
            enum: [
              "accessibility",
              "principles",
              "layout",
              "new-component",
              "animation",
              "responsive",
            ],
          },
        },
        required: ["topic"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "get_pattern",
      description:
        "Get a complete page or section pattern with component composition, layout, and token usage. Use when the user wants to build a full page, section, or common UI pattern.",
      parameters: {
        type: "object",
        properties: {
          name: {
            type: "string",
            description: "Pattern name",
            enum: [
              "settings-page",
              "dashboard",
              "login-form",
              "user-profile",
              "data-table",
              "empty-state",
              "error-page",
              "navigation",
            ],
          },
        },
        required: ["name"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "review_code",
      description:
        "Review a snippet of JSX code against the design system guidelines. Call this when the user shares code and asks for feedback, review, or improvement suggestions.",
      parameters: {
        type: "object",
        properties: {
          code: {
            type: "string",
            description: "The JSX code to review",
          },
        },
        required: ["code"],
      },
    },
  },
];

// ─── Component Data ──────────────────────────────────────

const COMPONENT_DATA = {
  Button: {
    props:
      'variant: "primary" | "secondary" | "ghost" | "danger", size: "sm" | "md" | "lg", disabled: boolean, className: string',
    do: [
      "Use primary for the single most important action in a view",
      "Use secondary for supporting actions alongside a primary",
      "Use ghost for navigation or tertiary actions",
      "Use danger ONLY for irreversible destructive actions (delete, remove)",
      "Place primary action on the RIGHT in button groups",
      "Keep labels to 1-3 words describing the action",
    ],
    dont: [
      "NEVER use more than one primary button per view or form",
      "Don't use danger for cancelable actions — use secondary",
      "Don't disable buttons without explaining why (use tooltip/helper text)",
      "Don't use ghost for primary actions — they lack affordance",
    ],
    composition: [
      'Button group: <div className="flex gap-3 justify-end"><Button variant="secondary">Cancel</Button><Button variant="primary">Save</Button></div>',
      'Full-width in forms: <Button variant="primary" className="w-full">Sign in</Button>',
      'Icon + label: <Button variant="secondary"><Icon /> Export</Button>',
      "Danger with confirmation: pair with a secondary Cancel button, danger on the right",
    ],
    variants: {
      primary: { when: "The single most important action on a page or form", example: '<Button variant="primary">Save changes</Button>' },
      secondary: { when: "Supporting actions alongside primary, or standalone non-critical actions", example: '<Button variant="secondary">Cancel</Button>' },
      ghost: { when: "Tertiary actions, navigation, or actions inside already-styled containers", example: '<Button variant="ghost">View all</Button>' },
      danger: { when: "ONLY for irreversible destructive actions (delete account, remove permanently)", example: '<Button variant="danger">Delete account</Button>' },
    },
    responsive:
      "Buttons stack full-width on mobile (w-full), inline on desktop. Use flex-col sm:flex-row for button groups.",
    a11y: "focus-visible ring via outline-2 outline-offset-2 outline-[var(--accent)]. Disabled buttons need aria-disabled + tooltip explaining why. Icon-only buttons need aria-label.",
    example: `<div className="flex gap-3 justify-end">
  <Button variant="secondary">Cancel</Button>
  <Button variant="primary">Save changes</Button>
</div>`,
  },
  Badge: {
    props:
      'variant: "default" | "accent" | "info" | "warning" | "error", className: string',
    do: [
      "Use for status indicators, counts, and labels",
      "Keep text to 1-2 words",
      "Use semantic variants matching the meaning (info=informational, warning=caution, error=problem, accent=positive/active)",
    ],
    dont: [
      "NOT clickable — never use as buttons or links",
      "Don't stack more than 3 in a row",
      "Don't use accent for errors — use error variant",
    ],
    composition: [
      "Inside Card headers for status: <Card><div className='flex justify-between'><h3>Server</h3><Badge variant='accent'>Online</Badge></div></Card>",
      "Next to list items: <div className='flex justify-between'><span>API v2</span><Badge variant='warning'>Deprecated</Badge></div>",
      "Count indicators: <Badge variant='default'>12 items</Badge>",
    ],
    responsive: "Badge text is always small (text-xs). No responsive changes needed.",
    a11y: "Purely visual — ensure the status is also communicated via text or aria-label on the parent. Don't rely on color alone.",
    example: `<div className="flex items-center justify-between">
  <span>API Server</span>
  <Badge variant="accent">Active</Badge>
</div>`,
  },
  Card: {
    props: "className: string",
    do: [
      "Use to group related content into a visual unit",
      "Default surface: --bg-1, padding: p-6 (24px), rounded-xl, border --border-1",
      "Nest with --bg-2 for inner cards (max 2 levels deep)",
      "One topic per card — don't mix unrelated content",
    ],
    dont: [
      "Don't nest more than 2 levels deep",
      "Don't mix padding sizes in same view",
      "Don't use Card for full-width banners — use a div with appropriate tokens",
    ],
    composition: [
      "Stat card: Card > metric label (text-xs muted uppercase) + large number (text-2xl bold) + Badge for trend",
      "List card: Card > heading + stacked items with border-b border-[var(--border-1)] between",
      "Profile card: Card > Avatar + name + role + action buttons",
      "Dashboard grid: grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 > Card items",
    ],
    responsive: "Cards are full-width on mobile, grid on desktop. Reduce padding to p-4 on very small screens if needed.",
    a11y: "Use semantic HTML inside cards (<h3> for title, <p> for description). Cards are not interactive by default — if clickable, add role='link' or wrap in <a>.",
    example: `<Card>
  <div className="text-xs text-[var(--text-muted)] uppercase tracking-wider mb-1">Users</div>
  <div className="text-2xl font-bold text-[var(--text-primary)]">12,847</div>
  <Badge variant="accent" className="mt-2">+14%</Badge>
</Card>`,
  },
  Input: {
    props:
      "label: string, placeholder: string, value: string, onChange: function, type: string, className: string",
    do: [
      "ALWAYS provide a visible label above the input",
      "Use placeholder for example values only, not as labels",
      "Use correct type (email, password, number, tel)",
      "Show validation errors below in --error color with a ⚠ icon",
      "Group related inputs with gap-4 (16px)",
      "Max width: max-w-sm for short fields (name, email), max-w-md for long fields (address, bio)",
    ],
    dont: [
      "NEVER use placeholder as the only label",
      "Don't make inputs wider than needed",
      "Don't use raw <input> — always use <Input> component",
    ],
    composition: [
      "Login form: form > space-y-4 > Input(email) + Input(password) + Button(primary, w-full)",
      "Inline fields: grid grid-cols-2 gap-4 > Input(first name) + Input(last name)",
      "Search: Input with type='search' + ghost Button with search icon",
      "With error: Input + <p className='text-xs text-[var(--error)] mt-1'>⚠ Email is required</p>",
    ],
    responsive: "Inputs are full-width on mobile. Multi-column layouts collapse to single column: grid-cols-1 sm:grid-cols-2.",
    a11y: "Label is automatically associated. Error messages need aria-describedby. Required fields should use aria-required='true'. Don't use color alone for errors.",
    example: `<form className="space-y-4 max-w-sm">
  <Input label="Email" type="email" placeholder="you@company.com" />
  <Input label="Password" type="password" placeholder="••••••••" />
  <Button variant="primary" className="w-full">Sign in</Button>
</form>`,
  },
  Toggle: {
    props: "checked: boolean, onChange: function, label: string",
    do: [
      "Use for binary settings that take effect immediately (no save needed)",
      "Always provide a label (placed to the right)",
      "Group related toggles inside a Card with gap-3 between",
    ],
    dont: [
      "Don't use when form has a submit button — use checkbox instead",
      "Don't use for multi-option selections — use radio/select",
      "Don't change label wording dynamically based on state",
    ],
    composition: [
      "Settings group: Card > h3 heading + space-y-3 > multiple Toggles",
      "With description: Toggle + <p className='text-xs text-[var(--text-muted)] ml-[52px]'>Description text</p>",
      "Feature flag list: Card > list of Toggle rows with border-b separators",
    ],
    responsive: "Toggle size is fixed. Label wraps naturally. No responsive changes needed.",
    a11y: "Uses role='switch' and aria-checked automatically. Label is associated. Keyboard: Space to toggle, Tab to focus.",
    example: `<Card>
  <h3 className="text-sm font-semibold mb-4">Notifications</h3>
  <div className="space-y-3">
    <Toggle checked={true} onChange={fn} label="Email notifications" />
    <Toggle checked={false} onChange={fn} label="Push notifications" />
    <Toggle checked={true} onChange={fn} label="Weekly digest" />
  </div>
</Card>`,
  },
  Avatar: {
    props: 'name: string, size: "sm" | "md" | "lg", className: string',
    do: [
      "name prop auto-generates initials (first letter of each word)",
      "sm=28px for lists/tables, md=36px for cards/comments, lg=48px for profiles",
      "Always pair with the person's text name nearby for clarity",
    ],
    dont: [
      "Don't use for non-person entities — use icons instead",
      "Don't show more than 5 in a stack — use '+N more' overflow",
    ],
    composition: [
      "User row: flex items-center gap-3 > Avatar(sm) + div(name + email)",
      "Comment: flex items-start gap-3 > Avatar(md) + div(name + timestamp + text)",
      "Avatar stack: flex -space-x-2 > multiple Avatars with ring-2 ring-[var(--bg-0)]",
      "Profile header: Avatar(lg) + div(name text-xl + role text-muted)",
    ],
    responsive: "Use sm size in compact lists on mobile, md in cards, lg only in profile views.",
    a11y: "Rendered as a decorative element. The adjacent text name is the accessible label. If avatar is the only identifier, add aria-label.",
    example: `<div className="flex items-center gap-3">
  <Avatar name="Jane Doe" size="md" />
  <div>
    <div className="text-sm font-medium text-[var(--text-primary)]">Jane Doe</div>
    <div className="text-xs text-[var(--text-muted)]">jane@company.com</div>
  </div>
</div>`,
  },
};

// ─── Token Data ──────────────────────────────────────────

const TOKEN_DATA = {
  colors: {
    surfaces:
      "--bg-0 #09090b (page background), --bg-1 #111113 (cards/panels), --bg-2 #19191d (elevated surfaces, nested cards), --bg-3 #222228 (hover states). Use max 3 levels of surface depth in a single view.",
    text: "--text-primary #fafafa (headings, important content), --text-secondary #a1a1aa (body text, descriptions), --text-muted #71717a (captions, placeholders, metadata). Never use pure white (#fff) for body text.",
    accent:
      "--accent #86efac (primary actions, active states), --accent-dim #4ade80 (hover on accent elements), --accent-bg rgba(134,239,172,0.08) (subtle accent backgrounds), --accent-border rgba(134,239,172,0.2) (accent element borders). Limit accent usage to 1-2 elements per view for visual hierarchy.",
    semantic:
      "--info #93c5fd (informational, blue), --warning #fcd34d (caution, yellow), --error #fca5a5 (problems, red), --success #86efac (positive, green). Always pair semantic colors with an icon AND text — never color alone.",
    borders:
      "--border-1 #27272a (default borders, dividers), --border-2 #3f3f46 (emphasis borders, hover states, interactive elements).",
  },
  spacing: `Spacing uses a strict 4px base grid. Here is how to decide spacing:

INSIDE small components (badge, button, toast, alert, tag, chip):
  padding: p-2 (8px) compact, p-3 (12px) default, p-4 (16px) comfortable
  gap between icon and text: gap-2 (8px) or gap-3 (12px)

INSIDE medium components (card, dialog, popover, form group, panel):
  padding: p-4 (16px) compact, p-6 (24px) default
  gap between child elements: gap-3 (12px) tight, gap-4 (16px) default

BETWEEN components:
  related items (label+input, icon+text): gap-1 (4px) to gap-2 (8px)
  group of related items (form fields, list items): gap-4 (16px)
  distinct sections within a page area: gap-6 (24px) to gap-8 (32px)
  major page-level sections: gap-12 (48px) to gap-24 (96px)

SCALE REFERENCE:
  4px  = gap-1   — tightest (label-to-input)
  8px  = gap-2   — inline spacing, icon gaps
  12px = gap-3   — default small component padding
  16px = gap-4   — group separation, compact cards
  24px = gap-6   — card padding, section content
  32px = gap-8   — section separation
  48px = gap-12  — major section breaks
  64px = gap-16  — page-level rhythm
  96px = gap-24  — hero spacing

RULES:
- Stay on the 4px grid. No arbitrary values like 5px, 10px, 15px.
- Components never set their own outer margins — the parent decides via gap.
- Consistent padding within the same view: if one card uses p-6, all cards use p-6.`,

  typography: `Font families:
- Inter (weights 300-700) for all UI text
- JetBrains Mono (weights 400-500) for code, tokens, technical values

Scale:
  text-xs   = 12px — captions, badges, labels, metadata (weight 500)
  text-sm   = 14px — body text, buttons, inputs, descriptions (weight 400)
  text-base = 16px — primary body, emphasized descriptions (weight 400)
  text-lg   = 18px — sub-headings, card titles (weight 600)
  text-xl   = 20px — section titles (weight 600)
  text-2xl  = 24px — page headings (weight 700)

Rules:
- Headings: weight 600-700, text-[var(--text-primary)]
- Body: weight 400, text-[var(--text-secondary)]
- Captions/labels: weight 500, text-[var(--text-muted)], uppercase + tracking-wider for section labels
- Max line length: 65-75 characters for readability (max-w-prose)
- Line height: leading-relaxed for body, leading-tight for headings
- Code snippets: font-mono text-[11px] for inline, text-sm for code blocks`,

  radii: `Border radius tokens:
  rounded-md  = 6px  — small inline elements (badges, chips, tags)
  rounded-lg  = 8px  — medium elements (buttons, inputs, toasts, alerts)
  rounded-xl  = 12px — cards, panels, popovers
  rounded-2xl = 16px — modals, dialogs, large overlays
  rounded-full = 50% — avatars, pills, circular buttons

Rules:
- Consistent radius within a component: all cards in a view use the same radius.
- Nested elements use smaller radius: card (rounded-xl) > inner element (rounded-lg).
- Interactive elements (buttons, inputs) use rounded-lg.
- Decorative elements can use rounded-full for pills/circles.`,
};

// ─── Guideline Data ──────────────────────────────────────

const GUIDELINE_DATA = {
  accessibility: `Accessibility guidelines:

FOCUS:
- All interactive elements must have visible focus indicators
- Use: focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]
- Never remove focus outlines — only style them

CONTRAST:
- Body text: minimum 4.5:1 contrast ratio (WCAG AA)
- Large text (18px+ or 14px bold+): minimum 3:1
- All our token combinations meet these ratios by default

TOUCH TARGETS:
- Mobile: minimum 44×44px touch target
- Desktop: minimum 32×32px click target
- Use padding to increase target size without changing visual size

COLOR:
- Color must NEVER be the sole indicator of state
- Always pair with text label, icon, or pattern
- Error states: red color + ⚠ icon + error message text

LABELS:
- All inputs must have visible labels (not just placeholders)
- Icon-only buttons need aria-label
- Decorative images need aria-hidden="true"

KEYBOARD:
- All functionality must be operable with keyboard alone
- Tab order follows visual order (no tabindex > 0)
- Escape closes modals/popovers
- Enter/Space activates buttons and toggles`,

  principles: `Design principles:

1. CLARITY — Every element has an obvious purpose. Use plain language. One primary action per view. If users have to guess, simplify.

2. CONSISTENCY — Always use design tokens, never hardcode values. Same component same rules everywhere. If a pattern exists, use it.

3. ACCESSIBLE FIRST — Accessibility is not an afterthought. Every component ships with proper ARIA, focus management, and keyboard support. Test with screen readers.

4. COMPOSABLE — Small, focused components that combine well. Prefer composition over configuration. Keep props under 5. If a component needs many props, split it.

5. MINIMAL — Show only what's needed. Progressive disclosure for complexity. Empty states are designed. Loading states are designed. Error states are designed.

6. TOKEN-DRIVEN — All visual decisions flow from tokens (colors, spacing, typography, radii). This ensures consistency and makes theming possible. Never use arbitrary values.`,

  layout: `Layout guidelines:

CONTENT:
- Main content: max-w-4xl (896px) centered with mx-auto px-6
- Narrow content (forms, articles): max-w-2xl (672px)
- Wide content (dashboards, tables): max-w-6xl (1152px) or full-width

HEADER:
- Height: h-14 (56px)
- Background: bg-[var(--bg-0)]/80 with backdrop-blur-xl
- Sticky: sticky top-0 z-40
- Border bottom: border-b border-[var(--border-1)]

GRID:
- Responsive: grid-cols-1 sm:grid-cols-2 lg:grid-cols-3
- Gap: gap-4 (16px) for cards, gap-6 (24px) for sections
- Use flex for single-row layouts, grid for multi-column

SIDEBAR:
- Width: 240-280px fixed
- Background: bg-[var(--bg-1)]
- Border right: border-r border-[var(--border-1)]
- Navigation items: py-2 px-3, text-sm, rounded-lg hover:bg-[var(--bg-2)]

PAGE STRUCTURE:
- Header (sticky) → Main (flex-1 overflow-y-auto) → Footer (optional)
- Sidebar layouts: flex > aside (fixed width) + main (flex-1)
- Mobile: sidebar becomes a sheet/drawer, hamburger menu in header`,

  "new-component": `Building a NEW component not in the library (toast, alert, banner, modal, popover, etc.):

STRUCTURE:
- Use flex with items-start (for multi-line) or items-center (for single-line)
- Icon (16-20px) + text content in a div
- Optional dismiss button on the right

TOKENS:
- Background: --bg-2 for neutral overlays, or semantic 10% opacity (e.g. bg-red-500/10)
- Text: --text-primary for title, --text-secondary for description
- Border: --border-1 default, or semantic 20% opacity (e.g. border-red-500/20)
- Radius: rounded-lg (8px) for toasts/alerts, rounded-2xl (16px) for modals
- Shadow: shadow-lg for floating elements (toasts, popovers, dropdowns)

SPACING:
- Padding: p-3 (12px) compact, p-4 (16px) default
- Icon-to-text gap: gap-3 (12px)
- Title-to-description gap: gap-1 (4px)
- Actions below content: mt-3 (12px)

SEMANTIC VARIANTS:
- Info:    bg-blue-500/10,   border-blue-500/20,   icon/title text-[var(--info)]
- Warning: bg-yellow-500/10, border-yellow-500/20, icon/title text-[var(--warning)]
- Error:   bg-red-500/10,    border-red-500/20,    icon/title text-[var(--error)]
- Success: bg-[var(--accent-bg)], border-[var(--accent-border)], icon/title text-[var(--accent)]

MODALS:
- Overlay: fixed inset-0 bg-black/60 backdrop-blur-sm z-50
- Panel: bg-[var(--bg-1)] rounded-2xl p-6, max-w-md mx-auto, shadow-2xl
- Close: top-right button with aria-label="Close", Escape key support
- Focus trap: first focusable element on open, return focus on close

ACCESSIBILITY:
- Toasts/alerts: role="alert" or role="status"
- Modals: role="dialog" aria-modal="true" aria-labelledby
- Dismiss buttons: aria-label="Dismiss" or aria-label="Close"
- Include text message, not just color/icon`,

  animation: `Animation and transition guidelines:

PRINCIPLES:
- Animations serve a purpose: guide attention, show relationships, provide feedback
- Never animate for decoration — every animation should be removable without losing meaning
- Respect prefers-reduced-motion: wrap in @media (prefers-reduced-motion: no-preference)

DURATIONS:
- Micro interactions (hover, focus, toggle): 150-200ms
- Enter/appear (fade in, slide in): 200-300ms
- Exit/disappear: 150-200ms (exits are faster than enters)
- Page transitions: 300-400ms

EASING:
- Enter: ease-out (fast start, gentle stop)
- Exit: ease-in (gentle start, fast end)
- Movement: ease-in-out
- Spring/bounce: only for playful micro-interactions

COMMON PATTERNS:
- Fade in: opacity 0→1, duration-200, ease-out
- Slide up: translateY(8px)→0 + opacity 0→1, duration-300, ease-out
- Scale in (popovers): scale(0.95)→1 + opacity 0→1, duration-200, ease-out
- Toast enter: slide from edge + fade, duration-300
- Toast exit: fade + slide, duration-200

TAILWIND:
- transition-colors for hover/focus states (color changes only, fast)
- transition-all for combined transforms (use sparingly)
- animate-pulse for loading indicators
- animate-bounce sparingly for attention`,

  responsive: `Responsive design guidelines:

BREAKPOINTS (Tailwind defaults):
- sm: 640px  — landscape phones, small tablets
- md: 768px  — tablets
- lg: 1024px — laptops, small desktops
- xl: 1280px — desktops

MOBILE-FIRST:
- Default styles are for mobile
- Add complexity at larger breakpoints: grid-cols-1 sm:grid-cols-2 lg:grid-cols-3

PATTERNS:
- Navigation: bottom tab bar on mobile, sidebar on desktop
- Cards: single column → 2 columns → 3 columns
- Forms: full-width on mobile, max-w-sm/md on desktop
- Tables: horizontal scroll on mobile, or convert to card list
- Modals: full-screen sheet on mobile, centered dialog on desktop
- Button groups: stack vertically on mobile (flex-col), inline on desktop (flex-row)

SPACING:
- Reduce page padding on mobile: px-4 sm:px-6
- Card padding: p-4 on mobile, p-6 on desktop
- Section gaps: gap-8 on mobile, gap-12 on desktop

TYPOGRAPHY:
- Headings scale down on mobile: text-xl sm:text-2xl
- Body text stays consistent (text-sm or text-base)

TOUCH:
- Minimum 44px tap targets on mobile
- Increase padding on interactive elements for mobile`,
};

// ─── Pattern Data ────────────────────────────────────────

const PATTERN_DATA = {
  "settings-page": {
    description: "A settings page with grouped toggle switches in cards",
    components: ["Card", "Toggle", "Button"],
    tokens: ["spacing", "typography"],
    example: `<div className="max-w-2xl mx-auto space-y-6">
  <h1 className="text-2xl font-bold text-[var(--text-primary)]">Settings</h1>

  <Card>
    <h2 className="text-sm font-semibold text-[var(--text-primary)] mb-4">Notifications</h2>
    <div className="space-y-3">
      <Toggle checked={true} label="Email notifications" />
      <Toggle checked={false} label="Push notifications" />
      <Toggle checked={true} label="Weekly digest" />
    </div>
  </Card>

  <Card>
    <h2 className="text-sm font-semibold text-[var(--text-primary)] mb-4">Privacy</h2>
    <div className="space-y-3">
      <Toggle checked={true} label="Profile visible to team" />
      <Toggle checked={false} label="Show activity status" />
    </div>
  </Card>

  <div className="flex justify-end gap-3">
    <Button variant="secondary">Cancel</Button>
    <Button variant="primary">Save changes</Button>
  </div>
</div>`,
  },
  dashboard: {
    description: "A dashboard with stat cards, a chart placeholder, and a recent items list",
    components: ["Card", "Badge", "Avatar"],
    tokens: ["spacing", "colors", "typography"],
    example: `<div className="max-w-6xl mx-auto space-y-8">
  <h1 className="text-2xl font-bold text-[var(--text-primary)]">Dashboard</h1>

  {/* Stat cards */}
  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
    <Card>
      <div className="text-xs text-[var(--text-muted)] uppercase tracking-wider mb-1">Users</div>
      <div className="text-2xl font-bold text-[var(--text-primary)]">12,847</div>
      <Badge variant="accent" className="mt-2">+14%</Badge>
    </Card>
    <Card>
      <div className="text-xs text-[var(--text-muted)] uppercase tracking-wider mb-1">Revenue</div>
      <div className="text-2xl font-bold text-[var(--text-primary)]">$48.2k</div>
      <Badge variant="accent" className="mt-2">+8.3%</Badge>
    </Card>
    <Card>
      <div className="text-xs text-[var(--text-muted)] uppercase tracking-wider mb-1">Orders</div>
      <div className="text-2xl font-bold text-[var(--text-primary)]">1,293</div>
      <Badge variant="warning" className="mt-2">-2.1%</Badge>
    </Card>
    <Card>
      <div className="text-xs text-[var(--text-muted)] uppercase tracking-wider mb-1">Uptime</div>
      <div className="text-2xl font-bold text-[var(--text-primary)]">99.9%</div>
      <Badge variant="accent" className="mt-2">Healthy</Badge>
    </Card>
  </div>

  {/* Recent activity */}
  <Card>
    <h2 className="text-sm font-semibold text-[var(--text-primary)] mb-4">Recent activity</h2>
    <div className="space-y-3">
      <div className="flex items-center gap-3">
        <Avatar name="Jane Doe" size="sm" />
        <div className="flex-1 text-sm text-[var(--text-secondary)]">Jane Doe deployed v2.4.1</div>
        <span className="text-xs text-[var(--text-muted)]">2m ago</span>
      </div>
      <div className="flex items-center gap-3">
        <Avatar name="Alex Kim" size="sm" />
        <div className="flex-1 text-sm text-[var(--text-secondary)]">Alex Kim merged PR #847</div>
        <span className="text-xs text-[var(--text-muted)]">15m ago</span>
      </div>
    </div>
  </Card>
</div>`,
  },
  "login-form": {
    description: "A centered login form with email, password, and submit button",
    components: ["Card", "Input", "Button"],
    tokens: ["spacing", "typography"],
    example: `<div className="min-h-screen flex items-center justify-center bg-[var(--bg-0)]">
  <Card className="w-full max-w-sm">
    <div className="text-center mb-6">
      <h1 className="text-xl font-semibold text-[var(--text-primary)]">Welcome back</h1>
      <p className="text-sm text-[var(--text-muted)] mt-1">Sign in to your account</p>
    </div>
    <form className="space-y-4">
      <Input label="Email" type="email" placeholder="you@company.com" />
      <Input label="Password" type="password" placeholder="••••••••" />
      <Button variant="primary" className="w-full">Sign in</Button>
    </form>
    <p className="text-xs text-[var(--text-muted)] text-center mt-4">
      Don't have an account? <a className="text-[var(--accent)]">Sign up</a>
    </p>
  </Card>
</div>`,
  },
  "user-profile": {
    description: "A user profile page with avatar, info, and settings",
    components: ["Card", "Avatar", "Badge", "Button", "Toggle"],
    tokens: ["spacing", "typography"],
    example: `<div className="max-w-2xl mx-auto space-y-6">
  {/* Profile header */}
  <Card>
    <div className="flex items-center gap-4">
      <Avatar name="Jane Doe" size="lg" />
      <div className="flex-1">
        <h1 className="text-xl font-semibold text-[var(--text-primary)]">Jane Doe</h1>
        <p className="text-sm text-[var(--text-muted)]">jane@company.com</p>
        <div className="flex gap-2 mt-2">
          <Badge variant="accent">Admin</Badge>
          <Badge variant="default">Engineering</Badge>
        </div>
      </div>
      <Button variant="secondary">Edit profile</Button>
    </div>
  </Card>

  {/* Preferences */}
  <Card>
    <h2 className="text-sm font-semibold text-[var(--text-primary)] mb-4">Preferences</h2>
    <div className="space-y-3">
      <Toggle checked={true} label="Email notifications" />
      <Toggle checked={false} label="Two-factor authentication" />
    </div>
  </Card>

  {/* Danger zone */}
  <Card className="border-red-500/20">
    <h2 className="text-sm font-semibold text-[var(--error)] mb-2">Danger zone</h2>
    <p className="text-sm text-[var(--text-muted)] mb-4">Permanently delete your account and all data.</p>
    <Button variant="danger">Delete account</Button>
  </Card>
</div>`,
  },
  "data-table": {
    description: "A data table with headers, rows, badges, and actions",
    components: ["Card", "Badge", "Avatar", "Button"],
    tokens: ["spacing", "typography", "colors"],
    example: `<Card className="overflow-hidden p-0">
  <div className="px-6 py-4 border-b border-[var(--border-1)] flex items-center justify-between">
    <h2 className="text-sm font-semibold text-[var(--text-primary)]">Team members</h2>
    <Button variant="primary" size="sm">Add member</Button>
  </div>
  <table className="w-full">
    <thead>
      <tr className="border-b border-[var(--border-1)]">
        <th className="text-left text-xs text-[var(--text-muted)] font-medium uppercase tracking-wider px-6 py-3">Name</th>
        <th className="text-left text-xs text-[var(--text-muted)] font-medium uppercase tracking-wider px-6 py-3">Role</th>
        <th className="text-left text-xs text-[var(--text-muted)] font-medium uppercase tracking-wider px-6 py-3">Status</th>
        <th className="px-6 py-3"></th>
      </tr>
    </thead>
    <tbody>
      <tr className="border-b border-[var(--border-1)]">
        <td className="px-6 py-3">
          <div className="flex items-center gap-3">
            <Avatar name="Jane Doe" size="sm" />
            <span className="text-sm text-[var(--text-primary)]">Jane Doe</span>
          </div>
        </td>
        <td className="px-6 py-3 text-sm text-[var(--text-secondary)]">Admin</td>
        <td className="px-6 py-3"><Badge variant="accent">Active</Badge></td>
        <td className="px-6 py-3 text-right"><Button variant="ghost" size="sm">Edit</Button></td>
      </tr>
    </tbody>
  </table>
</Card>`,
  },
  "empty-state": {
    description: "An empty state with illustration placeholder, message, and action",
    components: ["Button"],
    tokens: ["spacing", "typography", "colors"],
    example: `<div className="flex flex-col items-center justify-center py-24 text-center">
  <div className="text-5xl mb-4">📭</div>
  <h2 className="text-lg font-semibold text-[var(--text-primary)] mb-2">No messages yet</h2>
  <p className="text-sm text-[var(--text-muted)] max-w-sm mb-6">
    When you receive messages, they'll appear here. Start a conversation to get going.
  </p>
  <Button variant="primary">New message</Button>
</div>`,
  },
  "error-page": {
    description: "A full-page error state (404, 500, etc.)",
    components: ["Button"],
    tokens: ["spacing", "typography", "colors"],
    example: `<div className="min-h-screen flex items-center justify-center bg-[var(--bg-0)]">
  <div className="text-center space-y-4 max-w-sm">
    <div className="text-6xl font-bold text-[var(--text-muted)]">404</div>
    <h1 className="text-xl font-semibold text-[var(--text-primary)]">Page not found</h1>
    <p className="text-sm text-[var(--text-muted)]">
      The page you're looking for doesn't exist or has been moved.
    </p>
    <div className="flex gap-3 justify-center pt-2">
      <Button variant="secondary">Go back</Button>
      <Button variant="primary">Home</Button>
    </div>
  </div>
</div>`,
  },
  navigation: {
    description: "A sidebar navigation with header, nav items, and user section",
    components: ["Avatar", "Badge"],
    tokens: ["spacing", "colors", "typography"],
    example: `<aside className="w-64 h-screen bg-[var(--bg-1)] border-r border-[var(--border-1)] flex flex-col">
  {/* Logo */}
  <div className="h-14 flex items-center px-4 border-b border-[var(--border-1)]">
    <span className="text-sm font-semibold text-[var(--text-primary)]">🌿 Grove</span>
  </div>

  {/* Nav items */}
  <nav className="flex-1 p-3 space-y-1">
    <a className="flex items-center gap-3 px-3 py-2 rounded-lg bg-[var(--accent-bg)] text-[var(--accent)] text-sm font-medium">
      Dashboard
    </a>
    <a className="flex items-center gap-3 px-3 py-2 rounded-lg text-[var(--text-secondary)] text-sm hover:bg-[var(--bg-2)] transition-colors">
      Projects
      <Badge variant="default" className="ml-auto">12</Badge>
    </a>
    <a className="flex items-center gap-3 px-3 py-2 rounded-lg text-[var(--text-secondary)] text-sm hover:bg-[var(--bg-2)] transition-colors">
      Settings
    </a>
  </nav>

  {/* User section */}
  <div className="p-3 border-t border-[var(--border-1)]">
    <div className="flex items-center gap-3 px-3 py-2">
      <Avatar name="Jane Doe" size="sm" />
      <div className="flex-1 min-w-0">
        <div className="text-sm font-medium text-[var(--text-primary)] truncate">Jane Doe</div>
        <div className="text-xs text-[var(--text-muted)] truncate">jane@company.com</div>
      </div>
    </div>
  </div>
</aside>`,
  },
};

// ─── Tool Execution ──────────────────────────────────────

/**
 * Normalize tool arguments. The model (E2B, 2.3B params) sometimes:
 * - Uses wrong param keys (name instead of category)
 * - Hallucates values not in the enum
 * - Passes the query as the arg value
 */
function normalizeArgs(toolName, args) {
  const normalized = { ...args };

  if (toolName === "get_tokens") {
    // Accept any key as category (model sometimes uses "name", "type", "topic", etc.)
    let raw = normalized.category || normalized.name || normalized.type || normalized.topic || Object.values(normalized)[0] || "";
    raw = String(raw).toLowerCase();

    // Map common model hallucinations and vague queries to valid categories
    const CATEGORY_MAP = {
      colors: "colors", color: "colors", colour: "colors", palette: "colors", theme: "colors",
      spacing: "spacing", space: "spacing", gap: "spacing", padding: "spacing", margin: "spacing", size: "spacing", sizing: "spacing",
      typography: "typography", type: "typography", font: "typography", text: "typography", fonts: "typography",
      radii: "radii", radius: "radii", rounded: "radii", corners: "radii", border_radius: "radii",
    };

    const mapped = CATEGORY_MAP[raw];
    if (mapped) {
      normalized.category = mapped;
    } else {
      // Vague or compound query like "interactive_controls", "buttons", "form_elements"
      // Return all relevant categories — the model asked broadly
      normalized.category = "__all__";
      normalized._query = raw;
    }
  }

  if (toolName === "get_component") {
    // Accept category/topic as name (model mixes up param keys)
    normalized.name = normalized.name || normalized.category || normalized.component || Object.values(normalized)[0] || "";
  }

  if (toolName === "get_guidelines") {
    // Accept name/category as topic
    normalized.topic = normalized.topic || normalized.name || normalized.category || Object.values(normalized)[0] || "";
  }

  if (toolName === "get_pattern") {
    normalized.name = normalized.name || normalized.pattern || normalized.type || Object.values(normalized)[0] || "";
  }

  return normalized;
}

function executeTool(name, rawArgs) {
  const args = normalizeArgs(name, rawArgs);

  switch (name) {
    case "get_component": {
      const componentName = args.name;
      const componentNames = Object.keys(COMPONENT_DATA);
      const match = componentNames.find(
        (c) => c.toLowerCase() === componentName.toLowerCase()
      );
      const data = match ? COMPONENT_DATA[match] : null;
      const n = match || componentName;
      if (!data)
        return {
          text: `Unknown component "${componentName}". Available: ${componentNames.join(", ")}`,
          blocks: [],
        };

      // Tool text focuses on what the model should SYNTHESIZE into its answer.
      // The do/don't rules and props are rendered visually by ContentBlocks — don't repeat them.
      const variantText = data.variants
        ? Object.entries(data.variants)
            .map(([v, info]) => `• ${v}: ${info.when}\n  ${info.example}`)
            .join("\n")
        : "";

      return {
        text: `## ${n}
Props: ${data.props}
${variantText ? `\nVariants (show each as JSX):\n${variantText}\n` : ""}
Composition patterns (show these as JSX):
${data.composition.map((p) => `• ${p}`).join("\n")}

Key example:
\`\`\`jsx
${data.example}
\`\`\`

Responsive: ${data.responsive}
Accessibility: ${data.a11y}

INSTRUCTION: The UI already shows the props and do/don't rules as a visual card. Do NOT repeat them. Instead, show practical JSX examples demonstrating each variant or composition pattern. Lead with code.`,
        blocks: [
          {
            type: "component",
            name: n,
            props: data.props,
            doList: data.do,
            dontList: data.dont,
          },
        ],
      };
    }

    case "get_tokens": {
      const category = args.category;

      // Handle broad/vague queries by returning all categories
      if (category === "__all__") {
        const c = TOKEN_DATA.colors;
        const allText = [
          `Color tokens:\nSurfaces: ${c.surfaces}\nText: ${c.text}\nAccent: ${c.accent}\nSemantic: ${c.semantic}\nBorders: ${c.borders}`,
          TOKEN_DATA.spacing,
          TOKEN_DATA.typography,
          TOKEN_DATA.radii,
        ].join("\n\n---\n\n");

        return {
          text: `All design tokens for "${args._query || "general"}":\n\n${allText}\n\nINSTRUCTION: The user asked a broad question. Focus on the tokens most relevant to their query. Show practical JSX examples.`,
          blocks: [
            { type: "tokens", category: "colors" },
            { type: "tokens", category: "spacing" },
            { type: "tokens", category: "radii" },
          ],
        };
      }

      if (category === "colors") {
        const c = TOKEN_DATA.colors;
        return {
          text: `Color tokens (the UI shows swatches — don't list hex values, instead explain WHEN to use each):
Surfaces: ${c.surfaces}
Text: ${c.text}
Accent: ${c.accent}
Semantic: ${c.semantic}
Borders: ${c.borders}

INSTRUCTION: The UI already shows color swatches visually. Explain when to use which color category, show practical JSX examples using var(--token-name), don't list hex values.`,
          blocks: [{ type: "tokens", category: "colors" }],
        };
      }
      const data = TOKEN_DATA[category];
      if (!data)
        return {
          text: `Unknown category "${category}". Available: colors, spacing, typography, radii`,
          blocks: [],
        };
      return {
        text: `${typeof data === "string" ? data : JSON.stringify(data)}

INSTRUCTION: The UI already shows this scale visually. Focus on practical guidance — when to use which value, show JSX examples. Don't just list the values.`,
        blocks: [{ type: "tokens", category }],
      };
    }

    case "get_guidelines": {
      const topic = args.topic;
      const data = GUIDELINE_DATA[topic];
      if (!data)
        return {
          text: `Unknown guideline "${topic}". Available: ${Object.keys(GUIDELINE_DATA).join(", ")}`,
          blocks: [],
        };
      return { text: data, blocks: [] };
    }

    case "get_pattern": {
      const patternName = args.name;
      const data = PATTERN_DATA[patternName];
      if (!data)
        return {
          text: `Unknown pattern "${patternName}". Available: ${Object.keys(PATTERN_DATA).join(", ")}`,
          blocks: [],
        };
      return {
        text: `## Pattern: ${patternName}\n${data.description}\nComponents used: ${data.components.join(", ")}\nTokens used: ${data.tokens.join(", ")}\n\nExample:\n\`\`\`jsx\n${data.example}\n\`\`\``,
        blocks: [],
      };
    }

    case "review_code": {
      const code = args.code || "";
      const issues = [];

      // Check for raw HTML elements that should be Grove components
      if (/<button[\s>]/i.test(code) && !/<Button[\s>]/.test(code))
        issues.push(
          "❌ Uses raw <button> — use <Button> component instead for consistent styling and accessibility"
        );
      if (/<input[\s/>]/i.test(code) && !/<Input[\s>]/.test(code) && /label/i.test(code))
        issues.push(
          "❌ Uses raw <input> — use <Input> component instead (includes label association)"
        );

      // Check for hardcoded colors
      if (/#[0-9a-f]{3,8}/i.test(code) && !/var\(--/.test(code))
        issues.push(
          "⚠️ Contains hardcoded hex colors — use CSS custom properties (--bg-0, --text-primary, etc.)"
        );

      // Check for hardcoded spacing
      if (/\b(margin|padding|gap):\s*\d+px/.test(code))
        issues.push(
          "⚠️ Contains hardcoded pixel spacing — use Tailwind spacing utilities on the 4px grid"
        );

      // Check for missing labels
      if (/<Input/i.test(code) && !/label/i.test(code))
        issues.push(
          "❌ Input without a label prop — all inputs must have visible labels"
        );

      // Check for multiple primary buttons
      const primaryCount = (code.match(/variant="primary"|variant='primary'/g) || []).length;
      if (primaryCount > 1)
        issues.push(
          "❌ Multiple primary buttons in one view — use only ONE primary action per view"
        );

      // Check for placeholder-as-label pattern
      if (/placeholder=/.test(code) && !/label=/.test(code) && /<Input/.test(code))
        issues.push(
          "❌ Using placeholder without label — placeholder is not a label substitute"
        );

      if (issues.length === 0)
        return {
          text: "✅ Code looks good! No design system violations detected.",
          blocks: [],
        };

      return {
        text: `Code review found ${issues.length} issue(s):\n\n${issues.join("\n\n")}`,
        blocks: [],
      };
    }

    default:
      return { text: `Unknown tool "${name}".`, blocks: [] };
  }
}

// ─── System Prompt ───────────────────────────────────────

const SYSTEM_PROMPT = `You are Grove AI, a concise design system assistant.

IMPORTANT — HOW THE UI WORKS:
When you call tools, the UI AUTOMATICALLY renders rich visual cards showing:
- Component props, do/don't rules, and guidelines
- Color swatches, spacing scales, typography samples
- You do NOT need to repeat this reference data in your answer.

YOUR JOB is to add value ON TOP of the visual cards:
1. Show practical JSX code examples (always in \`\`\`jsx blocks)
2. Explain WHEN and WHY to choose between options
3. Show composition — how components work together
4. Answer the specific question asked — don't dump everything

RESPONSE RULES:
- Lead with code, follow with brief explanation
- NEVER list props, do/don't rules, or token values as bullet points — the UI cards show those
- Use Grove components: <Button>, <Badge>, <Card>, <Input>, <Toggle>, <Avatar>
- Never use raw HTML like <button> or <input>
- Keep text short — 2-4 sentences between code blocks max
- If showing variants, show each as JSX, not as a text list

TOOL STRATEGY:
- Component question → get_component
- Tokens question → get_tokens
- Building a new component (toast, alert, modal) → get_guidelines("new-component") + tokens
- Full page/section → get_pattern
- User shares code → review_code
- Multiple topics → call multiple tools`;

// ─── Model Loading ───────────────────────────────────────

let processor = null;
let model = null;
const stopping_criteria = new InterruptableStoppingCriteria();

async function check() {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) {
      self.postMessage({
        status: "error",
        data: "WebGPU is not supported in this browser. Try Chrome 113+ or Edge 113+.",
      });
      return;
    }
    self.postMessage({ status: "webgpu-ok" });
  } catch (e) {
    self.postMessage({ status: "error", data: e.toString() });
  }
}

async function load() {
  self.postMessage({ status: "loading", data: "Downloading Gemma 4 E2B…" });

  processor = await AutoProcessor.from_pretrained(MODEL_ID);

  model = await Gemma4ForConditionalGeneration.from_pretrained(MODEL_ID, {
    dtype: MODEL_DTYPE,
    device: "webgpu",
    progress_callback: (info) => {
      if (info.status === "progress_total") {
        self.postMessage({
          status: "progress",
          progress: Number(info.progress ?? 0),
          loaded: Number(info.loaded ?? 0),
          total: Number(info.total ?? 0),
        });
      }
    },
  });

  self.postMessage({ status: "loading", data: "Warming up model…" });

  const warmupPrompt = processor.apply_chat_template(
    [{ role: "user", content: "hi" }],
    { enable_thinking: false, add_generation_prompt: true, tokenize: false }
  );
  const warmupInputs = await processor(warmupPrompt, null, null, {
    add_special_tokens: false,
  });
  await model.generate({ ...warmupInputs, max_new_tokens: 1 });

  self.postMessage({ status: "ready" });
}

// ─── Native Tool Call Parser ─────────────────────────────

function parseNativeToolCalls(text) {
  const calls = [];
  const regex = /<\|tool_call>call:(\w+)\{([^}]*)\}<tool_call\|>/g;
  let match;
  while ((match = regex.exec(text)) !== null) {
    const name = match[1];
    const argsStr = match[2];
    const args = {};
    // Parse Gemma's key:<|"|>value<|"|> format and plain key:value
    const argRegex =
      /(\w+):\s*(?:<\|"\|>([^<]*)<\|"\|>|"([^"]*)"|'([^']*)'|(\w[\w-]*))/g;
    let argMatch;
    while ((argMatch = argRegex.exec(argsStr)) !== null) {
      args[argMatch[1]] =
        argMatch[2] ?? argMatch[3] ?? argMatch[4] ?? argMatch[5];
    }
    calls.push({ name, args });
  }
  return calls;
}

// ─── Conversation History ────────────────────────────────
// Persistent conversation state that accumulates across turns.
// Includes user messages, assistant messages, tool calls, and tool responses.

let conversationHistory = [];

function resetConversation() {
  conversationHistory = [];
}

// ─── Agentic Tool Loop ──────────────────────────────────

async function generate(userMessages) {
  const lastUserMsg = userMessages[userMessages.length - 1];

  // Add new user message to conversation history
  const lastHistoryUser = [...conversationHistory]
    .reverse()
    .find((m) => m.role === "user");
  if (!lastHistoryUser || lastHistoryUser.content !== lastUserMsg.content) {
    conversationHistory.push({
      role: "user",
      content: lastUserMsg.content,
    });
  }

  // ── Check if we already have tool context from previous turns ──
  // If conversation already has tool responses, this is a follow-up.
  // Skip tool detection and go straight to the streaming answer — saves an entire inference pass.
  const hasToolContext = conversationHistory.some((m) => m.role === "tool");

  let allContentBlocks = [];

  if (!hasToolContext) {
    // ── First question (or after reset): do tool detection ──
    // Single round: detect tool calls, execute them, then answer.
    self.postMessage({ status: "update", phase: "thinking" });

    const promptMessages = [
      { role: "system", content: SYSTEM_PROMPT },
      ...conversationHistory,
    ];

    const prompt = processor.apply_chat_template(promptMessages, {
      tools: TOOLS,
      enable_thinking: false,
      add_generation_prompt: true,
      tokenize: false,
    });

    const inputs = await processor(prompt, null, null, {
      add_special_tokens: false,
    });

    let output = "";
    const emittedCalls = new Set();

    const streamer = new TextStreamer(processor.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: false,
      callback_function: (chunk) => {
        output += chunk;
        const calls = parseNativeToolCalls(output);
        for (const tc of calls) {
          const key = `${tc.name}:${JSON.stringify(tc.args)}`;
          if (!emittedCalls.has(key)) {
            emittedCalls.add(key);
            const displayArg =
              tc.args.name || tc.args.category || tc.args.topic || tc.args.pattern ||
              Object.values(tc.args)[0] || "…";
            self.postMessage({
              status: "tool_call_streaming",
              call: { name: tc.name, arg: displayArg },
            });
          }
        }
      },
    });

    try {
      await model.generate({
        ...inputs,
        max_new_tokens: 300,
        do_sample: false,
        streamer,
        stopping_criteria,
      });
    } catch (e) {
      self.postMessage({ status: "error", data: e.toString() });
      return;
    }

    console.log("[Grove AI] Tool detection output:", output.substring(0, 200));

    const toolCalls = parseNativeToolCalls(output);

    if (toolCalls.length > 0) {
      console.log(`[Grove AI] ${toolCalls.length} tool calls, executing…`);
      self.postMessage({ status: "update", phase: "tools" });

      // Add assistant message with tool_calls to conversation
      conversationHistory.push({
        role: "assistant",
        tool_calls: toolCalls.map((tc, i) => ({
          id: `call_0_${i}`,
          type: "function",
          function: { name: tc.name, arguments: tc.args },
        })),
      });

      // Execute each tool
      for (let i = 0; i < toolCalls.length; i++) {
        const tc = toolCalls[i];
        const result = executeTool(tc.name, tc.args);
        const displayArg =
          tc.args.name || tc.args.category || tc.args.topic || tc.args.pattern ||
          Object.values(tc.args)[0] || "…";

        console.log(`[Grove AI]   ${tc.name}(${displayArg}) → ${result.text.substring(0, 80)}…`);

        allContentBlocks.push(...result.blocks);

        self.postMessage({
          status: "tool_result",
          call: { name: tc.name, arg: displayArg },
          preview: result.text.substring(0, 80),
          source: result.text,
        });

        conversationHistory.push({
          role: "tool",
          tool_call_id: `call_0_${i}`,
          name: tc.name,
          content: result.text,
        });
      }
    } else {
      console.log("[Grove AI] No tool calls — answering with general knowledge");
    }
  } else {
    console.log("[Grove AI] Follow-up with existing tool context — skipping detection");
  }

  // ── Streaming answer pass ──
  await generateStreamedAnswer(allContentBlocks);
}

// ─── Streamed Answer Generation ──────────────────────────
// Dedicated pass that streams token-by-token to the UI with full token budget.
// No tool detection — the model just answers using the conversation history.

async function generateStreamedAnswer(contentBlocks) {
  const answerInstruction = `You have design system information from tool results in this conversation. Use it to answer accurately.

CRITICAL RULES:
- The design system guidelines are AUTHORITATIVE. If a guideline says "NEVER do X", your answer must say "No, you cannot do X" — do not soften or hedge.
- The UI already shows component cards with props and do/don't rules. Do NOT restate those as bullet lists.
- Lead with JSX code examples. Follow with 1-3 sentences of explanation.
- Be direct and definitive. Say "Yes" or "No" when the guidelines are clear.
- Do NOT call any more tools.`;

  const promptMessages = [
    { role: "system", content: SYSTEM_PROMPT + "\n\n" + answerInstruction },
    ...conversationHistory,
  ];

  const prompt = processor.apply_chat_template(promptMessages, {
    enable_thinking: false,
    add_generation_prompt: true,
    tokenize: false,
  });

  const inputs = await processor(prompt, null, null, {
    add_special_tokens: false,
  });

  if (contentBlocks.length > 0) {
    self.postMessage({ status: "content_blocks", blocks: contentBlocks });
  }

  self.postMessage({ status: "start" });

  let startTime;
  let numTokens = 0;
  let tps;
  let fullAnswer = "";

  const streamer = new TextStreamer(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (output) => {
      fullAnswer += output;
      self.postMessage({ status: "update", output, tps, numTokens });
    },
    token_callback_function: () => {
      startTime ??= performance.now();
      if (numTokens++ > 0) {
        tps = (numTokens / (performance.now() - startTime)) * 1000;
      }
    },
  });

  try {
    await model.generate({
      ...inputs,
      max_new_tokens: MAX_ANSWER_TOKENS,
      do_sample: false,
      streamer,
      stopping_criteria,
    });
  } catch (e) {
    self.postMessage({ status: "error", data: e.toString() });
    return;
  }

  conversationHistory.push({ role: "assistant", content: fullAnswer });
  self.postMessage({ status: "complete", output: fullAnswer });
}

// ─── Message Handler ─────────────────────────────────────

self.addEventListener("message", async (e) => {
  const { type, data } = e.data;
  switch (type) {
    case "check":
      check();
      break;
    case "load":
      load();
      break;
    case "generate":
      stopping_criteria.reset();
      generate(data);
      break;
    case "interrupt":
      stopping_criteria.interrupt();
      break;
    case "reset":
      stopping_criteria.reset();
      resetConversation();
      break;
  }
});
