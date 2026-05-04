import { createElement } from "react";
import {
  Button,
  Badge,
  Card,
  Input,
  Toggle,
  Avatar,
} from "./DesignSystem.jsx";

/**
 * A mini JSX-to-React renderer for Grove design system components.
 *
 * Parses a string of JSX-like code and renders actual components.
 * Only handles Grove components + basic HTML elements.
 * This is intentionally limited — not a full JSX parser.
 */

const COMPONENT_MAP = {
  Button,
  Badge,
  Card,
  Input,
  Toggle,
  Avatar,
  // Lowercase aliases — the LLM sometimes outputs <button> instead of <Button>
  button: Button,
  badge: Badge,
  card: Card,
  toggle: Toggle,
  avatar: Avatar,
  // input is tricky — lowercase <input> is a valid HTML self-closing tag
  // We map it to Grove Input only when it has a label prop
};

// Resolve a tag name to a component or HTML element
function resolveComponent(tag, props) {
  if (COMPONENT_MAP[tag]) return COMPONENT_MAP[tag];
  // Lowercase <input> with a label prop → Grove Input
  if (tag === "input" && props?.label) return Input;
  return tag; // fallback to HTML element
}

const SELF_CLOSING_TAGS = new Set(["input", "br", "hr", "img", "Input"]);

/**
 * Parse a prop value string.
 * "primary" → "primary"
 * {true} → true
 * {false} → false
 * {fn} → undefined (skip functions)
 */
function parsePropValue(raw) {
  if (raw === undefined || raw === null) return true; // bare prop like `disabled`
  // Remove outer quotes
  if ((raw.startsWith('"') && raw.endsWith('"')) || (raw.startsWith("'") && raw.endsWith("'"))) {
    return raw.slice(1, -1);
  }
  if (raw.startsWith("{") && raw.endsWith("}")) {
    const inner = raw.slice(1, -1).trim();
    if (inner === "true") return true;
    if (inner === "false") return false;
    if (/^\d+$/.test(inner)) return Number(inner);
    return undefined; // functions, expressions — skip
  }
  return raw;
}

/**
 * Parse props from a string like: variant="primary" size="sm" disabled className="mt-2"
 */
function parseProps(propsStr) {
  const props = {};
  if (!propsStr) return props;

  // Match: name="value" or name={value} or name='value' or bare name
  const regex = /(\w[\w-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|\{([^}]*)\}))?/g;
  let match;
  while ((match = regex.exec(propsStr)) !== null) {
    const name = match[1];
    const value = match[2] ?? match[3] ?? (match[4] !== undefined ? `{${match[4]}}` : undefined);

    // Skip event handlers and complex expressions
    if (name.startsWith("on") || name === "onChange" || name === "onClick") continue;
    // Map className
    const propName = name === "class" ? "className" : name;
    const parsed = parsePropValue(value);
    if (parsed !== undefined) {
      props[propName] = parsed;
    }
  }
  return props;
}

/**
 * Tokenize JSX string into a flat list of open tags, close tags, and text nodes.
 */
function tokenize(jsx) {
  const tokens = [];
  // Match self-closing tags, closing tags, or opening tags
  const tagRegex = /<\s*(\/?\s*[\w.-]+)((?:\s+[\w-]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|\{[^}]*\}))?)*)\s*(\/?)>/g;
  let lastIndex = 0;
  let match;

  while ((match = tagRegex.exec(jsx)) !== null) {
    // Text before this tag
    if (match.index > lastIndex) {
      const text = jsx.slice(lastIndex, match.index).trim();
      if (text) tokens.push({ type: "text", value: text });
    }

    const fullTag = match[1].trim();
    const propsStr = match[2];
    const selfClose = match[3] === "/";

    if (fullTag.startsWith("/")) {
      tokens.push({ type: "close", tag: fullTag.slice(1).trim() });
    } else if (selfClose || SELF_CLOSING_TAGS.has(fullTag)) {
      tokens.push({ type: "selfclose", tag: fullTag, props: parseProps(propsStr) });
    } else {
      tokens.push({ type: "open", tag: fullTag, props: parseProps(propsStr) });
    }

    lastIndex = tagRegex.lastIndex;
  }

  // Trailing text
  if (lastIndex < jsx.length) {
    const text = jsx.slice(lastIndex).trim();
    if (text) tokens.push({ type: "text", value: text });
  }

  return tokens;
}

/**
 * Build a React element tree from tokens.
 */
function buildTree(tokens) {
  const root = [];
  const stack = [{ children: root }];

  for (const token of tokens) {
    const parent = stack[stack.length - 1];

    if (token.type === "text") {
      parent.children.push(token.value);
    } else if (token.type === "selfclose") {
      const Component = resolveComponent(token.tag, token.props);
      parent.children.push(createElement(Component, { ...token.props, key: Math.random().toString(36).slice(2) }));
    } else if (token.type === "open") {
      const node = { tag: token.tag, props: token.props, children: [] };
      parent.children.push(node);
      stack.push(node);
    } else if (token.type === "close") {
      if (stack.length > 1) {
        stack.pop();
      }
    }
  }

  return root;
}

/**
 * Render a tree node into React elements.
 */
function renderNode(node, index) {
  if (typeof node === "string") {
    const trimmed = node.trim();
    if (!trimmed) return null;
    // Filter out JS code fragments — but NOT if the node is a child of a component
    // Only filter multi-keyword JS patterns, not single words (which are likely button labels)
    if (/^(const|let|var|function|return|export|import)\s+/i.test(trimmed)) return null;
    if (/^[(){};\]=>]+$/.test(trimmed)) return null;
    return node;
  }

  if (node.tag) {
    const Component = resolveComponent(node.tag, node.props);
    const children = node.children?.map((child, i) => renderNode(child, i));
    return createElement(Component, { ...node.props, key: index }, ...children);
  }

  // Already a React element
  return node;
}

/**
 * Check if a code string contains Grove components worth previewing.
 */
export function hasGroveComponents(code) {
  return /\<(Button|Badge|Card|Input|Toggle|Avatar|button|badge|card|toggle|avatar)[\s/>]/m.test(code);
}

/**
 * Render a JSX code string as live Grove components.
 * Returns a React element, or null if parsing fails.
 */
export function ComponentPreview({ code }) {
  try {
    let clean = code;

    // Remove import/export lines
    clean = clean.replace(/^.*\b(import|export)\b.*$/gm, "");

    // Remove hooks
    clean = clean.replace(/^\s*const\s+\[.*?\]\s*=\s*use\w+\(.*?\);?\s*$/gm, "");

    // Remove function/const declarations
    clean = clean.replace(/^\s*(function\s+\w+\s*\([^)]*\)\s*\{?|const\s+\w+\s*=\s*(\([^)]*\)|)\s*=>\s*\{?)\s*$/gm, "");

    // Remove return ( and closing ); }
    clean = clean.replace(/^\s*return\s*\(?\s*$/gm, "");
    clean = clean.replace(/^\s*\)?\s*;?\s*\}?\s*;?\s*$/gm, "");

    // Remove {/* comments */}
    clean = clean.replace(/\{\/\*[\s\S]*?\*\/\}/g, "");

    // Remove standalone identifiers (but NOT inside tags)
    clean = clean.replace(/^\s*\w+\s*;?\s*$/gm, "");

    // Remove prop-like lines that aren't JSX: "label: "Password"", "gap: 4", etc.
    clean = clean.replace(/^\s*\w+\s*:\s*.+$/gm, "");

    // Remove JS lines: variable declarations, function bodies, comments
    clean = clean.replace(/^\s*(const|let|var|\/\/|\/\*|\*).+$/gm, "");
    clean = clean.replace(/^\s*\w+\s*\(.*\)\s*\{?\s*$/gm, ""); // function calls
    clean = clean.replace(/^\s*\}\s*$/gm, ""); // lone closing braces

    // Now extract only the JSX: find the first < and last > that form valid tags
    const firstTag = clean.indexOf("<");
    if (firstTag === -1) return null;

    // Find the last closing tag
    const lastTagEnd = clean.lastIndexOf(">");
    if (lastTagEnd === -1) return null;

    clean = clean.slice(firstTag, lastTagEnd + 1);

    // Remove empty lines and trim
    clean = clean.replace(/\n{2,}/g, "\n").trim();

    if (!/<\w/.test(clean)) return null;

    // Remove {/* comments */}
    clean = clean.replace(/\{\/\*[\s\S]*?\*\/\}/g, "");

    // Remove empty lines and trim
    clean = clean.replace(/\n{2,}/g, "\n").trim();

    // If nothing looks like JSX, bail
    if (!/<\w/.test(clean)) return null;

    const tokens = tokenize(clean);
    if (tokens.length === 0) return null;

    const tree = buildTree(tokens);
    const elements = tree.map((node, i) => renderNode(node, i));

    if (elements.length === 0) return null;

    return (
      <div className="component-preview p-4 bg-[var(--bg-0)] rounded-lg border border-[var(--border-1)] mb-2">
        <div className="text-[10px] font-mono text-[var(--text-muted)] uppercase tracking-wider mb-3">
          Preview
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {elements}
        </div>
      </div>
    );
  } catch {
    return null;
  }
}
