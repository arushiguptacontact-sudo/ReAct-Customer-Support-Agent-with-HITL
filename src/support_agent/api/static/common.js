// Helpers shared by both pages. Text from the agent or customer is only ever inserted as text
// nodes, never as HTML, so nothing they write can run in the page.

export class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

export async function api(path, { method = "GET", body, headers = {} } = {}) {
  const response = await fetch(path, {
    method,
    headers: { ...(body ? { "Content-Type": "application/json" } : {}), ...headers },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new ApiError(response.status, describe(data.detail, response.status));
  return data;
}

function describe(detail, status) {
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join("; ");
  return detail || `Request failed (${status})`;
}

export function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (value === false || value == null) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c != null && c !== false));
  return node;
}

// The agent writes light Markdown: paragraphs, "- " lists and **bold**. Render just that.
export function rich(text) {
  const out = [];
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const item = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)$/);
    if (item) {
      list ??= out[out.push(el("ul")) - 1];
      list.append(el("li", {}, inline(item[1])));
    } else if (line.trim()) {
      list = null;
      out.push(el("p", {}, inline(line)));
    } else {
      list = null;
    }
  }
  return out;
}

function inline(text) {
  return text.split(/(\*\*[^*]+\*\*)/).map((part) =>
    part.startsWith("**") && part.endsWith("**") && part.length > 4
      ? el("strong", {}, part.slice(2, -2))
      : document.createTextNode(part),
  );
}

export function setLoopLive(live) {
  document.querySelector(".loop .human")?.classList.toggle("live", live);
}

export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
