import { api, ApiError, el, rich, setLoopLive, sleep } from "/static/common.js";

const POLL_MS = 3000;
const signin = document.getElementById("signin");
const desk = document.getElementById("desk");
const queue = document.getElementById("queue");
const deskError = document.getElementById("desk-error");

// The key is kept for this tab only. The name is just a label for the record.
let key = sessionStorage.getItem("reviewerKey");
let name = localStorage.getItem("reviewerName") || "";
const open = new Map(); // request id -> ticket element, so a refresh keeps half-typed reasons

function headers() {
  return { "X-Reviewer-Key": key };
}

function showSignin(message) {
  key = null;
  sessionStorage.removeItem("reviewerKey");
  desk.hidden = true;
  signin.hidden = false;
  document.getElementById("name").value = name;
  document.getElementById("signin-error").replaceChildren(
    ...(message ? [el("div", { class: "notice", role: "alert" }, message)] : []),
  );
  document.getElementById("key").focus();
}

function showDesk() {
  signin.hidden = true;
  desk.hidden = false;
  document.getElementById("who").textContent = name;
  poll();
}

let polling = false;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    while (key) {
      try {
        update(await api("/approvals", { headers: headers() }));
        deskError.replaceChildren();
      } catch (error) {
        if (error instanceof ApiError && (error.status === 401 || error.status === 503)) {
          showSignin(error.status === 401 ? "That key was not accepted." : error.message);
          return;
        }
        deskError.replaceChildren(el("div", { class: "notice", role: "alert" }, `Could not refresh: ${error.message}`));
      }
      await sleep(POLL_MS);
    }
  } finally {
    polling = false;
  }
}

function update(waiting) {
  const ids = new Set(waiting.map((w) => w.request.id));
  for (const [id, ticket] of open) {
    if (!ids.has(id) && !ticket.classList.contains("busy")) {
      ticket.remove();
      open.delete(id);
    }
  }
  for (const item of waiting) {
    if (!open.has(item.request.id)) {
      const ticket = renderTicket(item);
      open.set(item.request.id, ticket);
      queue.append(ticket);
    }
  }
  document.getElementById("count").textContent = waiting.length;
  setLoopLive(waiting.length > 0);
  const empty = document.getElementById("empty");
  if (waiting.length === 0 && !empty) {
    queue.append(
      el("div", { class: "empty", id: "empty" },
        el("strong", {}, "Nothing waiting"),
        "Actions that move money or cannot be undone appear here, and the conversation pauses until you decide.",
      ),
    );
  } else if (waiting.length > 0) {
    empty?.remove();
  }
}

function renderTicket({ thread_id: threadId, request }) {
  const reason = el("textarea", { id: `reason-${request.id}`, placeholder: "Optional for approval. Shown to the agent if you deny." });
  const editor = el("textarea", { class: "code", id: `args-${request.id}`, spellcheck: "false" });
  editor.value = JSON.stringify(request.arguments, null, 2);
  const editBox = el("div", { class: "editor", hidden: true },
    el("label", { class: "field", for: `args-${request.id}` }, el("span", {}, "Arguments to run instead"), editor),
  );
  const feedback = el("div");
  if (request.error) feedback.append(el("div", { class: "notice" }, `Previous answer refused: ${request.error}`));

  const ticket = el("article", { class: "panel ticket reveal", "aria-label": `Review ${humanize(request.tool)}` },
    el("div", { class: "action" },
      el("div", { class: "top" },
        el("span", { class: "tag" }, "Irreversible"),
        el("span", { class: "tag" }, request.domain),
        el("span", { class: "mono" }, `conversation ${threadId.slice(0, 8)}`),
      ),
      el("h3", {}, humanize(request.tool)),
      el("p", { class: "tool mono" }, request.tool),
      el("table", { class: "args" },
        el("tbody", {}, Object.entries(request.arguments).map(([k, v]) =>
          el("tr", {}, el("th", { scope: "row" }, k), el("td", {}, typeof v === "string" ? v : JSON.stringify(v))),
        )),
      ),
    ),
    el("div", { class: "context" },
      el("h4", {}, "Customer, as identified by the tools"),
      el("p", { class: "mono" }, request.customer_ids.join(", ") || "not identified"),
      el("h4", {}, "Recent conversation"),
      el("ul", { class: "said" }, request.recent_messages.map((line) => {
        const [who, ...rest] = line.split(": ");
        return el("li", { class: who.toLowerCase() }, el("b", {}, who), rich(rest.join(": ")));
      })),
    ),
    el("form", { class: "decide" },
      el("label", { class: "field", for: `reason-${request.id}` }, el("span", {}, "Reason"), reason),
      editBox,
      el("div", { class: "buttons" },
        el("button", { class: "button go", type: "button", onclick: () => decide("approve") }, "Approve"),
        el("button", { class: "button quiet", type: "button", onclick: toggleEdit }, "Edit"),
        el("button", { class: "button danger", type: "button", onclick: () => decide("deny") }, "Deny"),
      ),
      feedback,
    ),
  );

  function toggleEdit(event) {
    if (editBox.hidden) {
      editBox.hidden = false;
      event.target.textContent = "Approve edited";
      editor.focus();
    } else {
      decide("edit");
    }
  }

  async function decide(decision) {
    const body = { request_id: request.id, decision, reviewer: name, reason: reason.value.trim() };
    if (decision === "edit") {
      try {
        body.arguments = JSON.parse(editor.value);
      } catch {
        feedback.replaceChildren(el("div", { class: "notice", role: "alert" }, "The arguments are not valid JSON."));
        return;
      }
    }
    if (decision === "deny" && !body.reason) body.reason = "Denied by the reviewer.";
    ticket.classList.add("busy");
    feedback.replaceChildren(el("div", { class: "working" }, "Applying, and waiting for the agent's reply"));
    try {
      const thread = await api(`/threads/${threadId}/approve`, { method: "POST", body, headers: headers() });
      const reply = [...thread.messages].reverse().find((m) => m.role === "agent");
      record(decision, request, reply?.text);
      ticket.remove();
      open.delete(request.id);
    } catch (error) {
      ticket.classList.remove("busy");
      if (error.status === 401) return showSignin("That key was not accepted.");
      if (error.status === 409) {
        ticket.remove();
        open.delete(request.id);
        record("gone", request, "Already decided elsewhere, or no longer waiting.");
        return;
      }
      feedback.replaceChildren(el("div", { class: "notice", role: "alert" }, error.message));
    }
  }

  return ticket;
}

function record(decision, request, outcome) {
  const labels = { approve: "Approved", deny: "Denied", edit: "Edited", gone: "Skipped" };
  document.getElementById("log").hidden = false;
  document.getElementById("log-list").prepend(
    el("li", { class: "reveal" },
      el("span", { class: `tag ${decision}` }, labels[decision]),
      el("span", {}, el("b", {}, humanize(request.tool)), outcome ? ` — agent: “${outcome.slice(0, 180)}${outcome.length > 180 ? "…" : ""}”` : ""),
    ),
  );
}

function humanize(tool) {
  const text = tool.replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

document.getElementById("signin-form").addEventListener("submit", (event) => {
  event.preventDefault();
  key = document.getElementById("key").value.trim();
  name = document.getElementById("name").value.trim();
  sessionStorage.setItem("reviewerKey", key);
  localStorage.setItem("reviewerName", name);
  document.getElementById("key").value = "";
  showDesk();
});

document.getElementById("signout").addEventListener("click", () => showSignin());

if (key && name) showDesk();
else showSignin();
