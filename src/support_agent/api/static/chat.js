import { api, el, rich, setLoopLive, sleep } from "/static/common.js";

// Sample customers from the tau2 databases. Each request needs a human sign-off.
const EXAMPLES = {
  retail: [
    ["Cancel an order", "Please cancel order #W5918442, I no longer need it. My email is sofia.rossi2645@example.com."],
    ["Then confirm", "Yes, please cancel it."],
  ],
  airline: [
    ["Cancel a flight", "Hi, my user id is isabella_muller_2311. Please cancel reservation PGAGLM, my plans changed."],
    ["Then confirm", "Yes, please go ahead and cancel it."],
  ],
  telecom: [
    ["Buy extra data", "Hi, I'm John Smith, phone 555-123-2001. I've run out of mobile data. Please add 1 GB to my line."],
    ["Then confirm", "Yes, I accept the charge. Please add it."],
  ],
};

const POLL_MS = 2500;
const lines = document.getElementById("lines");
const form = document.getElementById("compose");
const box = document.getElementById("message");
const sendButton = document.getElementById("send");
const threadLabel = document.getElementById("thread-label");
const domainTag = document.getElementById("domain-tag");
const radios = [...document.querySelectorAll('input[name="domain"]')];

let thread = JSON.parse(sessionStorage.getItem("thread") || "null");
let busy = false;
let loginRequired = false;

// Sign-in. The session is an HttpOnly cookie, so this script never sees or keeps it.
const signin = document.getElementById("signin");
const chat = document.getElementById("chat");
const account = document.getElementById("account");

function showSignin(message) {
  thread = null;
  sessionStorage.removeItem("thread");
  chat.hidden = true;
  account.hidden = true;
  signin.hidden = false;
  setLoopLive(false);
  document.getElementById("signin-error").replaceChildren(
    ...(message ? [el("div", { class: "notice", role: "alert" }, message)] : []),
  );
  document.getElementById("username").focus();
}

function showChat(username) {
  signin.hidden = true;
  chat.hidden = false;
  account.hidden = !username;
  document.getElementById("who").textContent = username || "";
  if (thread) {
    api(`/threads/${thread.thread_id}`).then((state) => { render(state); showExamples(); }).catch(restart);
  } else {
    restart();
  }
}

function signedOut(error) {
  if (error?.status !== 401 || !loginRequired) return false;
  showSignin("Your session has ended. Sign in again.");
  return true;
}

document.getElementById("signin-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = document.getElementById("signin-button");
  const password = document.getElementById("password");
  button.disabled = true;
  try {
    const session = await api("/login", {
      method: "POST",
      body: { username: document.getElementById("username").value.trim(), password: password.value },
    });
    password.value = "";
    showChat(session.username);
  } catch (error) {
    password.value = "";
    showSignin(error.message);
  } finally {
    button.disabled = false;
  }
});

document.getElementById("signout").addEventListener("click", async () => {
  await api("/logout", { method: "POST" }).catch(() => null);
  showSignin();
});

function domain() {
  return radios.find((r) => r.checked).value;
}

function render(state) {
  thread = state;
  sessionStorage.setItem("thread", JSON.stringify(state));
  lines.replaceChildren(
    greeting(),
    ...state.messages.map((m) =>
      el("div", { class: `line ${m.role} reveal` },
        el("div", { class: "who" }, m.role === "agent" ? "Agent" : "You"),
        el("div", { class: "body" }, rich(m.text)),
      ),
    ),
  );
  const waiting = state.status === "pending_approval";
  const working = state.status === "working";
  if (working) showWorking();
  if (waiting) {
    lines.append(
      el("div", { class: "line hold reveal", role: "status" },
        el("div", { class: "body" },
          el("span", { class: "stamp" }, "Held"),
          el("span", {}, "This action is waiting for a person to approve it. Nothing has changed yet."),
        ),
      ),
    );
  }
  setLoopLive(waiting);
  threadLabel.textContent = `Conversation ${state.thread_id.slice(0, 8)}`;
  domainTag.textContent = state.domain;
  radios.forEach((r) => { r.checked = r.value === state.domain; r.disabled = true; });
  lockCompose(waiting || working);
  lines.scrollTop = lines.scrollHeight;
  if (waiting || working) waitForAgent(state.thread_id);
}

function lockCompose(locked) {
  box.disabled = locked || busy;
  sendButton.disabled = locked || busy;
  box.placeholder = locked ? "Waiting for the review…" : "Type a message, or pick an example";
}

function showWorking() {
  lines.append(el("div", { class: "working", id: "working" }, "Agent is working"));
  lines.scrollTop = lines.scrollHeight;
}

function showError(text) {
  lines.append(el("div", { class: "notice reveal", role: "alert" }, text));
  lines.scrollTop = lines.scrollHeight;
}

async function send(text) {
  busy = true;
  lockCompose(true);
  lines.append(
    el("div", { class: "line customer reveal" },
      el("div", { class: "who" }, "You"),
      el("div", { class: "body" }, rich(text)),
    ),
  );
  showWorking();
  try {
    const body = thread ? { thread_id: thread.thread_id, message: text } : { domain: domain(), message: text };
    const state = await api("/chat", { method: "POST", body });
    busy = false;
    box.value = "";
    render(state);
  } catch (error) {
    busy = false;
    document.getElementById("working")?.remove();
    if (signedOut(error)) return;
    showError(error.message);
    lockCompose(false);
  }
}

// Poll until the agent has replied: through the review, then while it writes its answer.
let polling = false;
async function waitForAgent(threadId) {
  if (polling) return;
  polling = true;
  try {
    let shown = thread.status;
    while (thread?.thread_id === threadId) {
      await sleep(POLL_MS);
      let state = null;
      try {
        state = await api(`/threads/${threadId}`);
      } catch (error) {
        if (signedOut(error)) break;
      }
      if (!state || thread?.thread_id !== threadId || state.status === shown) continue;
      shown = state.status;
      polling = false; // render() may start the next wait
      render(state);
      if (state.status === "replied") break;
    }
  } finally {
    polling = false;
  }
}

function showExamples() {
  const host = document.getElementById("examples");
  host.replaceChildren(
    ...EXAMPLES[thread?.domain ?? domain()].map(([label, text]) =>
      el("button", { class: "example", type: "button", onclick: () => { box.value = text; box.focus(); } },
        el("b", {}, label), text),
    ),
  );
}

function greeting() {
  return el("div", { class: "line agent" },
    el("div", { class: "who" }, "Agent"),
    el("div", { class: "body" }, "Hi! How can I help you today?"),
  );
}

function restart() {
  thread = null;
  sessionStorage.removeItem("thread");
  lines.replaceChildren(greeting());
  threadLabel.textContent = "New conversation";
  radios.forEach((r) => { r.disabled = false; });
  domainTag.textContent = domain();
  setLoopLive(false);
  lockCompose(false);
  showExamples();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = box.value.trim();
  if (text && !busy) send(text);
});

box.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

radios.forEach((r) => r.addEventListener("change", () => { domainTag.textContent = domain(); showExamples(); }));
document.getElementById("restart").addEventListener("click", restart);

api("/session")
  .then((session) => {
    loginRequired = session.login_required;
    if (loginRequired && !session.username) showSignin();
    else showChat(session.username);
  })
  .catch((error) => showSignin(error.message));
