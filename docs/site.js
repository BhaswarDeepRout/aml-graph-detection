// Lets a visitor decide on a case, then shows the answer. Choices stay in this browser.
"use strict";

const store = {
  get(key) {
    try { return localStorage.getItem(key); } catch { return null; }
  },
  set(key, value) {
    try {
      if (value === null) localStorage.removeItem(key);
      else localStorage.setItem(key, value);
    } catch { /* Private windows may refuse. The page still works. */ }
  },
};
const DONE = { escalate: "You escalated it.", dismiss: "You dismissed it." };

function verdict(choice, laundering) {
  if (choice === "escalate") {
    return laundering
      ? "You escalated it. The labels agree with you."
      : "You escalated it. So did the model, but the labels say otherwise.";
  }
  return laundering
    ? "You dismissed it. The labels say it was worth a closer look."
    : "You dismissed it. The labels agree with you.";
}

function setUpCase(page) {
  const key = `aml-demo-case-${page.dataset.case}`;
  const find = (name) => page.querySelector(name);
  const ask = find(".ask");
  const told = find(".told");

  function show(choice) {
    const known = choice in DONE;
    // The graph fades the payments that are not labelled. See site.css.
    page.classList.toggle("answered", known);
    page.querySelectorAll("[data-answer]").forEach((part) => { part.hidden = !known; });
    ask.hidden = known;
    told.hidden = !known;
    if (known) {
      find(".verdict").textContent = verdict(choice, page.dataset.laundering === "1");
      told.querySelector("p").textContent = DONE[choice];
    }
  }

  ask.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => {
      store.set(key, button.dataset.choice);
      show(button.dataset.choice);
      // Readers hear the answer, and everybody sees the graph that shows it.
      find(".answer").focus({ preventScroll: true });
      find("#graph").scrollIntoView();
    });
  });
  find(".again").addEventListener("click", () => {
    store.set(key, null);
    show("");
    ask.querySelector("button").focus({ preventScroll: true });
  });
  show(store.get(key) ?? "");
}

const page = document.querySelector(".case");
if (page) setUpCase(page);
