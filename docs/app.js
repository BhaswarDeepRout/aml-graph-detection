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
const DONE = { escalate: "You escalated it", dismiss: "You dismissed it" };
const keyOf = (number) => `aml-demo-case-${number}`;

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

function setUpCase(box) {
  const number = location.pathname.match(/(\d+)(\.html)?$/)?.[1];
  const ask = box.querySelector(".ask");
  const answer = box.querySelector(".answer");
  const hidden = document.querySelectorAll("[data-answer]");

  function show(choice, moveFocus) {
    hidden.forEach((part) => { part.hidden = !choice; });
    ask.hidden = Boolean(choice);
    if (choice) {
      const laundering = box.dataset.laundering === "1";
      box.querySelector(".verdict").textContent = verdict(choice, laundering);
    }
    if (moveFocus) (choice ? answer : ask.querySelector("button")).focus();
  }

  function decide(choice) {
    store.set(keyOf(number), choice);
    show(choice, true);
    markLists();
  }

  ask.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => decide(button.dataset.choice));
  });
  box.querySelector(".again").addEventListener("click", () => decide(null));
  const saved = store.get(keyOf(number));
  if (saved in DONE) show(saved, false);
}

// Shows earlier choices in the lists of flagged cases, and how many are left.
function markLists() {
  const links = document.querySelectorAll(
    ".cards.cases [data-case], .side[aria-label='All flagged cases'] [data-case]");
  let decided = 0;
  links.forEach((link) => {
    link.querySelector(".done")?.remove();
    const choice = store.get(keyOf(link.dataset.case));
    if (!(choice in DONE)) return;
    decided += 1;
    const mark = document.createElement("span");
    mark.className = "done";
    mark.textContent = DONE[choice];
    link.append(mark);
  });
  const progress = document.querySelector(".progress");
  if (progress && links.length) {
    progress.textContent = `You have decided ${decided} of ${links.length} cases.`;
  }
}

const box = document.querySelector(".decide");
if (box) setUpCase(box);
markLists();
