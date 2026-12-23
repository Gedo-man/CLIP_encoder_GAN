/** TL;DR from project.json, light/dark switch, "you are here" in the contents list, copy buttons, galleries and videos. */
const root = document.documentElement;
const button = document.querySelector(".theme");
const name = () => (button.textContent = root.dataset.theme === "dark" ? "Light" : "Dark");
button.addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch {}
  name();
  dispatchEvent(new Event("themechange"));
});
name();

const links = [...document.querySelectorAll(".toc a")];
const heads = links.map((a) => document.querySelector(a.hash));
const mark = () => {
  let now = heads.findLastIndex((h) => h.getBoundingClientRect().top < 140);
  if (scrollY + innerHeight > root.scrollHeight - 4) now = links.length - 1;
  links.forEach((a, i) => (i === now ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
};
if (links.length) {
  addEventListener("scroll", mark, { passive: true });
  mark();
}

/* a Copy button on every code block */
for (const pre of document.querySelectorAll("main pre")) {
  const box = document.createElement("div");
  box.className = "code";
  pre.before(box);
  const copy = Object.assign(document.createElement("button"), { type: "button", className: "button", textContent: "Copy" });
  box.append(pre, copy);
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pre.innerText);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Not copied";
    }
    setTimeout(() => (copy.textContent = "Copy"), 2000);
  });
}

/* Back and Next under each gallery */
for (const gallery of document.querySelectorAll(".gallery")) {
  const count = gallery.children.length;
  if (count < 2) continue;
  gallery.tabIndex = 0;
  const nav = document.createElement("div");
  nav.className = "gallery-nav";
  nav.innerHTML = `<button class="button" type="button">Back</button><span></span><button class="button" type="button">Next</button>`;
  gallery.after(nav);
  const [back, where, next] = nav.children;
  const step = () => gallery.children[1].offsetLeft - gallery.children[0].offsetLeft;
  const at = () => Math.round(gallery.scrollLeft / step());
  const show = () => {
    where.textContent = `${at() + 1} of ${count}`;
    back.disabled = at() === 0;
    next.disabled = at() === count - 1;
  };
  back.addEventListener("click", () => gallery.scrollTo({ left: (at() - 1) * step() }));
  next.addEventListener("click", () => gallery.scrollTo({ left: (at() + 1) * step() }));
  gallery.addEventListener("scroll", show, { passive: true });
  show();
}

/* <video data-autoplay muted loop> plays only while it is on screen */
if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
  const watch = new IntersectionObserver((entries) => entries.forEach(({ target, isIntersecting }) => (isIntersecting ? target.play().catch(() => {}) : target.pause())), { threshold: 0.5 });
  document.querySelectorAll("video[data-autoplay]").forEach((video) => watch.observe(video));
}

/* the TL;DR box is filled from project.json, so the text is written once */
const tldr = document.querySelector(".tldr");
if (tldr) {
  const add = (tag, text, bold) => {
    const el = document.createElement(tag);
    if (bold) el.append(Object.assign(document.createElement("b"), { textContent: `${bold} ` }));
    el.append(text);
    tldr.append(el);
    return el;
  };
  try {
    const answer = await fetch("project.json");
    if (!answer.ok) throw new Error(answer.status);
    const card = await answer.json();
    add("p", card.summary);
    add("p", card.result, "Result.");
    for (const { title, body } of card.sections ?? []) add("p", body, `${title}.`);
    if (card.skills?.length) add("p", card.skills.join(", ")).className = "note";
  } catch {
    add("p", "The summary could not be loaded. The details are below.");
  }
}
