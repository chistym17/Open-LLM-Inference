const chapters = [...document.querySelectorAll("article")];
const links = [...document.querySelectorAll("#chapters a")];
const list = document.querySelector("aside details");
const narrow = matchMedia("(max-width:760px)");
const search = document.querySelector("aside input");
function display() {
  const index = Math.max(
    0,
    chapters.findIndex((ch) => ch.id === location.hash.slice(1)),
  );
  chapters.forEach((ch, i) => {
    ch.hidden = i !== index;
    links[i].setAttribute("aria-current", index === i ? "page" : "false");
  });
  const title = links[index].lastChild.textContent;
  document.title = title + " | Inference Lab";
  document.querySelector(".progress small").textContent =
    "Experiment " + (index + 1) + " of " + chapters.length;
  const pager = document.querySelector(".pager");
  pager.replaceChildren();
  for (const i of [index - 1, index + 1]) {
    const a = document.createElement("a");
    a.href = links[i]?.hash || "index.html";
    a.textContent =
      (i < index ? "← " : "") +
      (links[i]?.lastChild.textContent || "Results") +
      (i > index ? " →" : "");
    pager.append(a);
  }
  list.open = !narrow.matches;
  requestAnimationFrame(() => {
    window.scrollTo(0, 0);
    if (list.open)
      list.scrollTop = links[index].offsetTop - list.clientHeight / 2;
  });
}
function filter() {
  const q = search.value.trim().toLowerCase();
  links.forEach(
    (link, i) =>
      (link.hidden = !chapters[i].textContent.toLowerCase().includes(q)),
  );
  document.querySelector("aside p").hidden = links.some((a) => !a.hidden);
  list.open = true;
}
search.oninput = filter;
search.onkeydown = (e) => {
  if (e.key === "Enter") links.find((a) => !a.hidden)?.click();
};
list.onclick = (e) => {
  if (e.target.closest("a")) {
    search.value = "";
    filter();
    if (narrow.matches) list.open = false;
  }
};
window.onhashchange = display;
narrow.onchange = () => (list.open = !narrow.matches);
display();
