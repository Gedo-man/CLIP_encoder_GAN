const SERIES = [
  ["index.html", "Overview"],
  ["explorations/01-question.html", "1. The question"],
  ["explorations/02-synthetic-mix.html", "2. Synthetic mix"],
  ["explorations/03-clip-decoder.html", "3. CLIP decoder"],
  ["explorations/04-gan.html", "4. GAN critic"],
  ["explorations/05-diffusion.html", "5. Diffusion"],
  ["explorations/06-vae.html", "6. VAE latents"],
  ["explorations/07-vq.html", "7. Discrete latents"],
  ["explorations/08-language.html", "8. Language"],
  ["explorations/09-controlnet.html", "9. ControlNet"],
  ["explorations/10-sdxl.html", "10. SDXL"],
  ["explorations/11-vgg.html", "11. VGG"],
  ["explorations/12-remainder.html", "12. What remained"],
];

function prefix() {
  return location.pathname.includes("/explorations/") ? "../" : "";
}

function renderChrome() {
  const root = prefix();
  const here = location.pathname.split("/").slice(-2).join("/");
  const header = document.querySelector("[data-header]");
  const footer = document.querySelector("[data-footer]");
  if (header) {
    header.innerHTML = `
      <div class="wrap header-row">
        <a class="brand" href="${root}index.html">Mixing images</a>
        <nav class="nav" aria-label="Site">
          <a href="${root}index.html">Explorations</a>
          <a href="${root}code.html">Code</a>
          <a href="${root}references.html">References</a>
          <a href="https://github.com/ak-kalashnikov/CLIP_encoder_GAN">GitHub</a>
        </nav>
      </div>`;
  }
  if (footer) {
    footer.innerHTML = `
      <div class="wrap">
        Fall 2025 computer vision course project. Figures on this site are saved class outputs.
        The rewritten package has not regenerated them.
      </div>`;
  }

  const pager = document.querySelector("[data-pager]");
  if (!pager) return;
  const current = SERIES.findIndex(([href]) => here.endsWith(href) || location.pathname.endsWith(href));
  if (current < 0) return;
  const prev = SERIES[current - 1];
  const next = SERIES[current + 1];
  pager.innerHTML = `
    ${prev ? `<a href="${root}${prev[0]}">← ${prev[1]}</a>` : "<span></span>"}
    ${next ? `<a href="${root}${next[0]}">${next[1]} →</a>` : "<span></span>"}`;
}

document.addEventListener("DOMContentLoaded", renderChrome);
