(() => {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const nodes = document.querySelectorAll(".reveal");
  if (!reduce && "IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) {
            e.target.classList.add("is-in");
            io.unobserve(e.target);
          }
        }
      },
      { threshold: 0.12, rootMargin: "0px 0px -6% 0px" }
    );
    nodes.forEach((n) => io.observe(n));
  } else {
    nodes.forEach((n) => n.classList.add("is-in"));
  }

  const bibtexEl = document.getElementById("bibtex");
  const getBibtex = () => (bibtexEl ? bibtexEl.textContent.trim() + "\n" : "");

  const markCopied = (btn) => {
    const prev = btn.dataset.label || btn.textContent;
    btn.dataset.label = prev;
    btn.classList.add("is-copied");
    btn.textContent = "Copied";
    window.setTimeout(() => {
      btn.classList.remove("is-copied");
      btn.textContent = prev;
    }, 1600);
  };

  const copyBibtex = async (btn) => {
    const text = getBibtex();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      markCopied(btn);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(bibtexEl);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      try {
        document.execCommand("copy");
        markCopied(btn);
      } catch {
        btn.textContent = "Select & copy";
      }
      sel.removeAllRanges();
    }
  };

  document.querySelectorAll("[data-copy-cite]").forEach((btn) => {
    btn.addEventListener("click", () => copyBibtex(btn));
  });
})();
