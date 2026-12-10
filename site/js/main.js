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

  const bibtexEl = () => document.getElementById("bibtex");

  const getBibtex = () => {
    const el = bibtexEl();
    return el ? el.textContent.replace(/\u00a0/g, " ").trim() + "\n" : "";
  };

  const flash = (btn, label, ok) => {
    const prev = btn.dataset.label || btn.textContent;
    btn.dataset.label = prev;
    btn.classList.toggle("is-copied", !!ok);
    btn.textContent = label;
    window.setTimeout(() => {
      btn.classList.remove("is-copied");
      btn.textContent = btn.dataset.label || prev;
    }, 1800);
  };

  const selectBibtex = () => {
    const el = bibtexEl();
    if (!el) return false;
    const selection = window.getSelection();
    if (!selection) return false;
    const range = document.createRange();
    range.selectNodeContents(el);
    selection.removeAllRanges();
    selection.addRange(range);
    return true;
  };

  // Must stay synchronous inside the click handler.
  const copySync = (text) => {
    if (selectBibtex()) {
      try {
        if (document.execCommand("copy")) return true;
      } catch (_) {}
    }

    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.cssText =
      "position:fixed;top:0;left:0;width:2em;height:2em;padding:0;border:none;outline:none;box-shadow:none;background:transparent;opacity:0;";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    ta.setSelectionRange(0, ta.value.length);
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    document.body.removeChild(ta);
    return ok;
  };

  const copyBibtex = (btn) => {
    const text = getBibtex();
    if (!text) {
      flash(btn, "Missing", false);
      return;
    }

    if (copySync(text)) {
      flash(btn, "Copied", true);
      return;
    }

    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard
        .writeText(text)
        .then(() => flash(btn, "Copied", true))
        .catch(() => {
          selectBibtex();
          flash(btn, "Press ⌘C", false);
        });
      return;
    }

    selectBibtex();
    flash(btn, "Press ⌘C", false);
  };

  document.querySelectorAll("[data-copy-cite]").forEach((btn) => {
    if (!btn.dataset.label) btn.dataset.label = btn.textContent.trim();
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      copyBibtex(btn);
    });
  });
})();
