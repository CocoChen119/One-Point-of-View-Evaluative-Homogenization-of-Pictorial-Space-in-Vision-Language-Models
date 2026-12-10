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

  const getBibtex = () => {
    const el = document.getElementById("bibtex");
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
    }, 1600);
  };

  // Keep this synchronous so it still runs inside the user-gesture window.
  const copySync = (text) => {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.cssText =
      "position:fixed;top:0;left:0;width:2em;height:2em;padding:0;border:none;outline:none;box-shadow:none;background:transparent;opacity:0;";
    document.body.appendChild(ta);

    const selection = document.getSelection();
    const previous =
      selection && selection.rangeCount > 0 ? selection.getRangeAt(0) : null;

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
    if (selection) {
      selection.removeAllRanges();
      if (previous) selection.addRange(previous);
    }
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
        .catch(() => flash(btn, "Failed", false));
      return;
    }

    flash(btn, "Failed", false);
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
