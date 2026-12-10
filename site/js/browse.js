(() => {
  const root = document.querySelector("[data-browse]");
  if (!root) return;

  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const imgA = root.querySelector('[data-layer="a"]');
  const imgB = root.querySelector('[data-layer="b"]');
  const strip = root.querySelector("[data-strip]");
  const fields = {
    index: root.querySelector('[data-field="index"]'),
    total: root.querySelector('[data-field="total"]'),
    cell: root.querySelector('[data-field="cell"]'),
    title: root.querySelector('[data-field="title"]'),
    artist: root.querySelector('[data-field="artist"]'),
    date: root.querySelector('[data-field="date"]'),
    region: root.querySelector('[data-field="region"]'),
    subject: root.querySelector('[data-field="subject"]'),
  };

  const cellLabel = (t, p) => {
    const side = t === "east_asian" ? "East" : "West";
    const proj = p === "linear" ? "linear" : "non-linear";
    return `${side} · ${proj}`;
  };

  let works = [];
  let view = [];
  let i = 0;
  let frontIsA = true;
  let cell = "all";
  let busy = false;

  const filterView = () => {
    if (cell === "all") view = works.slice();
    else {
      const [t, p] = cell.split("|");
      view = works.filter((w) => w.tradition === t && w.projection === p);
    }
    i = 0;
    buildStrip();
    show(0, true);
  };

  const buildStrip = () => {
    strip.innerHTML = "";
    view.forEach((w, idx) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "browse-thumb" + (idx === i ? " is-on" : "");
      b.setAttribute("aria-label", w.title || w.id);
      b.dataset.index = String(idx);
      const img = document.createElement("img");
      img.src = w.thumb;
      img.alt = "";
      img.loading = "lazy";
      b.appendChild(img);
      b.addEventListener("click", () => show(idx));
      strip.appendChild(b);
    });
  };

  const syncStrip = () => {
    const thumbs = [...strip.querySelectorAll(".browse-thumb")];
    thumbs.forEach((el, idx) => el.classList.toggle("is-on", idx === i));
    const on = thumbs[i];
    if (on) {
      const mid = on.offsetLeft - strip.clientWidth / 2 + on.clientWidth / 2;
      strip.scrollTo({ left: Math.max(0, mid), behavior: reduce ? "auto" : "smooth" });
    }
  };

  const preload = (url) =>
    new Promise((resolve) => {
      const im = new Image();
      im.onload = () => resolve(url);
      im.onerror = () => resolve(url);
      im.src = url;
    });

  const show = async (next, instant = false) => {
    if (!view.length) return;
    i = ((next % view.length) + view.length) % view.length;
    const w = view[i];
    fields.index.textContent = String(i + 1);
    fields.total.textContent = String(view.length);
    fields.cell.textContent = cellLabel(w.tradition, w.projection);
    fields.title.textContent = w.title || w.id;
    fields.artist.textContent = w.artist || "Artist unknown";
    fields.date.textContent = w.date || "";
    fields.region.textContent = w.region
      ? `${w.date ? "· " : ""}${String(w.region).replace(/_/g, " ")}`
      : "";
    fields.subject.textContent = w.subject ? String(w.subject).replace(/_/g, " ") : "";

    const incoming = frontIsA ? imgB : imgA;
    const outgoing = frontIsA ? imgA : imgB;
    await preload(w.src);
    incoming.src = w.src;
    incoming.alt = `${w.title || w.id}${w.artist ? ` — ${w.artist}` : ""}`;

    if (instant || reduce) {
      outgoing.classList.remove("is-shown");
      incoming.classList.add("is-shown");
      frontIsA = !frontIsA;
      syncStrip();
      return;
    }

    if (busy) {
      outgoing.classList.remove("is-shown");
      incoming.classList.add("is-shown");
      frontIsA = !frontIsA;
      syncStrip();
      return;
    }
    busy = true;
    incoming.classList.add("is-shown");
    outgoing.classList.remove("is-shown");
    frontIsA = !frontIsA;
    syncStrip();
    window.setTimeout(() => {
      busy = false;
    }, 720);
  };

  root.querySelectorAll(".cell-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      cell = btn.dataset.cell || "all";
      root.querySelectorAll(".cell-btn").forEach((b) => {
        const on = b === btn;
        b.classList.toggle("is-on", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      filterView();
    });
  });

  root.querySelectorAll(".browse-nav").forEach((btn) => {
    btn.addEventListener("click", () => show(i + Number(btn.dataset.dir || 1)));
  });

  // keyboard when browse in view
  let stageVisible = false;
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        stageVisible = entries.some((e) => e.isIntersecting);
      },
      { threshold: 0.2 }
    );
    io.observe(root);
  } else {
    stageVisible = true;
  }

  window.addEventListener("keydown", (e) => {
    if (!stageVisible) return;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      show(i + 1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      show(i - 1);
    } else if (e.key === "Escape") {
      const all = root.querySelector('.cell-btn[data-cell="all"]');
      if (all) all.click();
    }
  });

  // swipe on image
  let touchX = null;
  const wrap = root.querySelector(".browse-image-wrap");
  wrap.addEventListener(
    "touchstart",
    (e) => {
      touchX = e.changedTouches[0].clientX;
    },
    { passive: true }
  );
  wrap.addEventListener(
    "touchend",
    (e) => {
      if (touchX == null) return;
      const dx = e.changedTouches[0].clientX - touchX;
      touchX = null;
      if (Math.abs(dx) < 40) return;
      show(i + (dx < 0 ? 1 : -1));
    },
    { passive: true }
  );

  fetch("data/browse.json")
    .then((r) => r.json())
    .then((data) => {
      works = data.works || [];
      filterView();
    })
    .catch(() => {
      fields.title.textContent = "Could not load browse data.";
    });
})();
