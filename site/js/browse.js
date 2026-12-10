(() => {
  const root = document.querySelector("[data-browse]");
  if (!root) return;

  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const wall = root.querySelector("[data-wall]");
  const plaque = root.querySelector("[data-plaque]");
  const fields = {
    cell: root.querySelector('[data-field="cell"]'),
    title: root.querySelector('[data-field="title"]'),
    artist: root.querySelector('[data-field="artist"]'),
    date: root.querySelector('[data-field="date"]'),
    region: root.querySelector('[data-field="region"]'),
  };

  const DWELL_MS = reduce ? 0 : 520;

  const cellLabel = (t, p) => {
    const side = t === "east_asian" ? "East" : "West";
    const proj = p === "linear" ? "linear" : "non-linear";
    return `${side} · ${proj}`;
  };

  let works = [];
  let view = [];
  let cell = "all";
  let dwellTimer = null;
  let pinnedId = null;

  const clearHot = () => {
    wall.querySelectorAll(".wall-tile.is-hot").forEach((el) => el.classList.remove("is-hot"));
    if (!pinnedId) {
      wall.classList.remove("is-focusing");
      plaque.hidden = true;
      plaque.classList.remove("is-on");
    }
  };

  const showPlaque = (w) => {
    fields.cell.textContent = cellLabel(w.tradition, w.projection);
    fields.title.textContent = w.title || w.id;
    fields.artist.textContent = w.artist || "Artist unknown";
    fields.date.textContent = w.date || "";
    fields.region.textContent = w.region ? `· ${String(w.region).replace(/_/g, " ")}` : "";
    plaque.hidden = false;
    requestAnimationFrame(() => plaque.classList.add("is-on"));
  };

  const pull = (tile, w) => {
    wall.querySelectorAll(".wall-tile.is-hot").forEach((el) => {
      if (el !== tile) el.classList.remove("is-hot");
    });
    const img = tile.querySelector("img");
    if (img && w.src && img.dataset.hi !== "1") {
      const hi = new Image();
      hi.onload = () => {
        img.src = w.src;
        img.dataset.hi = "1";
      };
      hi.src = w.src;
    }
    tile.classList.add("is-hot");
    wall.classList.add("is-focusing");
    showPlaque(w);
  };

  const buildWall = () => {
    wall.innerHTML = "";
    clearTimeout(dwellTimer);
    pinnedId = null;
    wall.classList.remove("is-focusing");
    plaque.hidden = true;
    plaque.classList.remove("is-on");

    view.forEach((w) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "wall-tile";
      btn.dataset.id = w.id;
      btn.setAttribute("aria-label", `${w.title || w.id}${w.artist ? ` — ${w.artist}` : ""}`);

      const img = document.createElement("img");
      img.src = w.thumb || w.src;
      img.alt = "";
      img.loading = "lazy";
      btn.appendChild(img);

      btn.addEventListener("pointerenter", () => {
        if (pinnedId && pinnedId !== w.id) return;
        clearTimeout(dwellTimer);
        // immediate soft hover is CSS; dwell pulls forward
        dwellTimer = window.setTimeout(() => {
          if (pinnedId && pinnedId !== w.id) return;
          pull(btn, w);
        }, DWELL_MS);
      });

      btn.addEventListener("pointerleave", () => {
        clearTimeout(dwellTimer);
        if (pinnedId === w.id) return;
        btn.classList.remove("is-hot");
        if (!wall.querySelector(".wall-tile.is-hot, .wall-tile.is-pinned")) {
          wall.classList.remove("is-focusing");
          plaque.hidden = true;
          plaque.classList.remove("is-on");
        }
      });

      btn.addEventListener("click", () => {
        clearTimeout(dwellTimer);
        const wasPinned = pinnedId === w.id;
        wall.querySelectorAll(".wall-tile.is-pinned").forEach((el) => el.classList.remove("is-pinned"));
        if (wasPinned) {
          pinnedId = null;
          btn.classList.remove("is-hot");
          wall.classList.remove("is-focusing");
          plaque.hidden = true;
          plaque.classList.remove("is-on");
          return;
        }
        pinnedId = w.id;
        wall.querySelectorAll(".wall-tile.is-hot").forEach((el) => el.classList.remove("is-hot"));
        btn.classList.add("is-pinned");
        wall.classList.add("is-focusing");
        showPlaque(w);
      });

      wall.appendChild(btn);
    });
  };

  const filterView = () => {
    if (cell === "all") view = works.slice();
    else {
      const [t, p] = cell.split("|");
      view = works.filter((w) => w.tradition === t && w.projection === p);
    }
    buildWall();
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

  window.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    pinnedId = null;
    clearHot();
    wall.querySelectorAll(".wall-tile.is-pinned").forEach((el) => el.classList.remove("is-pinned"));
    const all = root.querySelector('.cell-btn[data-cell="all"]');
    if (cell !== "all" && all) all.click();
  });

  fetch("data/browse.json")
    .then((r) => r.json())
    .then((data) => {
      works = data.works || [];
      filterView();
    })
    .catch(() => {
      wall.textContent = "Could not load browse data.";
    });
})();
