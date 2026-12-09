// Calibration health on the Overview and Calibration pages: polls /api/health every 5 s and updates every
// [data-health-cam] pill/note and the [data-health-banner]. Text only (textContent); quiet on errors.
(() => {
  const tone = (h) => (h === "OK" ? "ok" : h === "AUTO_CORRECTING" ? "warn" : "bad");
  function apply(cams) {
    document.querySelectorAll("[data-health-cam]").forEach((el) => {
      const h = cams[el.dataset.healthCam];
      if (!h) return;
      let pill = el.querySelector("[data-health-pill]");
      if (!pill) { pill = document.createElement("span"); pill.setAttribute("data-health-pill", ""); el.prepend(pill); }
      pill.className = "pill " + tone(h.health);
      pill.textContent = h.health + (h.reason ? " · " + h.reason : "");
      if (!el.hasAttribute("data-health-notes")) return;
      let note = el.querySelector("[data-health-note]");
      if (h.health === "NEEDS_ASSISTANCE") {
        if (!note) { note = document.createElement("div"); note.className = "note"; note.setAttribute("data-health-note", ""); el.append(note); }
        note.textContent = (h.detail || "") + " Next step: " + (h.next_step || "");
      } else if (note) note.remove();
    });
    const names = Object.keys(cams).filter((n) => cams[n].health === "NEEDS_ASSISTANCE");
    document.querySelectorAll("[data-health-banner]").forEach((b) => {
      b.hidden = names.length === 0;
      const c = b.querySelector("[data-health-count]");
      if (c) c.textContent = names.length === 1 ? "1 camera needs manual assistance" : names.length + " cameras need manual assistance";
      const n = b.querySelector("[data-health-names]");
      if (n) n.textContent = names.join(", ");
    });
  }
  async function poll() {
    try {
      const r = await fetch("/api/health", { credentials: "same-origin" });
      if (r.ok) apply((await r.json()).cameras || {});
    } catch (_) { /* quiet */ }
  }
  poll();
  setInterval(poll, 5000);
})();
