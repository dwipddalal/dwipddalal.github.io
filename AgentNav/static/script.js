document.addEventListener("DOMContentLoaded", () => {
  // Entrance: type "AgentNav" over the video grid.
  const typingText = document.querySelector(".typing-text");
  if (typingText) {
    const text = "AgentNav";
    let i = 0;
    typingText.textContent = "";
    const type = () => {
      if (i < text.length) {
        typingText.textContent += text.charAt(i++);
        setTimeout(type, 150);
      }
    };
    setTimeout(type, 1000);
  }

  const hasIO = "IntersectionObserver" in window;

  // Entrance videos load immediately (they are the first screen). Once the reader
  // scrolls past them, pause all 16 so they stop competing for bandwidth and CPU,
  // and show the side navigation.
  const entrance = document.querySelector(".entrance");
  const sidenav = document.getElementById("sidenav");
  if (entrance && hasIO) {
    const tiles = entrance.querySelectorAll("video");
    new IntersectionObserver(([e]) => {
      tiles.forEach(v => e.isIntersecting ? v.play().catch(() => {}) : v.pause());
      if (sidenav) sidenav.classList.toggle("show", !e.isIntersecting);
    }, { threshold: 0 }).observe(entrance);
  } else if (sidenav) {
    sidenav.classList.add("show");
  }

  // Every other video starts downloading only when it scrolls into view,
  // and pauses again when it leaves.
  const lazy = document.querySelectorAll("video[data-src]");
  const attach = (v) => {
    if (v.dataset.loaded) return;
    v.src = v.dataset.src;
    v.dataset.loaded = "1";
  };
  if (!hasIO) {
    lazy.forEach(v => { attach(v); v.play().catch(() => {}); });
  } else {
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          attach(e.target);
          e.target.play().catch(() => {});
        } else {
          e.target.pause();
        }
      }
    }, { threshold: 0.25 });
    lazy.forEach(v => io.observe(v));
  }

  // Marquee: continuous auto-scroll, pause on hover, manual left/right arrows.
  document.querySelectorAll(".marquee-wrap").forEach(wrap => {
    const m = wrap.querySelector(".marquee");
    const track = wrap.querySelector(".marquee-track");
    if (!track) return;
    let offset = 0, paused = false, manualUntil = 0;
    let half = track.scrollWidth / 2;
    const wrapOff = () => { if (half > 0) offset = ((offset % half) + half) % half; };
    const apply = () => { track.style.transform = `translateX(${-offset}px)`; };
    m.addEventListener("mouseenter", () => { paused = true; });
    m.addEventListener("mouseleave", () => { paused = false; });
    let last = performance.now();
    const SPEED = 0.4; // px per ~16.7 ms frame (~24 px/s)
    const frame = (now) => {
      const dt = now - last; last = now;
      if (!half) half = track.scrollWidth / 2;
      if (!paused && now > manualUntil && half > 0) { offset += SPEED * (dt / 16.67); wrapOff(); apply(); }
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    const nudge = (d) => { offset += d * 294; wrapOff(); apply(); manualUntil = performance.now() + 1400; };
    wrap.querySelector(".marquee-btn.prev")?.addEventListener("click", () => nudge(-1));
    wrap.querySelector(".marquee-btn.next")?.addEventListener("click", () => nudge(1));
  });

  // Side navigation: highlight the section currently in view.
  const navLinks = document.querySelectorAll(".sidenav a");
  const sections = document.querySelectorAll("section.section");
  const setActive = (id) => navLinks.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + id));
  if (hasIO) {
    const so = new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting) setActive(e.target.id);
    }, { threshold: 0, rootMargin: "-30% 0px -60% 0px" });
    sections.forEach(s => so.observe(s));
  }
  // The last section can't scroll into the active band, so light it at the bottom.
  const atBottom = () => {
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) {
      const lastSection = sections[sections.length - 1];
      if (lastSection) setActive(lastSection.id);
    }
  };
  window.addEventListener("scroll", atBottom, { passive: true });
});
