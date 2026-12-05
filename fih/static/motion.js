/* fih motion layer: ambient particle field, boot reveal, message entrances, pointer
   spotlight and ripples. Purely presentational: it never changes app state.
   Off under prefers-reduced-motion; Alt+M toggles and the choice is remembered. */
(() => {
  "use strict";
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const stored = () => { try { return localStorage.getItem("fih-motion"); } catch { return null; } };
  const store = value => { try { localStorage.setItem("fih-motion", value); } catch { /* private window */ } };
  const enabled = () => !reduce.matches && stored() !== "off";

  function boot() {
    if (!enabled()) return;
    const overlay = document.createElement("div");
    overlay.id = "fih-boot";
    overlay.setAttribute("aria-hidden", "true");
    overlay.innerHTML = '<div><svg viewBox="0 0 36 40"><path d="M4 7 18 0l14 7v9L18 23 4 16Z"/><path d="m4 22 14 7 14-7v8l-14 8L4 30Z"/><path d="m11 10 7-3 7 3-7 4Z"/></svg><div class="word">FIH</div></div>';
    document.body.appendChild(overlay);
    setTimeout(() => overlay.classList.add("done"), 1500);
    setTimeout(() => overlay.remove(), 2400);
  }

  /* Ambient field: drifting points linked by faint lines, attracted to the pointer.
     Density scales with screen area; pauses when the tab is hidden. */
  function field() {
    const canvas = document.createElement("canvas");
    canvas.id = "fih-field";
    canvas.setAttribute("aria-hidden", "true");
    document.body.prepend(canvas);
    const ctx = canvas.getContext("2d");
    let w = 0, h = 0, dpr = 1, points = [], raf = 0, last = 0;
    const pointer = { x: -1e4, y: -1e4, active: false };
    let busy = 0;
    function resize() {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.width = innerWidth * dpr; h = canvas.height = innerHeight * dpr;
      canvas.style.width = innerWidth + "px"; canvas.style.height = innerHeight + "px";
      const count = Math.min(140, Math.round(innerWidth * innerHeight / 14000));
      points = Array.from({ length: count }, () => ({
        x: Math.random() * w, y: Math.random() * h,
        vx: (Math.random() - .5) * .25 * dpr, vy: (Math.random() - .5) * .25 * dpr,
        r: (Math.random() * 1.3 + .4) * dpr, t: Math.random() * Math.PI * 2,
      }));
    }
    function frame(now) {
      raf = requestAnimationFrame(frame);
      if (!enabled() || document.hidden) { ctx.clearRect(0, 0, w, h); return; }
      const dt = Math.min(48, now - (last || now)); last = now;
      const speed = 1 + busy * 2.2;
      busy += ((document.body.classList.contains("fih-busy") ? 1 : 0) - busy) * .04;
      ctx.clearRect(0, 0, w, h);
      const link = 130 * dpr, link2 = link * link;
      for (const p of points) {
        p.t += dt * .0012;
        p.x += p.vx * speed * dt * .06; p.y += p.vy * speed * dt * .06;
        if (pointer.active) {
          const dx = pointer.x - p.x, dy = pointer.y - p.y, d2 = dx * dx + dy * dy;
          if (d2 < 220 * 220 * dpr * dpr) { p.x += dx * .0009 * dt; p.y += dy * .0009 * dt; }
        }
        if (p.x < -20) p.x = w + 20; else if (p.x > w + 20) p.x = -20;
        if (p.y < -20) p.y = h + 20; else if (p.y > h + 20) p.y = -20;
      }
      for (let i = 0; i < points.length; i++) {
        const a = points[i];
        for (let j = i + 1; j < points.length; j++) {
          const b = points[j], dx = a.x - b.x, dy = a.y - b.y, d2 = dx * dx + dy * dy;
          if (d2 < link2) {
            ctx.strokeStyle = `rgba(255,255,255,${(1 - d2 / link2) * (.12 + busy * .14)})`;
            ctx.lineWidth = dpr * .6; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
          }
        }
        const glow = .35 + Math.sin(a.t) * .25 + busy * .25;
        ctx.fillStyle = `rgba(255,255,255,${glow})`;
        ctx.beginPath(); ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2); ctx.fill();
      }
      if (pointer.active) {
        const g = ctx.createRadialGradient(pointer.x, pointer.y, 0, pointer.x, pointer.y, 260 * dpr);
        g.addColorStop(0, "rgba(255,255,255,.05)"); g.addColorStop(1, "rgba(255,255,255,0)");
        ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
      }
    }
    addEventListener("resize", resize, { passive: true });
    addEventListener("pointermove", e => { pointer.x = e.clientX * dpr; pointer.y = e.clientY * dpr; pointer.active = true; }, { passive: true });
    addEventListener("pointerleave", () => { pointer.active = false; });
    resize(); raf = requestAnimationFrame(frame);
  }

  /* Tag new messages for the entrance animation; mark the streaming one as live;
     reflect generation state on <body> so the brand, composer and field react. */
  function observe() {
    const seen = new WeakSet();
    const view = document.getElementById("view");
    const sweep = () => {
      let streaming = false;
      document.querySelectorAll(".message").forEach(node => {
        if (!seen.has(node)) { seen.add(node); if (enabled()) node.classList.add("fih-enter"); }
        const live = !!node.querySelector(".streaming-cursor");
        node.classList.toggle("fih-live", live && enabled());
        streaming = streaming || live;
      });
      document.querySelectorAll(".chip,.cards-grid>*,.message-body,.inspector-block,.composer").forEach(node => node.classList.add("fih-spot"));
      const stop = [...document.querySelectorAll("button")].some(b => /\bstop\b/i.test(b.textContent || "") && b.offsetParent);
      document.body.classList.toggle("fih-busy", streaming || stop);
    };
    let queued = false;
    new MutationObserver(() => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; sweep(); }); } })
      .observe(document.body, { childList: true, subtree: true, characterData: false });
    if (view) {
      let lastFirst = null;
      new MutationObserver(() => {
        const first = view.firstElementChild;
        if (first && first !== lastFirst && enabled()) {
          lastFirst = first; view.classList.remove("fih-swap"); void view.offsetWidth; view.classList.add("fih-swap");
        }
      }).observe(view, { childList: true });
    }
    sweep();
  }

  function pointerEffects() {
    document.addEventListener("pointermove", e => {
      const target = e.target.closest && e.target.closest(".fih-spot");
      if (!target) return;
      const r = target.getBoundingClientRect();
      target.style.setProperty("--mx", `${e.clientX - r.left}px`);
      target.style.setProperty("--my", `${e.clientY - r.top}px`);
    }, { passive: true });
    document.addEventListener("pointerdown", e => {
      const button = e.target.closest && e.target.closest("button");
      if (!button || !enabled()) return;
      const r = button.getBoundingClientRect(), size = Math.max(r.width, r.height);
      const ripple = document.createElement("span");
      ripple.className = "fih-ripple";
      ripple.style.cssText = `width:${size}px;height:${size}px;left:${e.clientX - r.left - size / 2}px;top:${e.clientY - r.top - size / 2}px`;
      if (getComputedStyle(button).position === "static") button.style.position = "relative";
      button.style.overflow = "hidden"; button.appendChild(ripple);
      setTimeout(() => ripple.remove(), 650);
    });
  }

  function toggle() {
    const toast = document.createElement("div");
    toast.id = "fih-motion-toast"; toast.setAttribute("role", "status");
    document.body.appendChild(toast);
    const apply = () => document.body.classList.toggle("fih-still", !enabled());
    addEventListener("keydown", e => {
      if (e.altKey && (e.key === "m" || e.key === "M")) {
        store(enabled() ? "off" : "on"); apply();
        toast.textContent = `Motion ${enabled() ? "on" : "off"} · Alt+M`;
        toast.classList.add("show"); setTimeout(() => toast.classList.remove("show"), 1600);
      }
    });
    reduce.addEventListener?.("change", apply);
    apply();
  }

  function start() { boot(); field(); observe(); pointerEffects(); toggle(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
