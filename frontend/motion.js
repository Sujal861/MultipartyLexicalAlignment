// 21st-Century Motion Graphics Engine
// Pure vanilla canvas physics, pointer-reactive parallax, eye-tracking mascot,
// sliding segmented glider, animated counters, and interactive fraction pie.

window.StudioMotion = (() => {
  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- 1. Pointer-Reactive Parallax & Robot Eye Tracking ----------
  const shapes = Array.from(document.querySelectorAll(".float-shape"));
  const pupils = Array.from(document.querySelectorAll(".pupil, .pupil-shine"));
  const eyelids = Array.from(document.querySelectorAll(".eyelid"));
  const mascotBox = document.getElementById("header-mascot");

  let targetX = 0;
  let targetY = 0;
  let curX = 0;
  let curY = 0;

  if (!prefersReduced) {
    window.addEventListener("pointermove", (e) => {
      targetX = e.clientX - window.innerWidth / 2;
      targetY = e.clientY - window.innerHeight / 2;

      // Eye tracking relative to mascot center
      if (mascotBox) {
        const rect = mascotBox.getBoundingClientRect();
        const dx = e.clientX - (rect.left + rect.width / 2);
        const dy = e.clientY - (rect.top + rect.height / 2);
        const angle = Math.atan2(dy, dx);
        const dist = Math.min(2.6, Math.hypot(dx, dy) / 140);
        const ox = Math.cos(angle) * dist;
        const oy = Math.sin(angle) * dist;

        for (const p of pupils) {
          const baseX = parseFloat(p.dataset.cx || "0");
          const baseY = parseFloat(p.dataset.cy || "0");
          p.setAttribute("cx", (baseX + ox).toFixed(2));
          p.setAttribute("cy", (baseY + oy).toFixed(2));
        }
      }
    });

    function parallaxLoop() {
      curX += (targetX - curX) * 0.06;
      curY += (targetY - curY) * 0.06;
      for (const s of shapes) {
        const depth = parseFloat(s.dataset.depth || "0.03");
        s.style.transform = `translate3d(${(curX * depth).toFixed(1)}px, ${(curY * depth).toFixed(1)}px, 0)`;
      }
      requestAnimationFrame(parallaxLoop);
    }
    requestAnimationFrame(parallaxLoop);

    // Natural random eye blinking for Math Buddy
    function scheduleBlink() {
      const delay = 2600 + Math.random() * 3400;
      setTimeout(() => {
        for (const lid of eyelids) {
          lid.setAttribute("height", "13");
        }
        setTimeout(() => {
          for (const lid of eyelids) {
            lid.setAttribute("height", "0");
          }
          scheduleBlink();
        }, 130);
      }, delay);
    }
    scheduleBlink();
  }

  function setMascotMood(mood) {
    if (!mascotBox) return;
    mascotBox.dataset.mood = "idle";
    void mascotBox.offsetWidth; // reflow to restart animation
    mascotBox.dataset.mood = mood;
    const mouth = document.getElementById("mascot-mouth");
    if (mouth) {
      if (mood === "happy") {
        mouth.setAttribute("d", "M25 50 C30 59 42 59 47 50");
      } else if (mood === "curious") {
        mouth.setAttribute("d", "M31 53 C34 50 38 50 41 53");
      } else {
        mouth.setAttribute("d", "M27 52 C31 56 41 56 45 52");
      }
    }
    setTimeout(() => {
      if (mascotBox.dataset.mood === mood) {
        mascotBox.dataset.mood = "idle";
        if (mouth) mouth.setAttribute("d", "M27 52 C31 56 41 56 45 52");
      }
    }, 1100);
  }

  if (mascotBox) {
    mascotBox.addEventListener("click", () => {
      setMascotMood("happy");
      const r = mascotBox.getBoundingClientRect();
      burstConfetti(r.left + r.width / 2, r.top + r.height / 2, 22);
    });
  }

  // ---------- 2. Physics-Based Cut-Paper Confetti Engine ----------
  const canvas = document.getElementById("confetti-canvas");
  const ctx = canvas ? canvas.getContext("2d") : null;
  let particles = [];
  let animRunning = false;

  const palette = ["#FFC83D", "#12B76A", "#2455FF", "#FF6B35", "#8E44EC", "#0D9D8E", "#F04462"];
  const glyphs = ["½", "¼", "¾", "★", "+"];

  function resizeCanvas() {
    if (!canvas) return;
    canvas.width = window.innerWidth * window.devicePixelRatio;
    canvas.height = window.innerHeight * window.devicePixelRatio;
    if (ctx) ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
  }
  resizeCanvas();
  window.addEventListener("resize", resizeCanvas);

  function burstConfetti(originX, originY, count = 48) {
    if (!ctx || prefersReduced) return;
    for (let i = 0; i < count; i += 1) {
      const angle = Math.random() * Math.PI * 2;
      const speed = 4 + Math.random() * 9.5;
      const kind = Math.random() < 0.24 ? "glyph" : Math.random() < 0.55 ? "rect" : "circle";
      particles.push({
        x: originX,
        y: originY,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - (3.5 + Math.random() * 4.5),
        size: kind === "glyph" ? 14 + Math.random() * 8 : 6 + Math.random() * 7,
        color: palette[Math.floor(Math.random() * palette.length)],
        rotation: Math.random() * Math.PI * 2,
        vRot: (Math.random() - 0.5) * 0.28,
        life: 1,
        decay: 0.011 + Math.random() * 0.009,
        kind,
        glyph: glyphs[Math.floor(Math.random() * glyphs.length)],
      });
    }
    if (!animRunning) {
      animRunning = true;
      requestAnimationFrame(stepConfetti);
    }
  }

  function stepConfetti() {
    if (!ctx || !canvas) return;
    ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
    const next = [];
    for (const p of particles) {
      p.x += p.vx;
      p.y += p.vy;
      p.vy += 0.28; // gravity
      p.vx *= 0.986; // air drag
      p.rotation += p.vRot;
      p.life -= p.decay;
      if (p.life <= 0) continue;

      ctx.save();
      ctx.globalAlpha = Math.max(0, p.life);
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rotation);

      if (p.kind === "rect") {
        ctx.fillStyle = p.color;
        ctx.strokeStyle = "#1C2331";
        ctx.lineWidth = 1.4;
        ctx.fillRect(-p.size / 2, -p.size / 3, p.size, p.size * 0.66);
        ctx.strokeRect(-p.size / 2, -p.size / 3, p.size, p.size * 0.66);
      } else if (p.kind === "circle") {
        ctx.fillStyle = p.color;
        ctx.strokeStyle = "#1C2331";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(0, 0, p.size / 2.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.font = `800 ${p.size}px "Bricolage Grotesque", sans-serif`;
        ctx.fillStyle = p.color;
        ctx.strokeStyle = "#1C2331";
        ctx.lineWidth = 2.6;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.strokeText(p.glyph, 0, 0);
        ctx.fillText(p.glyph, 0, 0);
      }

      ctx.restore();
      next.push(p);
    }
    particles = next;
    if (particles.length > 0) {
      requestAnimationFrame(stepConfetti);
    } else {
      animRunning = false;
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
    }
  }

  // ---------- 3. Sliding Segmented Bar Glider ----------
  function moveGlider(activeBtn) {
    const glider = document.getElementById("speaker-glider");
    const bar = document.getElementById("speaker-segmented");
    if (!glider || !bar || !activeBtn) return;
    const barRect = bar.getBoundingClientRect();
    const btnRect = activeBtn.getBoundingClientRect();
    glider.style.width = `${btnRect.width}px`;
    glider.style.transform = `translateX(${btnRect.left - barRect.left - 4}px)`;
  }

  // ---------- 4. Animated Percentage Counter ----------
  let lastPercent = 0;
  function animatePercent(el, targetPct, finalLabel) {
    if (!el) return;
    if (prefersReduced || Math.abs(targetPct - lastPercent) < 0.01) {
      el.textContent = finalLabel;
      lastPercent = targetPct;
      return;
    }
    const startPct = lastPercent;
    const startTime = performance.now();
    const duration = 560;

    function tick(now) {
      const t = Math.min(1, (now - startTime) / duration);
      // easeOutBack-ish gentle settle
      const eased = 1 - Math.pow(1 - t, 3);
      const val = startPct + (targetPct - startPct) * eased;
      el.textContent = t < 1 ? `${Math.round(val)}%` : finalLabel;
      if (t < 1) {
        requestAnimationFrame(tick);
      } else {
        lastPercent = targetPct;
        if (targetPct > startPct) {
          el.classList.remove("pop");
          void el.offsetWidth;
          el.classList.add("pop");
        }
      }
    }
    requestAnimationFrame(tick);
  }

  // ---------- 5. Interactive Mini Fraction Pie ----------
  const pieStates = [
    { num: 1, den: 2, color: "#2455FF" },
    { num: 2, den: 4, color: "#12B76A" },
    { num: 3, den: 4, color: "#FF6B35" },
    { num: 1, den: 3, color: "#8E44EC" },
    { num: 2, den: 3, color: "#0D9D8E" },
    { num: 4, den: 4, color: "#FFC83D" },
  ];
  let pieIdx = 0;

  function renderPie() {
    const svg = document.getElementById("mini-pie-svg");
    const numEl = document.getElementById("pie-frac-num");
    const denEl = document.getElementById("pie-frac-den");
    if (!svg || !numEl || !denEl) return;

    const { num, den, color } = pieStates[pieIdx];
    const cx = 22;
    const cy = 22;
    const r = 18;
    let markup = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="#FFFDF8" stroke="#1C2331" stroke-width="2.5"/>`;

    for (let i = 0; i < den; i += 1) {
      const a0 = (i / den) * Math.PI * 2 - Math.PI / 2;
      const a1 = ((i + 1) / den) * Math.PI * 2 - Math.PI / 2;
      if (den === 1) {
        markup += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${color}" stroke="#1C2331" stroke-width="2.5"/>`;
      } else {
        const x0 = cx + Math.cos(a0) * r;
        const y0 = cy + Math.sin(a0) * r;
        const x1 = cx + Math.cos(a1) * r;
        const y1 = cy + Math.sin(a1) * r;
        const fill = i < num ? color : "#FFFDF8";
        markup += `<path d="M ${cx} ${cy} L ${x0.toFixed(2)} ${y0.toFixed(2)} A ${r} ${r} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)} Z" fill="${fill}" stroke="#1C2331" stroke-width="2"/>`;
      }
    }
    svg.innerHTML = markup;
    numEl.textContent = String(num);
    denEl.textContent = String(den);
  }

  const pieBtn = document.getElementById("mini-pie-btn");
  if (pieBtn) {
    renderPie();
    pieBtn.addEventListener("click", () => {
      pieIdx = (pieIdx + 1) % pieStates.length;
      renderPie();
      const svg = document.getElementById("mini-pie-svg");
      if (svg && !prefersReduced) {
        svg.animate(
          [
            { transform: "rotate(-28deg) scale(0.86)" },
            { transform: "rotate(6deg) scale(1.08)" },
            { transform: "rotate(0deg) scale(1)" },
          ],
          { duration: 360, easing: "cubic-bezier(0.34, 1.56, 0.64, 1)" }
        );
      }
    });
  }

  // ---------- 6. Wiggle Utility ----------
  function wiggle(el) {
    if (!el || prefersReduced) return;
    el.classList.remove("wiggle");
    void el.offsetWidth;
    el.classList.add("wiggle");
  }

  return {
    burstConfetti,
    setMascotMood,
    moveGlider,
    animatePercent,
    wiggle,
  };
})();
