// Multi-Party Lexical Alignment Studio Client
// Live WebSocket sync, SQLite-backed rooms, dynamic participants, robot strategy,
// safe span-based highlighting, stopword filter, voice input, timeline chart, and exports.

const urlParams = new URLSearchParams(window.location.search);
let currentSessionId = (urlParams.get("room") || "default").replace(/[^a-zA-Z0-9_-]/g, "") || "default";
const RING_CIRCUMFERENCE = 2 * Math.PI * 50;
let lastConfirmedCount = 0;
let glossaryLoaded = false;
let excludeStopwords = false;
let selectedSpeakerId = "student_a";
let currentParticipants = [];
let ws = null;
let wsReconnectTimer = null;

const STRATEGY_DESCRIPTIONS = {
  conservative: "Avoids echoing exact phrases verbatim so learners lead initiation & establishment.",
  balanced: "Naturally echoes key terms and invites peer elaboration.",
  mirroring: "Actively mirrors learners' exact wording to boost lexical convergence.",
};

const els = {
  sessionBadgeText: document.getElementById("session-badge-text"),
  wsDot: document.getElementById("ws-dot"),
  aiEnginePill: document.getElementById("ai-engine-pill"),
  copyLinkBtn: document.getElementById("copy-link-btn"),
  shareDrawer: document.getElementById("share-drawer"),
  closeShareBtn: document.getElementById("close-share-btn"),
  shareUrlInput: document.getElementById("share-url-input"),
  shareCopyBtn: document.getElementById("share-copy-btn"),
  shareOpenLink: document.getElementById("share-open-link"),
  shareHint: document.getElementById("share-hint"),
  shareCopyStatus: document.getElementById("share-copy-status"),
  tabButtons: Array.from(document.querySelectorAll(".tab-btn")),
  tabExprCount: document.getElementById("tab-expr-count"),
  views: {
    room: document.getElementById("view-room"),
    metrics: document.getElementById("view-metrics"),
  },
  toggleRoomBtn: document.getElementById("toggle-room-btn"),
  closeRoomBtn: document.getElementById("close-room-btn"),
  roomDrawer: document.getElementById("room-drawer"),
  joinRoomForm: document.getElementById("join-room-form"),
  roomIdInput: document.getElementById("room-id-input"),
  strategyButtons: Array.from(document.querySelectorAll("#strategy-toggle .toggle-pill")),
  strategyDesc: document.getElementById("strategy-desc"),
  participantsManagerList: document.getElementById("participants-manager-list"),
  addParticipantForm: document.getElementById("add-participant-form"),
  newParticipantName: document.getElementById("new-participant-name"),
  pendingBox: document.getElementById("pending-suggestion-box"),
  agreementStars: document.getElementById("agreement-stars"),
  pendingAgreementCount: document.getElementById("pending-agreement-count"),
  pendingMessage: document.getElementById("pending-message"),
  pendingMeta: document.getElementById("pending-meta"),
  confirmYesBtn: document.getElementById("confirm-yes-btn"),
  confirmNoBtn: document.getElementById("confirm-no-btn"),
  chatMessages: document.getElementById("chat-messages"),
  typingIndicator: document.getElementById("typing-indicator"),
  messageForm: document.getElementById("message-form"),
  speakerSegmented: document.getElementById("speaker-segmented"),
  speakerSelect: document.getElementById("speaker-select"),
  addresseeSelect: document.getElementById("addressee-select"),
  messageInput: document.getElementById("message-input"),
  micBtn: document.getElementById("mic-btn"),
  composerStatus: document.getElementById("composer-status"),
  resetBtn: document.getElementById("reset-session-btn"),
  toggleGlossaryBtn: document.getElementById("toggle-glossary-btn"),
  closeGlossaryBtn: document.getElementById("close-glossary-btn"),
  glossaryDrawer: document.getElementById("glossary-drawer"),
  glossaryCardsGrid: document.getElementById("glossary-cards-grid"),
  overallAlignment: document.getElementById("overall-alignment"),
  overallAlignmentDetail: document.getElementById("overall-alignment-detail"),
  alignmentRingFill: document.getElementById("alignment-ring-fill"),
  miniSharedCount: document.getElementById("mini-shared-count"),
  miniIeRobot: document.getElementById("mini-ie-robot"),
  miniEseRobot: document.getElementById("mini-ese-robot"),
  confirmedCountPill: document.getElementById("confirmed-count-pill"),
  unconfirmedCountPill: document.getElementById("unconfirmed-count-pill"),
  rejectedCountPill: document.getElementById("rejected-count-pill"),
  confirmedList: document.getElementById("confirmed-list"),
  unconfirmedList: document.getElementById("unconfirmed-list"),
  rejectedList: document.getElementById("rejected-list"),
  stopwordToggleBtn: document.getElementById("stopword-toggle-btn"),
  exportCsvBtn: document.getElementById("export-csv-btn"),
  exportJsonBtn: document.getElementById("export-json-btn"),
  chartIe: document.getElementById("chart-ie"),
  chartEse: document.getElementById("chart-ese"),
  chartEr: document.getElementById("chart-er"),
  chartEe: document.getElementById("chart-ee"),
  timelineChart: document.getElementById("timeline-chart"),
  pairwiseNote: document.getElementById("pairwise-note"),
  liveComparisonGrid: document.getElementById("live-comparison-grid"),
  vocabOverlapValue: document.getElementById("vocab-overlap-value"),
  vocabOverlapDetail: document.getElementById("vocab-overlap-detail"),
  sharedExprBadge: document.getElementById("shared-expr-badge"),
  sharedExprTable: document.getElementById("shared-expr-table"),
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function participantName(id) {
  if (!id || id === "all") return "All";
  const found = currentParticipants.find((p) => p.participant_id === id);
  if (found) return found.role === "robot" ? "Robot" : found.name;
  if (id === "robot") return "Robot";
  return id.replace(/_/g, " ");
}

function dotClassFor(p, idx) {
  if (p.role === "robot") return "dot-r";
  const map = { student_a: "dot-a", student_b: "dot-b", student_c: "dot-c", student_d: "dot-d" };
  if (map[p.participant_id]) return map[p.participant_id];
  return ["dot-a", "dot-b", "dot-c", "dot-d"][idx % 4];
}

function colorFor(id) {
  if (id === "robot") return "#0EA59A";
  if (id === "student_b") return "#7C3AED";
  if (id === "student_c") return "#F59E0B";
  if (id === "student_d") return "#EC4899";
  return "#2563EB";
}

function starSvg(filled) {
  return `
    <span class="star-slot ${filled ? "filled" : ""}" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="13" height="13">
        <path d="M12 2.5l2.9 5.9 6.5.9-4.7 4.6 1.1 6.5L12 17.3l-5.8 3.1 1.1-6.5-4.7-4.6 6.5-.9L12 2.5Z"
          fill="${filled ? "#10B981" : "transparent"}"
          stroke="${filled ? "#047857" : "#92400E"}" stroke-width="2" stroke-linejoin="round"/>
      </svg>
    </span>`;
}

function avatarHtml(msg) {
  if (msg.role === "robot") {
    return `<div class="msg-avatar" style="color:#0EA59A" aria-hidden="true">AI</div>`;
  }
  const initial = escapeHtml((msg.speaker_name || "S").slice(0, 1).toUpperCase());
  return `<div class="msg-avatar" style="color:${colorFor(msg.speaker_id)}" aria-hidden="true">${initial}</div>`;
}

// Safe plain-text span highlighting — prevents HTML attribute corruption.
function highlightSharedText(rawText, speakerId, sharedExpressions) {
  if (!rawText) return "";
  if (!sharedExpressions || !sharedExpressions.length) return escapeHtml(rawText);

  const candidates = [...sharedExpressions]
    .filter((se) => se.length >= 2 || se.expression.length >= 5)
    .sort((a, b) => b.length - a.length || b.expression.length - a.expression.length)
    .slice(0, 12);

  const spans = [];
  const lower = rawText.toLowerCase();

  for (const se of candidates) {
    const isEstablisher = se.established_by === speakerId;
    const isInitiator = se.initiated_by === speakerId;
    const cls = isEstablisher ? "hl-legend hl-est" : isInitiator ? "hl-legend hl-init" : "";
    if (!cls) continue;

    const re = new RegExp(`\\b${escapeRegex(se.expression.toLowerCase())}\\b`, "g");
    let m;
    while ((m = re.exec(lower)) !== null) {
      const start = m.index;
      const end = start + m[0].length;
      const overlaps = spans.some((s) => !(end <= s.start || start >= s.end));
      if (!overlaps) spans.push({ start, end, cls });
    }
  }

  if (!spans.length) return escapeHtml(rawText);
  spans.sort((a, b) => a.start - b.start);

  let out = "";
  let cursor = 0;
  for (const sp of spans) {
    if (sp.start > cursor) out += escapeHtml(rawText.slice(cursor, sp.start));
    out += `<span class="${sp.cls}">${escapeHtml(rawText.slice(sp.start, sp.end))}</span>`;
    cursor = sp.end;
  }
  if (cursor < rawText.length) out += escapeHtml(rawText.slice(cursor));
  return out;
}

function pickPrimaryTag(events) {
  if (!events || !events.length) return null;
  for (const raw of events) {
    if (raw === "suggestion:confirmed" || raw === "feedback:confirmed") return { text: "Confirmed", cls: "good" };
    if (raw === "suggestion:rejected" || raw === "feedback:rejected") return { text: "Rejected", cls: "bad" };
    if (raw === "suggestion:agreement_recorded") return { text: "1 of 2 agreed", cls: "warn" };
    if (raw === "suggestion:duplicate_agreement_ignored") return { text: "Duplicate Yes ignored", cls: "warn" };
    if (raw === "suggestion:ignored_robot") return { text: "Robot cannot vote", cls: "" };
    if (raw.startsWith("no_adoption:")) {
      return { text: raw.split(":")[2] === "question" ? "Question · no adoption" : "Unclear · no adoption", cls: "warn" };
    }
    if (raw.startsWith("semantic_candidate:")) {
      return { text: `Similar to “${raw.split(":")[1].replace(/_/g, " ")}” (unconfirmed)`, cls: "warn" };
    }
    if (raw.startsWith("adopted:")) return { text: `Adopted: ${raw.split(":")[1].replace(/_/g, " ")}`, cls: "good" };
    if (raw.startsWith("introduced:")) return { text: `Introduced: ${raw.split(":")[1].replace(/_/g, " ")}`, cls: "good" };
  }
  return null;
}

function syncParticipantsUI(participants) {
  currentParticipants = participants || [];
  if (!currentParticipants.some((p) => p.participant_id === selectedSpeakerId)) {
    const firstHuman = currentParticipants.find((p) => p.role === "human");
    selectedSpeakerId = firstHuman ? firstHuman.participant_id : "robot";
  }

  // Dynamic segmented speaker picker
  const ordered = [
    ...currentParticipants.filter((p) => p.role === "human"),
    ...currentParticipants.filter((p) => p.role === "robot"),
  ];
  els.speakerSegmented.innerHTML = `<div id="speaker-glider" class="segment-glider" aria-hidden="true"></div>`;
  els.speakerSelect.innerHTML = "";
  const prevAddr = els.addresseeSelect.value || "all";
  els.addresseeSelect.innerHTML = `<option value="all">to All</option>`;

  ordered.forEach((p, idx) => {
    const display = p.role === "robot" ? "Robot" : p.name;
    const active = p.participant_id === selectedSpeakerId;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `avatar-btn${active ? " active" : ""}`;
    btn.dataset.speakerId = p.participant_id;
    btn.setAttribute("aria-pressed", String(active));
    btn.innerHTML = `<span class="dot ${dotClassFor(p, idx)}" aria-hidden="true"></span><span>${escapeHtml(display)}</span>`;
    btn.addEventListener("click", () => selectSpeaker(p.participant_id));
    els.speakerSegmented.appendChild(btn);

    const opt = document.createElement("option");
    opt.value = p.participant_id;
    opt.textContent = p.name;
    opt.selected = active;
    els.speakerSelect.appendChild(opt);

    const aopt = document.createElement("option");
    aopt.value = p.participant_id;
    aopt.textContent = `to ${display}`;
    els.addresseeSelect.appendChild(aopt);
  });

  if ([...els.addresseeSelect.options].some((o) => o.value === prevAddr)) {
    els.addresseeSelect.value = prevAddr;
  }

  const activeBtn = els.speakerSegmented.querySelector(".avatar-btn.active");
  if (activeBtn && window.StudioMotion) {
    requestAnimationFrame(() => window.StudioMotion.moveGlider(activeBtn));
  }
  els.messageInput.placeholder = `Write a message as ${participantName(selectedSpeakerId)}…`;

  // Room Drawer participant rename list
  els.participantsManagerList.innerHTML = ordered
    .map(
      (p) => `
      <div class="participant-row">
        <span class="participant-role">${escapeHtml(p.role)}</span>
        <input type="text" maxlength="60" value="${escapeHtml(p.name)}" data-rename-id="${escapeHtml(p.participant_id)}" />
        <button type="button" class="neu-btn" data-save-pid="${escapeHtml(p.participant_id)}">Save</button>
      </div>`
    )
    .join("");

  els.participantsManagerList.querySelectorAll("[data-save-pid]").forEach((saveBtn) => {
    saveBtn.addEventListener("click", async () => {
      const pid = saveBtn.dataset.savePid;
      const input = els.participantsManagerList.querySelector(`[data-rename-id="${pid}"]`);
      const name = input ? input.value.trim() : "";
      if (!name) return;
      const res = await fetch(`/api/sessions/${encodeURIComponent(currentSessionId)}/participants/${encodeURIComponent(pid)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      if (res.ok) renderState(await res.json());
    });
  });
}

function selectSpeaker(pid) {
  selectedSpeakerId = pid;
  els.speakerSelect.value = pid;
  els.messageInput.placeholder = `Write a message as ${participantName(pid)}…`;
  let activeBtn = null;
  els.speakerSegmented.querySelectorAll(".avatar-btn").forEach((btn) => {
    const active = btn.dataset.speakerId === pid;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
    if (active) activeBtn = btn;
  });
  if (activeBtn && window.StudioMotion) window.StudioMotion.moveGlider(activeBtn);
}

function renderBarGroup(container, rows) {
  if (!container) return;
  container.innerHTML = rows
    .map((r) => {
      const pct = Math.max(0, Math.min(100, r.value * 100));
      return `
        <div class="bar-row">
          <span>${escapeHtml(r.label)}</span>
          <div class="bar-track"><div class="bar-fill ${r.cls}" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="bar-val">${r.value.toFixed(2)}</span>
        </div>`;
    })
    .join("");
}

function renderTimeline(timeline) {
  if (!timeline || timeline.length < 2) {
    els.timelineChart.innerHTML = `<p class="empty-note">Timeline appears after 2 or more dialogue turns.</p>`;
    return;
  }
  const w = 760;
  const h = 190;
  const padL = 34;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const xOf = (i) => padL + (i / (timeline.length - 1)) * plotW;
  const yOf = (val) => padT + (1 - Math.max(0, Math.min(1, val))) * plotH;

  const series = [
    { key: "IE_robot", color: "#0EA59A" },
    { key: "EsE_robot", color: "#10B981" },
    { key: "ER_robot", color: "#2563EB" },
    { key: "EE_students", color: "#7C3AED" },
  ];

  const grid = [0, 0.25, 0.5, 0.75, 1]
    .map((v) => {
      const y = yOf(v);
      return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#C9D2E0" stroke-dasharray="3 5" stroke-width="1"/>
              <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#6C7A90">${v.toFixed(2)}</text>`;
    })
    .join("");

  const paths = series
    .map((s) => {
      const d = timeline
        .map((pt, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(pt[s.key] || 0).toFixed(1)}`)
        .join(" ");
      const lastPt = timeline[timeline.length - 1];
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
              <circle cx="${xOf(timeline.length - 1).toFixed(1)}" cy="${yOf(lastPt[s.key] || 0).toFixed(1)}" r="4" fill="${s.color}"/>`;
    })
    .join("");

  const xLabels = `<text x="${padL}" y="${h - 6}" font-size="10" fill="#6C7A90">Turn ${timeline[0].turn}</text>
                   <text x="${w - padR}" y="${h - 6}" text-anchor="end" font-size="10" fill="#6C7A90">Turn ${timeline[timeline.length - 1].turn}</text>`;

  els.timelineChart.innerHTML = `<svg class="timeline-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Turn-by-turn alignment timeline">${grid}${paths}${xLabels}</svg>`;
}

function renderMultipartyTab(mp) {
  if (!mp) return;
  els.tabExprCount.textContent = String(mp.total_shared_expressions);
  els.miniSharedCount.textContent = String(mp.total_shared_expressions);
  els.miniIeRobot.textContent = mp.robot_metrics.IE.toFixed(2);
  els.miniEseRobot.textContent = mp.robot_metrics.EsE.toFixed(2);

  const groups = [
    { label: "Robot", cls: "robot", m: mp.robot_metrics },
    { label: "Students", cls: "students", m: mp.students_metrics },
    ...currentParticipants
      .filter((p) => p.role === "human")
      .map((p, idx) => ({
        label: p.name,
        cls: ["student_a", "student_b", "student_c", "student_d"][idx % 4],
        m: mp.per_speaker[p.participant_id] || { IE: 0, EsE: 0, ER: 0, EE: 0 },
      })),
  ];

  renderBarGroup(els.chartIe, groups.map((g) => ({ label: g.label, cls: g.cls, value: g.m.IE })));
  renderBarGroup(els.chartEse, groups.map((g) => ({ label: g.label, cls: g.cls, value: g.m.EsE })));
  renderBarGroup(els.chartEr, groups.map((g) => ({ label: g.label, cls: g.cls, value: g.m.ER })));
  renderBarGroup(els.chartEe, groups.map((g) => ({ label: g.label, cls: g.cls, value: g.m.EE })));

  renderTimeline(mp.timeline);

  const c = mp.comparison_vs_pairwise;
  if (!c.applicable) {
    els.pairwiseNote.textContent = `Directed turns: ${mp.directed_turn_count} · Broadcast ("to All"): ${mp.broadcast_turn_count}. Choose specific addressees to compare pair-wise intersection.`;
    els.liveComparisonGrid.innerHTML = `
      <div class="cmp-tile"><div class="cmp-label"># Expressions</div><div class="cmp-vals"><span class="cmp-pw">PW N/A</span><span class="cmp-mp">MP ${c.multiparty.count}</span></div></div>
      <div class="cmp-tile"><div class="cmp-label">Avg. Words</div><div class="cmp-vals"><span class="cmp-pw">N/A</span><span class="cmp-mp">${c.multiparty.avg_words}</span></div></div>
      <div class="cmp-tile"><div class="cmp-label">Max Words</div><div class="cmp-vals"><span class="cmp-pw">N/A</span><span class="cmp-mp">${c.multiparty.max_words}</span></div></div>`;
  } else {
    els.pairwiseNote.textContent = `Directed turns: ${mp.directed_turn_count} · Broadcast ("to All"): ${mp.broadcast_turn_count}.`;
    els.liveComparisonGrid.innerHTML = `
      <div class="cmp-tile"><div class="cmp-label"># Expressions</div><div class="cmp-vals"><span class="cmp-pw">PW ${c.pairwise_intersection.count}</span><span class="cmp-mp">MP ${c.multiparty.count}</span></div></div>
      <div class="cmp-tile"><div class="cmp-label">Avg. Words</div><div class="cmp-vals"><span class="cmp-pw">${c.pairwise_intersection.avg_words}</span><span class="cmp-mp">${c.multiparty.avg_words}</span></div></div>
      <div class="cmp-tile"><div class="cmp-label">Max Words</div><div class="cmp-vals"><span class="cmp-pw">${c.pairwise_intersection.max_words}</span><span class="cmp-mp">${c.multiparty.max_words}</span></div></div>`;
  }

  els.vocabOverlapValue.textContent = `${Math.round(mp.vocabulary_overlap * 100)}%`;
  els.vocabOverlapDetail.textContent = `${mp.vocab_intersection_count} shared / ${mp.vocab_union_count} unique tokens`;

  els.sharedExprBadge.textContent = `${mp.total_shared_expressions} expression(s)`;
  if (!mp.shared_expressions.length) {
    els.sharedExprTable.innerHTML = `<p class="empty-note">No shared expressions yet.</p>`;
  } else {
    const rows = mp.shared_expressions
      .map((se) => {
        let pwCell = `<span class="muted">Broadcast</span>`;
        if (se.in_pairwise_intersection === true) pwCell = `<span class="pill-yes">Yes</span>`;
        else if (se.in_pairwise_intersection === false) pwCell = `<span class="pill-miss">Missed</span>`;
        return `
          <tr>
            <td><span class="expr-chip">${escapeHtml(se.expression)}</span></td>
            <td>${se.length}</td>
            <td>${escapeHtml(participantName(se.initiated_by))} <span class="muted">(T${se.initiated_turn})</span></td>
            <td>${escapeHtml(participantName(se.established_by))} <span class="muted">(T${se.established_turn})</span></td>
            <td>${pwCell}</td>
          </tr>`;
      })
      .join("");
    els.sharedExprTable.innerHTML = `
      <table class="data-table">
        <thead><tr><th>Shared Expression</th><th>Words</th><th>Initiated By</th><th>Established By</th><th>In Pair-Wise Int.?</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }
}

function renderState(state) {
  currentSessionId = state.session_id;
  els.sessionBadgeText.textContent = state.session_id;
  if (els.aiEnginePill && state.ai_engine) {
    els.aiEnginePill.textContent = state.ai_engine.external_ai_available
      ? "External AI + Fallback"
      : state.ai_engine.local_embeddings_available
      ? "Local Embeddings"
      : "Local AI Ready";
    els.aiEnginePill.title = state.ai_engine.label;
  }

  // Update robot strategy toggle
  const strat = state.robot_strategy || "balanced";
  els.strategyButtons.forEach((b) => b.classList.toggle("active", b.dataset.strategy === strat));
  els.strategyDesc.textContent = STRATEGY_DESCRIPTIONS[strat] || "";

  syncParticipantsUI(state.participants);

  const pending = state.pending_suggestion;
  if (pending) {
    els.pendingBox.classList.remove("hidden");
    let stars = "";
    for (let i = 0; i < pending.required_agreements; i += 1) stars += starSvg(i < pending.agreement_count);
    els.agreementStars.innerHTML = stars;
    els.pendingAgreementCount.textContent = `${pending.agreement_count} / ${pending.required_agreements}`;
    const agreed = pending.agreed_participants.length ? pending.agreed_participants.map(participantName).join(", ") : "None yet";
    if (pending.suggestion_kind === "semantic_link" && pending.related_expression) {
      const pct = pending.similarity_score != null ? ` (${Math.round(pending.similarity_score * 100)}% similar)` : "";
      els.pendingMessage.textContent = `Are “${pending.standard_term}” and “${pending.related_expression}” the same idea?`;
      els.pendingMeta.textContent = `Semantic match${pct} — not confirmed yet. Agreed: ${agreed}.`;
    } else {
      els.pendingMessage.textContent = `Confirm “${pending.standard_term}” as shared vocabulary?`;
      els.pendingMeta.textContent = `Agreed: ${agreed}.`;
    }
  } else {
    els.pendingBox.classList.add("hidden");
  }

  const sharedExprs = state.multiparty_la ? state.multiparty_la.shared_expressions : [];
  els.chatMessages.innerHTML = "";
  if (!state.messages.length) {
    els.chatMessages.innerHTML = `
      <div class="empty-chat">
        <p class="empty-chat-title">No messages yet</p>
        <p class="empty-chat-sub">Choose a speaker and addressee below, then start typing or use voice input.</p>
      </div>`;
  } else {
    for (const msg of state.messages) {
      const cssRole = msg.role === "robot" ? "robot" : msg.speaker_id === "student_b" ? "student_b" : "student_a";
      const row = document.createElement("div");
      row.className = `msg-row ${cssRole}`;
      const label = msg.role === "robot" ? "Robot" : msg.speaker_name;
      const addr = msg.addressee_id && msg.addressee_id !== "all" ? `<span class="addr-chip">→ ${escapeHtml(participantName(msg.addressee_id))}</span>` : "";
      const tag = pickPrimaryTag(msg.events);
      const richText = highlightSharedText(msg.text, msg.speaker_id, sharedExprs);
      row.innerHTML = `
        ${avatarHtml(msg)}
        <div class="message ${cssRole}">
          <div class="message-header"><span>${escapeHtml(label)}</span>${addr}</div>
          <p class="message-text">${richText}</p>
          ${tag ? `<span class="message-tag ${tag.cls}">${escapeHtml(tag.text)}</span>` : ""}
        </div>`;
      els.chatMessages.appendChild(row);
    }
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  const alignment = state.alignment;
  const pct = Math.max(0, Math.min(100, Number(alignment.overall_alignment_percent) || 0));
  els.alignmentRingFill.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - pct / 100));
  if (window.StudioMotion) window.StudioMotion.animatePercent(els.overallAlignment, pct, alignment.overall_alignment_display);
  else els.overallAlignment.textContent = alignment.overall_alignment_display;
  els.overallAlignmentDetail.textContent = `${alignment.eligible_concept_count} confirmed · ${alignment.total_human_participants} learners`;

  if (alignment.eligible_concept_count > lastConfirmedCount && window.StudioMotion) {
    const r = els.overallAlignment.getBoundingClientRect();
    window.StudioMotion.burstConfetti(r.left + r.width / 2, r.top + r.height / 2, 46);
    window.StudioMotion.setMascotMood("happy");
  }
  lastConfirmedCount = alignment.eligible_concept_count;

  els.confirmedCountPill.textContent = String(alignment.eligible_concepts.length);
  els.unconfirmedCountPill.textContent = String(alignment.unconfirmed_concepts.length);
  els.rejectedCountPill.textContent = String(alignment.rejected_concepts.length);

  els.confirmedList.innerHTML = alignment.eligible_concepts.length
    ? alignment.eligible_concepts
        .map(
          (c) => `
        <div class="concept-card confirmed">
          <div class="concept-title"><span>${escapeHtml(c.standard_term)}</span><span class="status-chip">${c.coverage_percent}%</span></div>
          <div class="coverage-bar"><div class="coverage-fill" style="width:${Math.max(0, Math.min(100, c.coverage_percent))}%"></div></div>
          <div class="concept-meta">Introducer: ${escapeHtml(participantName(c.human_introducer))} · Credited: ${escapeHtml(c.credited_participants.map(participantName).join(", "))}</div>
        </div>`
        )
        .join("")
    : `<p class="empty-note">No confirmed words yet.</p>`;

  els.unconfirmedList.innerHTML = alignment.unconfirmed_concepts.length
    ? alignment.unconfirmed_concepts
        .map(
          (c) => `
        <div class="concept-card unconfirmed">
          <div class="concept-title"><span>${escapeHtml(c.standard_term)}</span><span class="status-chip">Unconfirmed</span></div>
          <div class="concept-meta">Introducer: ${escapeHtml(c.human_introducer ? participantName(c.human_introducer) : "Awaiting child")} · Agreed: ${escapeHtml(c.agreed_participants.length ? c.agreed_participants.map(participantName).join(", ") : "None")}</div>
        </div>`
        )
        .join("")
    : `<p class="empty-note">None waiting.</p>`;

  els.rejectedList.innerHTML = alignment.rejected_concepts.length
    ? alignment.rejected_concepts
        .map(
          (c) => `
        <div class="concept-card rejected">
          <div class="concept-title"><span>${escapeHtml(c.standard_term)}</span><span class="status-chip">Rejected</span></div>
          <div class="concept-meta">Excluded from alignment scores.</div>
        </div>`
        )
        .join("")
    : `<p class="empty-note">None rejected.</p>`;

  renderMultipartyTab(state.multiparty_la);
}

// ---------------- WebSocket Real-Time Sync ----------------
function connectWebSocket(sessionId) {
  if (ws) {
    ws.onclose = null;
    ws.close();
  }
  clearTimeout(wsReconnectTimer);
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${window.location.host}/ws/sessions/${encodeURIComponent(sessionId)}`);
  ws.onopen = () => els.wsDot.classList.remove("offline");
  ws.onmessage = (evt) => {
    try {
      const msg = JSON.parse(evt.data);
      if (msg.type === "state" && msg.state) {
        if (excludeStopwords) fetchState();
        else renderState(msg.state);
      }
    } catch {
      /* ignore malformed frames */
    }
  };
  ws.onclose = () => {
    els.wsDot.classList.add("offline");
    wsReconnectTimer = setTimeout(() => connectWebSocket(currentSessionId), 3000);
  };
}

function setRoomUrl(sid) {
  const url = new URL(window.location.href);
  url.searchParams.set("room", sid);
  window.history.replaceState({}, "", url);
  if (els.shareDrawer && !els.shareDrawer.classList.contains("hidden")) {
    updateShareDrawer();
  }
}

async function fetchState() {
  const res = await fetch(`/api/sessions/${encodeURIComponent(currentSessionId)}?exclude_stopwords=${excludeStopwords}`);
  if (!res.ok) return;
  renderState(await res.json());
}

async function ensureAndOpenRoom(sid) {
  const clean = sid.trim().replace(/[^a-zA-Z0-9_-]/g, "");
  if (!clean) return;
  let res = await fetch(`/api/sessions/${encodeURIComponent(clean)}?exclude_stopwords=${excludeStopwords}`);
  if (res.status === 404) {
    res = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: clean,
        participants: [
          { participant_id: "student_a", name: "Student A" },
          { participant_id: "student_b", name: "Student B" },
        ],
        auto_suggest: true,
      }),
    });
  }
  if (!res.ok) return;
  currentSessionId = clean;
  lastConfirmedCount = 0;
  setRoomUrl(clean);
  renderState(await res.json());
  connectWebSocket(clean);
}

async function loadGlossaryCards() {
  if (glossaryLoaded) return;
  const res = await fetch("/api/glossary");
  const data = await res.json();
  els.glossaryCardsGrid.innerHTML = (data.entries || [])
    .map(
      (entry) => `
      <div class="word-card">
        <div class="word-card-term">${escapeHtml(entry.standard_term)}</div>
        <p class="word-card-def">${escapeHtml(entry.definition)}</p>
        <p class="word-card-ex">“${escapeHtml(entry.example_sentence)}”</p>
      </div>`
    )
    .join("");
  glossaryLoaded = true;
}

async function sendMessage(text) {
  const speaker = currentParticipants.find((p) => p.participant_id === selectedSpeakerId) || {
    participant_id: "student_a",
    name: "Student A",
    role: "human",
  };
  const addressee_id = els.addresseeSelect.value || "all";
  els.typingIndicator.classList.remove("hidden");
  els.composerStatus.textContent = "";
  try {
    const res = await fetch(
      `/api/sessions/${encodeURIComponent(currentSessionId)}/messages?exclude_stopwords=${excludeStopwords}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          speaker_id: speaker.participant_id,
          speaker_name: speaker.name,
          role: speaker.role,
          addressee_id,
          text,
        }),
      }
    );
    const data = await res.json();
    els.typingIndicator.classList.add("hidden");
    if (!res.ok) {
      els.composerStatus.textContent = data.detail || "Could not send.";
      return;
    }
    if (data.suggestion_resolution) {
      const a = data.suggestion_resolution.action;
      if (a === "confirmed") els.composerStatus.textContent = "Confirmed!";
      else if (a === "rejected") els.composerStatus.textContent = "Rejected.";
      else if (a === "duplicate_agreement_ignored") {
        els.composerStatus.textContent = "Already counted your Yes.";
        if (window.StudioMotion) window.StudioMotion.wiggle(els.pendingBox);
      } else if (a === "ignored_robot") {
        els.composerStatus.textContent = "Only learners can vote.";
        if (window.StudioMotion) window.StudioMotion.wiggle(els.pendingBox);
      } else els.composerStatus.textContent = "1 of 2 agreed.";
    } else if (data.clarifications && data.clarifications.length) {
      els.composerStatus.textContent = "Clarification sent.";
      if (window.StudioMotion) window.StudioMotion.setMascotMood("curious");
    }
    renderState(data.state);
  } catch (err) {
    els.typingIndicator.classList.add("hidden");
    els.composerStatus.textContent = `Error: ${err.message}`;
  }
}

// ---------------- Voice Input (Web Speech API) ----------------
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SpeechRecognition) {
  els.micBtn.disabled = true;
  els.micBtn.title = "Voice input not supported in this browser";
} else {
  const recognition = new SpeechRecognition();
  recognition.lang = "en-US";
  recognition.interimResults = false;
  let listening = false;
  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    els.messageInput.value = els.messageInput.value ? `${els.messageInput.value} ${transcript}` : transcript;
    els.messageInput.focus();
  };
  recognition.onend = () => {
    listening = false;
    els.micBtn.classList.remove("listening");
  };
  recognition.onerror = () => {
    listening = false;
    els.micBtn.classList.remove("listening");
  };
  els.micBtn.addEventListener("click", () => {
    if (listening) {
      recognition.stop();
    } else {
      listening = true;
      els.micBtn.classList.add("listening");
      recognition.start();
    }
  });
}

// ---------------- Event Wiring ----------------
function switchTab(tabName) {
  for (const btn of els.tabButtons) {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  for (const [key, panel] of Object.entries(els.views)) {
    const show = key === tabName;
    panel.classList.toggle("hidden", !show);
    panel.classList.toggle("active", show);
  }
  if (tabName === "room") {
    const activeBtn = els.speakerSegmented.querySelector(".avatar-btn.active");
    if (activeBtn && window.StudioMotion) window.StudioMotion.moveGlider(activeBtn);
  }
}

for (const btn of els.tabButtons) btn.addEventListener("click", () => switchTab(btn.dataset.tab));

els.messageForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = els.messageInput.value.trim();
  if (!text) return;
  els.messageInput.value = "";
  await sendMessage(text);
});

els.confirmYesBtn.addEventListener("click", () => sendMessage("Yes"));
els.confirmNoBtn.addEventListener("click", () => sendMessage("No"));

let networkInfoCache = null;

async function buildShareableUrl() {
  const isLocalHost =
    window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost";
  if (isLocalHost) {
    if (!networkInfoCache) {
      try {
        const res = await fetch("/api/network-info");
        if (res.ok) networkInfoCache = await res.json();
      } catch {
        /* fallback to current origin */
      }
    }
    if (networkInfoCache && networkInfoCache.is_lan_available) {
      return `${networkInfoCache.lan_base_url}/?room=${encodeURIComponent(currentSessionId)}`;
    }
  }
  const url = new URL(window.location.href);
  url.searchParams.set("room", currentSessionId);
  return url.toString();
}

async function copyTextReliably(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* fall through to legacy textarea copy */
    }
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.left = "-9999px";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  document.body.removeChild(ta);
  return ok;
}

async function updateShareDrawer() {
  const shareUrl = await buildShareableUrl();
  els.shareUrlInput.value = shareUrl;
  els.shareOpenLink.href = shareUrl;
  const isLan = shareUrl.includes("http://") && !shareUrl.includes("127.0.0.1") && !shareUrl.includes("localhost");
  els.shareHint.textContent = isLan
    ? "Anyone on the same Wi-Fi / network can open this link directly to join this live room."
    : "Open this link in another tab or device to join this exact room live via WebSockets.";
}

els.copyLinkBtn.addEventListener("click", async () => {
  await updateShareDrawer();
  const isHidden = els.shareDrawer.classList.toggle("hidden");
  if (!isHidden) {
    const shareUrl = els.shareUrlInput.value;
    const copied = await copyTextReliably(shareUrl);
    els.shareCopyStatus.textContent = copied
      ? "Link copied to clipboard! Send it to someone on the same Wi-Fi or open in a new tab."
      : "Select the link above and press Ctrl+C to copy.";
    els.composerStatus.textContent = copied ? "Room link copied!" : "Share drawer opened.";
    els.shareUrlInput.select();
  }
});

els.shareCopyBtn.addEventListener("click", async () => {
  await updateShareDrawer();
  const shareUrl = els.shareUrlInput.value;
  const copied = await copyTextReliably(shareUrl);
  els.shareCopyStatus.textContent = copied
    ? "Copied!"
    : "Could not auto-copy — press Ctrl+C after selecting the link above.";
  els.shareUrlInput.select();
});

els.closeShareBtn.addEventListener("click", () => {
  els.shareDrawer.classList.add("hidden");
});

els.toggleRoomBtn.addEventListener("click", () => {
  const hidden = els.roomDrawer.classList.toggle("hidden");
  els.toggleRoomBtn.setAttribute("aria-expanded", String(!hidden));
});
els.closeRoomBtn.addEventListener("click", () => {
  els.roomDrawer.classList.add("hidden");
  els.toggleRoomBtn.setAttribute("aria-expanded", "false");
});

els.joinRoomForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  await ensureAndOpenRoom(els.roomIdInput.value);
  els.roomIdInput.value = "";
  els.composerStatus.textContent = `Opened room: ${currentSessionId}`;
});

els.addParticipantForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = els.newParticipantName.value.trim();
  if (!name) return;
  const pid = name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || `student_${Date.now()}`;
  const res = await fetch(`/api/sessions/${encodeURIComponent(currentSessionId)}/participants`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ participant_id: pid, name }),
  });
  if (res.ok) {
    els.newParticipantName.value = "";
    renderState(await res.json());
  }
});

for (const btn of els.strategyButtons) {
  btn.addEventListener("click", async () => {
    const res = await fetch(`/api/sessions/${encodeURIComponent(currentSessionId)}/strategy`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ robot_strategy: btn.dataset.strategy }),
    });
    if (res.ok) renderState(await res.json());
  });
}

els.stopwordToggleBtn.addEventListener("click", async () => {
  excludeStopwords = !excludeStopwords;
  els.stopwordToggleBtn.setAttribute("aria-pressed", String(excludeStopwords));
  els.stopwordToggleBtn.textContent = `Content Words Only: ${excludeStopwords ? "On" : "Off"}`;
  await fetchState();
});

els.exportCsvBtn.addEventListener("click", () => {
  window.location.href = `/api/sessions/${encodeURIComponent(currentSessionId)}/export?format=csv`;
});
els.exportJsonBtn.addEventListener("click", () => {
  window.location.href = `/api/sessions/${encodeURIComponent(currentSessionId)}/export?format=json&exclude_stopwords=${excludeStopwords}`;
});

els.toggleGlossaryBtn.addEventListener("click", async () => {
  const hidden = els.glossaryDrawer.classList.toggle("hidden");
  els.toggleGlossaryBtn.setAttribute("aria-expanded", String(!hidden));
  if (!hidden) await loadGlossaryCards();
});
els.closeGlossaryBtn.addEventListener("click", () => {
  els.glossaryDrawer.classList.add("hidden");
  els.toggleGlossaryBtn.setAttribute("aria-expanded", "false");
});

els.resetBtn.addEventListener("click", async () => {
  lastConfirmedCount = 0;
  const res = await fetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      participants: [
        { participant_id: "student_a", name: "Student A" },
        { participant_id: "student_b", name: "Student B" },
      ],
      auto_suggest: true,
    }),
  });
  const data = await res.json();
  setRoomUrl(data.session_id);
  els.composerStatus.textContent = "New room ready.";
  renderState(data);
  connectWebSocket(data.session_id);
});

window.addEventListener("resize", () => {
  const activeBtn = els.speakerSegmented.querySelector(".avatar-btn.active");
  if (activeBtn && window.StudioMotion) window.StudioMotion.moveGlider(activeBtn);
});

ensureAndOpenRoom(currentSessionId);
