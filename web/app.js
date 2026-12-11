(() => {
  const patientSelector = document.getElementById("patient-selector");
  const tabButtons = document.querySelectorAll(".tab-btn");
  const panelPatient = document.getElementById("panel-patient");
  const panelDoctor = document.getElementById("panel-doctor");

  const contextStrip = document.getElementById("patient-context-strip");
  const chatStream = document.getElementById("chat-stream");
  const chatForm = document.getElementById("chat-form");
  const messageInput = document.getElementById("message-input");
  const imageInput = document.getElementById("image-input");
  const attachBtn = document.getElementById("attach-btn");
  const dropZone = document.getElementById("drop-zone");
  const previewBar = document.getElementById("image-preview-bar");
  const previewThumb = document.getElementById("image-preview-thumb");
  const previewName = document.getElementById("image-preview-name");
  const clearImageBtn = document.getElementById("clear-image-btn");
  const sendBtn = document.getElementById("send-btn");

  const refreshEhrBtn = document.getElementById("refresh-ehr-btn");
  const ehrSyncBadge = document.getElementById("ehr-sync-badge");

  let activePatientId = "PAT_1001";
  let attachedFile = null;
  let attachedPreviewUrl = null;

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdownLite(text) {
    const lines = String(text || "").split("\n");
    const out = [];
    let inList = false;

    for (const rawLine of lines) {
      const line = escapeHtml(rawLine)
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/\*(.+?)\*/g, "<em>$1</em>");

      if (line.startsWith("### ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<h3>${line.slice(4)}</h3>`);
      } else if (line.startsWith("- ")) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${line.slice(2)}</li>`);
      } else if (line.trim() === "") {
        if (inList) { out.push("</ul>"); inList = false; }
      } else {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<p>${line}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  function setActiveTab(tabName) {
    tabButtons.forEach((btn) => {
      const isTarget = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isTarget);
      btn.setAttribute("aria-selected", String(isTarget));
    });
    panelPatient.classList.toggle("active", tabName === "patient");
    panelDoctor.classList.toggle("active", tabName === "doctor");
    if (tabName === "doctor") {
      loadPatientDetail(activePatientId);
    }
  }

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });

  function setAttachment(file) {
    if (attachedPreviewUrl) {
      URL.revokeObjectURL(attachedPreviewUrl);
      attachedPreviewUrl = null;
    }
    attachedFile = file || null;
    if (attachedFile) {
      attachedPreviewUrl = URL.createObjectURL(attachedFile);
      previewThumb.src = attachedPreviewUrl;
      previewName.textContent = attachedFile.name;
      previewBar.classList.remove("hidden");
    } else {
      previewThumb.src = "";
      previewName.textContent = "";
      previewBar.classList.add("hidden");
      imageInput.value = "";
    }
  }

  function createSyntheticRxImage(filename, title, subtitle) {
    return new Promise((resolve) => {
      const canvas = document.createElement("canvas");
      canvas.width = 620;
      canvas.height = 240;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "#0D9488";
      ctx.lineWidth = 6;
      ctx.strokeRect(12, 12, canvas.width - 24, canvas.height - 24);
      ctx.fillStyle = "#0F172A";
      ctx.font = "bold 40px sans-serif";
      ctx.fillText(title, 38, 95);
      ctx.fillStyle = "#334155";
      ctx.font = "24px sans-serif";
      ctx.fillText(subtitle, 38, 150);
      ctx.fillStyle = "#64748B";
      ctx.font = "18px monospace";
      ctx.fillText("Rx Strip Sample • Local VLM OCR", 38, 198);
      canvas.toBlob((blob) => {
        resolve(new File([blob], filename, { type: "image/jpeg" }));
      }, "image/jpeg", 0.92);
    });
  }

  async function loadPatientsList() {
    const res = await fetch("/api/patients");
    const patients = await res.json();
    patientSelector.innerHTML = "";
    patients.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.patient_id;
      opt.textContent = `${p.patient_id} — ${p.full_name} (${p.age}${p.sex})`;
      patientSelector.appendChild(opt);
    });
    if (patients.length > 0) {
      activePatientId = patients[0].patient_id;
      patientSelector.value = activePatientId;
      await loadPatientDetail(activePatientId);
    }
  }

  async function loadPatientDetail(patientId) {
    ehrSyncBadge.textContent = "Syncing...";
    const res = await fetch(`/api/patient/${encodeURIComponent(patientId)}`);
    if (!res.ok) return;
    const p = await res.json();

    // Update Patient Portal Context Strip
    const allergyPills = (p.allergies || [])
      .map((a) => `<span class="ctx-pill allergy">Allergy: ${escapeHtml(a.allergen)} (${escapeHtml(a.reaction_severity)})</span>`)
      .join("");
    const condPills = (p.chronic_conditions || [])
      .map((c) => `<span class="ctx-pill condition">${escapeHtml(c)}</span>`)
      .join("");

    contextStrip.innerHTML = `
      <strong>${escapeHtml(p.full_name)}</strong>
      <span>(${escapeHtml(p.age)}y / ${escapeHtml(p.sex)} / ${escapeHtml(p.blood_group || "N/A")})</span>
      ${allergyPills || '<span class="ctx-pill">No documented allergies</span>'}
      ${condPills}
    `;

    // Update Doctor EHR Dashboard
    document.getElementById("ehr-patient-title").textContent = `${p.full_name} (${p.patient_id})`;
    document.getElementById("ehr-demographics").innerHTML = `
      <div class="demo-cell"><span class="demo-label">Patient ID</span><span class="demo-val"><code>${escapeHtml(p.patient_id)}</code></span></div>
      <div class="demo-cell"><span class="demo-label">Age / Sex</span><span class="demo-val">${escapeHtml(p.age)} yrs / ${escapeHtml(p.sex)}</span></div>
      <div class="demo-cell"><span class="demo-label">Blood Group</span><span class="demo-val">${escapeHtml(p.blood_group || "N/A")}</span></div>
      <div class="demo-cell"><span class="demo-label">Triage Logs</span><span class="demo-val">${(p.recent_triage_encounters || []).length} recent</span></div>
    `;

    document.getElementById("ehr-conditions").innerHTML = (p.chronic_conditions || []).length
      ? p.chronic_conditions.map((c) => `<span class="tag-chip">${escapeHtml(c)}</span>`).join("")
      : '<p class="empty-state">No chronic conditions recorded.</p>';

    document.getElementById("ehr-allergies").innerHTML = (p.allergies || []).length
      ? p.allergies.map((a) => {
          const sev = (a.reaction_severity || "mild").toLowerCase();
          return `
            <div class="allergy-item">
              <div class="allergy-top">
                <span class="allergy-name">${escapeHtml(a.allergen)}</span>
                <span class="sev-badge ${escapeHtml(sev)}">${escapeHtml(a.reaction_severity)}</span>
              </div>
              <p class="allergy-notes">${escapeHtml(a.notes || "No additional notes.")}</p>
            </div>
          `;
        }).join("")
      : '<p class="empty-state">No known drug allergies documented.</p>';

    document.getElementById("ehr-meds-body").innerHTML = (p.medications || []).length
      ? p.medications.map((m) => `
          <tr>
            <td><strong>${escapeHtml(m.drug_name)}</strong></td>
            <td>${escapeHtml(m.active_salt)}</td>
            <td>${escapeHtml(m.dosage_schedule || "-")}</td>
            <td><span class="status-active">${escapeHtml(m.status)}</span></td>
            <td>${escapeHtml(m.prescribed_date || "-")}</td>
          </tr>
        `).join("")
      : '<tr><td colspan="5" class="empty-state">No active medications.</td></tr>';

    const notes = p.clinical_notes || [];
    document.getElementById("ehr-notes-list").innerHTML = notes.length
      ? notes.map((n) => `
          <div class="note-item">
            <div class="note-meta">
              <span><strong>${escapeHtml(n.department || "Clinical Note")}</strong> &bull; ${escapeHtml(n.encounter_date || "")}</span>
              <code>${escapeHtml(n.chunk_id)}</code>
            </div>
            <p class="note-text">${escapeHtml(n.text)}</p>
          </div>
        `).join("")
      : '<p class="empty-state">No longitudinal notes found.</p>';

    const encounters = p.recent_triage_encounters || [];
    document.getElementById("ehr-soap-list").innerHTML = encounters.length
      ? encounters.map((enc) => {
          let soap = {};
          try { soap = JSON.parse(enc.soap_note_json || "{}"); } catch { soap = {}; }
          return `
            <div class="soap-card">
              <div class="soap-header">
                <span><code>${escapeHtml(enc.encounter_id)}</code> &bull; <strong>${escapeHtml(enc.urgency_level)}</strong></span>
                <span class="sub-meta">${escapeHtml(enc.created_at || "")}</span>
              </div>
              <div class="soap-grid">
                <div class="soap-cell"><strong>Subjective</strong>${escapeHtml(soap.Subjective || "-")}</div>
                <div class="soap-cell"><strong>Objective</strong>${escapeHtml(soap.Objective || "-")}</div>
                <div class="soap-cell"><strong>Assessment</strong>${escapeHtml(soap.Assessment || "-")}</div>
                <div class="soap-cell"><strong>Plan</strong>${escapeHtml(soap.Plan || "-")}</div>
              </div>
            </div>
          `;
        }).join("")
      : '<p class="empty-state">No AI triage encounters logged yet. Submit a symptom message in the Patient Portal.</p>';

    ehrSyncBadge.textContent = "Synced";
  }

  function appendUserBubble(message, imageUrl) {
    const row = document.createElement("div");
    row.className = "msg-row user";
    const imgHtml = imageUrl ? `<img class="user-thumb" src="${imageUrl}" alt="Uploaded medicine" />` : "";
    row.innerHTML = `<div class="user-bubble">${escapeHtml(message)}${imgHtml}</div>`;
    chatStream.appendChild(row);
    chatStream.scrollTop = chatStream.scrollHeight;
  }

  function appendAssistantCard(data) {
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const warnings = data.safety_warnings || [];
    let alertHtml = "";
    if (warnings.length > 0) {
      const banners = warnings.map((w) => {
        const low = w.toLowerCase();
        const cls = (low.includes("critical") || low.includes("allergy")) ? "critical" : "warning";
        return `<div class="safety-banner ${cls}">[!] ${escapeHtml(w)}</div>`;
      }).join("");
      alertHtml = `<div class="alert-stack">${banners}</div>`;
    } else if (data.route === "vision_rx") {
      alertHtml = `<div class="alert-stack"><div class="safety-banner clear">Verified Clear: No SQL allergy or comorbidity conflicts detected.</div></div>`;
    }

    const citations = data.citations || [];
    const citationsHtml = citations.length
      ? `<div class="citations-row"><span class="citations-label">Verified Sources:</span>${citations.map((c) => `<span class="citation-chip">${escapeHtml(c)}</span>`).join("")}</div>`
      : "";

    const medsText = (data.extracted_medications || []).length
      ? `<span class="latency-pill">Extracted: ${escapeHtml(data.extracted_medications.map((m) => m.drug_name).join(", "))}</span>`
      : "";

    row.innerHTML = `
      <div class="assistant-card">
        <div class="assistant-meta">
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <span class="route-pill ${escapeHtml(data.route)}">${escapeHtml(data.route)}</span>
            ${medsText}
          </div>
          <span class="latency-pill">${escapeHtml(data.latency_ms)} ms</span>
        </div>
        ${alertHtml}
        <div class="response-body">${renderMarkdownLite(data.final_response)}</div>
        ${citationsHtml}
      </div>
    `;
    chatStream.appendChild(row);
    chatStream.scrollTop = chatStream.scrollHeight;
  }

  patientSelector.addEventListener("change", () => {
    activePatientId = patientSelector.value;
    loadPatientDetail(activePatientId);
  });

  refreshEhrBtn.addEventListener("click", () => loadPatientDetail(activePatientId));
  attachBtn.addEventListener("click", () => imageInput.click());
  clearImageBtn.addEventListener("click", () => setAttachment(null));

  imageInput.addEventListener("change", () => {
    if (imageInput.files && imageInput.files[0]) {
      setAttachment(imageInput.files[0]);
    }
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setAttachment(e.dataTransfer.files[0]);
    }
  });

  document.querySelectorAll(".sample-chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      const type = chip.dataset.sample;
      if (type === "headache") {
        setAttachment(null);
        messageInput.value = "I have been having a throbbing headache and mild fever since yesterday evening.";
      } else if (type === "chest_pain") {
        setAttachment(null);
        messageInput.value = "I am having severe chest pain and difficulty breathing.";
      } else if (type === "brufen") {
        const file = await createSyntheticRxImage("sample_brufen_400.jpg", "BRUFEN 400", "Ibuprofen Tablets IP 400mg");
        setAttachment(file);
        messageInput.value = "Can I take this tablet for my headache?";
      } else if (type === "novamox") {
        const file = await createSyntheticRxImage("sample_novamox_500.jpg", "NOVAMOX 500", "Amoxicillin Capsules IP 500mg");
        setAttachment(file);
        messageInput.value = "Found this strip at home, what is it used for?";
      }
      messageInput.focus();
    });
  });

  messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      chatForm.requestSubmit();
    }
  });

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = messageInput.value.trim();
    if (!msg) return;

    const previewSnapshot = attachedPreviewUrl;
    appendUserBubble(msg, previewSnapshot);

    const formData = new FormData();
    formData.append("user_role", "patient");
    formData.append("patient_id", activePatientId);
    formData.append("user_message", msg);
    if (attachedFile) {
      formData.append("image", attachedFile, attachedFile.name);
    }

    messageInput.value = "";
    sendBtn.disabled = true;
    sendBtn.textContent = "Running...";

    try {
      const res = await fetch("/api/chat", { method: "POST", body: formData });
      const data = await res.json();
      appendAssistantCard(data);
      // Automatically refresh Doctor EHR Dashboard data so new SOAP encounters appear immediately
      await loadPatientDetail(activePatientId);
    } catch (err) {
      appendAssistantCard({
        route: "error",
        safety_warnings: ["Local server communication error."],
        citations: [],
        final_response: String(err),
        latency_ms: 0,
      });
    } finally {
      setAttachment(null);
      sendBtn.disabled = false;
      sendBtn.textContent = "Send";
    }
  });

  loadPatientsList();
})();
