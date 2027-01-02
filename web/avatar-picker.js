(function () {
  function findAvatarInput() {
    const direct =
      document.getElementById("avatar-id") ||
      document.getElementById("avatarId") ||
      document.getElementById("avatar_id") ||
      document.querySelector('input[name="avatar_id"], input[name="avatar"], input[list]');
    if (direct) return direct;

    for (const label of document.querySelectorAll("label")) {
      if (/avatar\s*id/i.test(label.textContent || "")) {
        const forId = label.getAttribute("for");
        if (forId && document.getElementById(forId)) return document.getElementById(forId);
        const near = label.parentElement && label.parentElement.querySelector("input, select");
        if (near) return near;
      }
    }
    return null;
  }

  function injectStyles() {
    if (document.getElementById("avatar-picker-style")) return;
    const style = document.createElement("style");
    style.id = "avatar-picker-style";
    style.textContent = `
      .ap-wrap { position: relative !important; }
      .ap-menu {
        position: absolute; top: calc(100% + 6px); left: 0; min-width: 230px;
        background: #fff; border: 1px solid #dbe2f0; border-radius: 12px;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.18); padding: 6px;
        z-index: 99999; display: none; max-height: 300px; overflow-y: auto;
      }
      .ap-menu.open { display: block; }
      .ap-item {
        display: flex; align-items: center; gap: 10px; padding: 7px 10px;
        border-radius: 9px; cursor: pointer; transition: background .15s;
      }
      .ap-item:hover { background: #f1f5f9; }
      .ap-item.active { background: #e8edff; }
      .ap-thumb {
        width: 36px; height: 36px; border-radius: 8px; object-fit: cover;
        background: #0f172a; flex-shrink: 0; border: 1px solid #cbd5e1;
      }
      .ap-meta { flex: 1; min-width: 0; }
      .ap-name { font-size: 13.5px; font-weight: 600; color: #0f172a; line-height: 1.2; }
      .ap-sub { font-size: 11.5px; color: #64748b; }
      .ap-check { color: #3b5bdb; font-weight: 700; font-size: 14px; }
      .ap-preview-img {
        position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain;
        border-radius: 10px; pointer-events: none; z-index: 5; background: #0f172a;
      }
      .ap-preview-badge {
        position: absolute; top: 10px; left: 12px; z-index: 6;
        background: rgba(15, 23, 42, 0.78); color: #fff; font-size: 12px;
        padding: 4px 10px; border-radius: 999px; pointer-events: none;
      }
    `;
    document.head.appendChild(style);
  }

  async function initAvatarPicker() {
    const input = findAvatarInput();
    const video = document.getElementById("video") || document.querySelector("video");
    if (!input || !video) return;

    if (input.hasAttribute("list")) input.removeAttribute("list");
    input.setAttribute("autocomplete", "off");
    injectStyles();

    let avatars = [];
    try {
      const res = await fetch("/api/avatar_previews");
      if (res.ok) {
        const data = await res.json();
        avatars = Array.isArray(data.avatars) ? data.avatars : [];
      }
    } catch (e) {
      console.error("[AvatarPicker] Lỗi gọi /api/avatar_previews:", e);
    }
    if (!avatars.length) return;

    const videoBox = video.parentElement;
    if (videoBox && getComputedStyle(videoBox).position === "static") {
      videoBox.style.position = "relative";
    }

    const previewImg = document.createElement("img");
    previewImg.className = "ap-preview-img";
    previewImg.style.display = "none";
    previewImg.onerror = () => { previewImg.style.display = "none"; };

    const badge = document.createElement("div");
    badge.className = "ap-preview-badge";
    badge.style.display = "none";

    if (videoBox) {
      videoBox.appendChild(previewImg);
      videoBox.appendChild(badge);
    }

    function hasActiveWebRTC() {
      const fb = document.getElementById("avatarFallback");
      const mux = document.getElementById("muxedVideo");
      const muxActive = Boolean(mux && mux.style.display !== "none");
      const fbActive = Boolean(fb && fb.style.display !== "none" && /video_feed/.test(fb.getAttribute("src") || ""));
      return muxActive || fbActive || Boolean(video.srcObject && video.srcObject.active);
    }

    function showPreview(avatarId) {
      const id = (avatarId || "").trim();
      if (!id) return;
      const url = `/api/avatar_preview/${encodeURIComponent(id)}?t=${Date.now()}`;
      video.poster = url;
      if (!hasActiveWebRTC()) {
        previewImg.src = url;
        previewImg.style.display = "block";
        badge.textContent = `Xem trước: ${id}`;
        badge.style.display = "block";
      }
    }

    function syncVisibility() {
      if (hasActiveWebRTC()) {
        previewImg.style.display = "none";
        badge.style.display = "none";
      }
    }

    video.addEventListener("playing", syncVisibility);
    setInterval(syncVisibility, 1000);

    const host = input.parentElement;
    if (host) host.classList.add("ap-wrap");
    const menu = document.createElement("div");
    menu.className = "ap-menu";
    (host || document.body).appendChild(menu);

    // W · U · M: đậm là model chạy được với nhân vật này, mờ là còn thiếu file (rê chuột để xem thiếu gì)
    function modelDots(av) {
      return ["wav2lip", "ultralight", "musetalk"].map((k) => {
        const m = (av.models || {})[k] || {};
        const tip = `${m.label || k}: ${m.ready ? m.hint || "sẵn sàng" : m.hint || "chưa sẵn sàng"}`.replace(/"/g, "'");
        const style = m.ready ? "color:#15803d;font-weight:700" : "color:#cbd5e1";
        return `<span title="${tip}" style="${style}">${(m.label || k)[0].toUpperCase()}</span>`;
      }).join(" · ");
    }

    function renderMenu() {
      const current = (input.value || "").trim();
      menu.innerHTML = "";
      avatars.forEach((av) => {
        const row = document.createElement("div");
        row.className = "ap-item" + (av.id === current ? " active" : "");
        row.innerHTML = `
          <img class="ap-thumb" src="${av.thumb}" onerror="this.style.visibility='hidden'" alt="${av.id}" />
          <div class="ap-meta">
            <div class="ap-name">${av.id}</div>
            <div class="ap-sub">${modelDots(av)}</div>
          </div>
          <span class="ap-check">${av.id === current ? "✓" : ""}</span>
        `;
        row.addEventListener("mousedown", (e) => {
          e.preventDefault();
          input.value = av.id;
          const modelSel = document.getElementById("avatarModel");
          if (modelSel && av.model) {
            const targetModel = String(av.model).trim().toLowerCase();
            if (Array.from(modelSel.options).some((o) => o.value === targetModel && !o.disabled)) {
              modelSel.value = targetModel;
            }
          }
          input.dispatchEvent(new Event("input", { bubbles: true }));
          input.dispatchEvent(new Event("change", { bubbles: true }));
          if (typeof window.switchAvatarCleanly === "function") {
            window.switchAvatarCleanly(av.id);
          } else if (typeof window.syncVoiceForAvatar === "function") {
            window.syncVoiceForAvatar(av.id);
          }
          showPreview(av.id);
          renderMenu();
          menu.classList.remove("open");
        });
        menu.appendChild(row);
      });
    }

    input.addEventListener("click", () => { renderMenu(); menu.classList.add("open"); });
    input.addEventListener("focus", () => { renderMenu(); menu.classList.add("open"); });
    input.addEventListener("change", () => showPreview(input.value));
    document.addEventListener("click", (e) => {
      if (!menu.contains(e.target) && e.target !== input) menu.classList.remove("open");
    });

    if (input.value.trim()) showPreview(input.value.trim());
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAvatarPicker);
  } else {
    initAvatarPicker();
  }
})();
