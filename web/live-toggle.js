(function () {
  const activePCs = new Set();
  const OrigPC = window.RTCPeerConnection;
  if (OrigPC) {
    window.RTCPeerConnection = function (...args) {
      const pc = new OrigPC(...args);
      activePCs.add(pc);
      pc.addEventListener("connectionstatechange", () => {
        if (["closed", "failed", "disconnected"].includes(pc.connectionState)) {
          activePCs.delete(pc);
        }
        syncState();
      });
      return pc;
    };
    window.RTCPeerConnection.prototype = OrigPC.prototype;
  }

  const I18N = {
    vi: {
      connected: "Đã kết nối",
      disconnected: "Chưa kết nối",
      start: "▶ Bật Live",
      stop: "■ Tắt Live",
      reconnect: "↻ Kết nối lại",
      speed: "Tốc độ",
      toggleTitle: "Bật/Tắt Live nhanh",
      muteTitle: "Bật/Tắt tiếng",
      volTitle: "Âm lượng",
      playTitle: "Phát / Tạm dừng âm thanh",
      refAudio: "vi-VN-HoaiMyNeural",
      refAudioLabel: "Âm thanh tham chiếu",
      refTextLabel: "Văn bản âm thanh tham chiếu",
      refTextPlaceholder: "Văn bản tham chiếu (tùy chọn)"
    },
    zh: {
      connected: "已连接",
      disconnected: "未连接",
      start: "▶ 开启直播",
      stop: "■ 关闭直播",
      reconnect: "↻ 重新连接",
      speed: "倍速",
      toggleTitle: "快速开/关直播",
      muteTitle: "静音/取消静音",
      volTitle: "音量",
      playTitle: "播放 / 暂停音频",
      refAudio: "zh-CN-XiaoxiaoNeural",
      refAudioLabel: "参考音频",
      refTextLabel: "参考音频文本",
      refTextPlaceholder: "参考文本 (可选)"
    },
    en: {
      connected: "Connected",
      disconnected: "Disconnected",
      start: "▶ Start Live",
      stop: "■ Stop Live",
      reconnect: "↻ Reconnect",
      speed: "Speed",
      toggleTitle: "Quick Live Toggle",
      muteTitle: "Mute/Unmute",
      volTitle: "Volume",
      playTitle: "Play / Pause Audio",
      refAudio: "en-US-JennyNeural",
      refAudioLabel: "Reference Audio",
      refTextLabel: "Reference Audio Text",
      refTextPlaceholder: "Reference text (optional)"
    }
  };

  const DEFAULT_VOICES = new Set(Object.values(I18N).map((x) => x.refAudio.toLowerCase()));
  const DEFAULT_REF_TEXT_RE = /^(văn bản tham chiếu|参考文本|reference text)/i;

  const SVG_CLOCK = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#1e3a8a" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>`;
  const SVG_VOL_ON = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#1e293b" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`;
  const SVG_VOL_OFF = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>`;

  const STORAGE_VOL = "lt_audio_volume";
  const STORAGE_MUTED = "lt_audio_muted";

  function loadStoredVolume() {
    try {
      const raw = parseFloat(localStorage.getItem(STORAGE_VOL));
      if (Number.isFinite(raw) && raw > 0 && raw <= 1) return raw;
    } catch (_) {}
    return 0.8;
  }

  function loadStoredMuted() {
    try {
      return localStorage.getItem(STORAGE_MUTED) === "1";
    } catch (_) {}
    return false;
  }

  let isLive = false;
  let els = {};
  let savedFeedSrc = "";
  let liveSeconds = 0;
  let timerId = null;
  let playbackRate = 1.0;
  let lastRefLang = null;

  let savedVolume = loadStoredVolume();
  let isMuted = loadStoredMuted();
  let currentVolume = isMuted ? 0 : savedVolume;
  let isApplying = false;
  let pendingUnlockListener = false;

  const getMediaElements = () => ({
    video: document.getElementById("avatarVideo") || document.querySelector("video"),
    audio: document.getElementById("ttsAudio") || document.querySelector("audio"),
    feedImg: document.querySelector("img[src*='video_feed']")
  });

  const isTtsAudioPlaying = () => {
    const { audio } = getMediaElements();
    return Boolean(audio && !audio.paused && !audio.ended && (audio.currentSrc || audio.src));
  };

  const hasLiveAudioStream = () => {
    const { audio } = getMediaElements();
    return Boolean(audio && audio.srcObject);
  };

  function persistAudioState() {
    try {
      localStorage.setItem(STORAGE_VOL, String(savedVolume));
      localStorage.setItem(STORAGE_MUTED, isMuted ? "1" : "0");
    } catch (_) {}
  }

  function updateAudioUI(effectiveMuted, effectiveVol) {
    if (els.mute) {
      els.mute.innerHTML = effectiveMuted ? SVG_VOL_OFF : SVG_VOL_ON;
      els.mute.setAttribute("aria-pressed", String(effectiveMuted));
    }
    const pct = Math.round(effectiveVol * 100);
    if (els.volSlider) {
      els.volSlider.value = String(effectiveVol);
      els.volSlider.style.background = `linear-gradient(to right, #2563eb ${pct}%, #cbd5e1 ${pct}%)`;
    }
    if (els.volPct) {
      els.volPct.textContent = pct + "%";
    }
  }

  const LiveAudioControl = {
    apply() {
      const { video, audio } = getMediaElements();
      const effectiveMuted = isMuted || currentVolume <= 0;
      const effectiveVol = effectiveMuted ? 0 : currentVolume;
      const ttsFilePlaying = isTtsAudioPlaying();
      const webrtcVideoActive = Boolean(video && video.srcObject && !ttsFilePlaying);

      isApplying = true;
      try {
        if (audio) {
          audio.volume = effectiveVol;
          audio.muted = effectiveMuted;
        }
        if (video) {
          video.volume = effectiveVol;
          // Dùng trực tiếp 1 nguồn phát duy nhất trên <video> khi WebRTC đang live.
          // Chỉ tạm mute <video> khi fallback file TTS đang thực sự phát trên <audio id="ttsAudio">.
          video.muted = ttsFilePlaying ? true : effectiveMuted;
        }
      } catch (_) {
      } finally {
        isApplying = false;
      }

      updateAudioUI(effectiveMuted, effectiveVol);
      if (webrtcVideoActive) {
        if (els.playBtn) {
          const icPlay = els.playBtn.querySelector(".ic-play");
          const icPause = els.playBtn.querySelector(".ic-pause");
          if (icPlay && icPause) {
            icPlay.style.display = effectiveMuted ? "block" : "none";
            icPause.style.display = effectiveMuted ? "none" : "block";
          }
        }
        if (typeof window.setAudioStateBadge === "function") {
          window.setAudioStateBadge(effectiveMuted ? "paused" : "playing");
        }
      }
      persistAudioState();
    },

    toggleMute() {
      if (!isMuted && currentVolume > 0) {
        savedVolume = currentVolume;
        isMuted = true;
      } else {
        isMuted = false;
        currentVolume = savedVolume > 0 ? savedVolume : 0.8;
      }
      this.apply();
    },

    setVolume(val) {
      const parsed = parseFloat(val);
      const v = Number.isFinite(parsed) ? Math.max(0, Math.min(1, parsed)) : 0;
      if (v <= 0) {
        currentVolume = 0;
        isMuted = true;
      } else {
        currentVolume = v;
        savedVolume = v;
        isMuted = false;
      }
      this.apply();
    },

    ensureLiveAudioPlaying() {
      this.apply();
      const { video, audio } = getMediaElements();
      if (video && video.srcObject) {
        const p = video.play();
        if (p && typeof p.catch === "function") {
          p.catch((err) => {
            if (err && err.name === "NotAllowedError") {
              isApplying = true;
              try {
                video.muted = true;
              } catch (_) {
              } finally {
                isApplying = false;
              }
              video.play().catch(() => {});
              if (!pendingUnlockListener) {
                pendingUnlockListener = true;
                const unlock = () => {
                  pendingUnlockListener = false;
                  LiveAudioControl.apply();
                };
                document.addEventListener("pointerdown", unlock, { once: true, capture: true });
                document.addEventListener("keydown", unlock, { once: true, capture: true });
              }
            }
          });
        }
      } else if (audio && audio.srcObject) {
        audio.play().catch(() => {});
      }
    },

    getState() {
      return {
        volume: currentVolume,
        savedVolume,
        muted: isMuted || currentVolume <= 0
      };
    }
  };

  window.LiveAudioControl = LiveAudioControl;

  const getLangSelect = () =>
    Array.from(document.querySelectorAll("select")).find((s) => {
      if (s.closest("#live-control-console")) return false;
      const opts = Array.from(s.options).map((o) =>
        ((o.value || "") + " " + (o.textContent || "")).toLowerCase()
      );
      if (opts.length > 6) return false;
      const hasVi = opts.some((t) => /\bvi\b|vi-vn|tiếng việt|vietnamese/.test(t));
      const hasZh = opts.some((t) => /\bzh\b|zh-cn|中文|chinese/.test(t));
      const hasEn = opts.some((t) => /\ben\b|en-us|english|tiếng anh/.test(t));
      return [hasVi, hasZh, hasEn].filter(Boolean).length >= 2;
    });

  const getCurrentLang = () => {
    const ls = getLangSelect();
    if (ls) {
      const opt = ls.options[ls.selectedIndex];
      const v = ((ls.value || "") + " " + (opt ? opt.textContent : "")).toLowerCase();
      if (/\bzh\b|zh-cn|中文|chinese/.test(v)) return "zh";
      if (/\ben\b|en-us|english|tiếng anh/.test(v)) return "en";
      if (/\bvi\b|vi-vn|tiếng việt|vietnamese/.test(v)) return "vi";
    }
    const htmlLang = (document.documentElement.lang || "").toLowerCase();
    if (htmlLang.startsWith("zh")) return "zh";
    if (htmlLang.startsWith("en")) return "en";
    return "vi";
  };

  const findLabelFor = (input) => {
    if (!input) return null;
    if (input.id) {
      try {
        const lb = document.querySelector(`label[for="${CSS.escape(input.id)}"]`);
        if (lb) return lb;
      } catch (_) {}
    }
    const p = input.parentElement;
    if (p && p.querySelectorAll("input, select, textarea").length === 1) {
      const lb = p.querySelector("label");
      if (lb) return lb;
    }
    const prev = input.previousElementSibling;
    if (prev && prev.tagName === "LABEL") return prev;
    return null;
  };

  const findByLabel = (regex) => {
    for (const lb of document.querySelectorAll("label")) {
      if (lb.closest("#live-control-console")) continue;
      if (!regex.test((lb.textContent || "").trim())) continue;
      if (lb.htmlFor) {
        const el = document.getElementById(lb.htmlFor);
        if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA")) {
          return { input: el, label: lb };
        }
      }
      const p = lb.parentElement;
      if (p && p.querySelectorAll("input, textarea").length === 1) {
        const el = p.querySelector("input, textarea");
        if (el) return { input: el, label: lb };
      }
      const nxt = lb.nextElementSibling;
      if (nxt && (nxt.tagName === "INPUT" || nxt.tagName === "TEXTAREA")) {
        return { input: nxt, label: lb };
      }
    }
    return { input: null, label: null };
  };

  const findRefControls = () => {
    let refAudio = findByLabel(/âm thanh tham chiếu|参考音频|ref(?:erence)?\s*audio/i);
    if (!refAudio.input) {
      const el =
        document.querySelector(
          "input[id*='ref_audio' i], input[name*='ref_audio' i], input[id*='refaudio' i], input[name*='refaudio' i], input[id*='voice' i], input[name*='voice' i]"
        ) ||
        Array.from(document.querySelectorAll("input")).find(
          (i) =>
            !i.closest("#live-control-console") &&
            (!i.type || i.type === "text") &&
            (/^(vi-vn-|zh-cn-|en-us-)/i.test((i.value || "").trim()) ||
              /hoaimyneural|xiaoxiaoneural|jennyneural/i.test(
                (i.placeholder || "") + " " + (i.value || "")
              ))
        );
      refAudio = { input: el || null, label: findLabelFor(el) };
    }

    let refText = findByLabel(/văn bản.*tham chiếu|参考音频文本|参考文本|ref(?:erence)?\s*text/i);
    if (!refText.input) {
      const el =
        document.querySelector(
          "input[id*='ref_text' i], input[name*='ref_text' i], input[id*='reftext' i], input[name*='reftext' i], textarea[id*='ref_text' i]"
        ) ||
        Array.from(document.querySelectorAll("input, textarea")).find(
          (i) =>
            !i.closest("#live-control-console") &&
            DEFAULT_REF_TEXT_RE.test((i.placeholder || "").trim())
        );
      refText = { input: el || null, label: findLabelFor(el) };
    }
    return { refAudio, refText };
  };

  const updateRefFields = (lang, forceValue) => {
    const t = I18N[lang] || I18N.vi;
    const { refAudio, refText } = findRefControls();

    if (refAudio.input) {
      refAudio.input.spellcheck = false;
      if (refAudio.input.placeholder !== t.refAudio) refAudio.input.placeholder = t.refAudio;
      if (
        refAudio.label &&
        refAudio.label.children.length === 0 &&
        refAudio.label.textContent.trim() !== t.refAudioLabel
      ) {
        refAudio.label.textContent = t.refAudioLabel;
      }
      const cur = (refAudio.input.value || "").trim();
      const canReplace = !cur || DEFAULT_VOICES.has(cur.toLowerCase());
      if (forceValue && canReplace && cur !== t.refAudio) {
        refAudio.input.value = t.refAudio;
        refAudio.input.dispatchEvent(new Event("input", { bubbles: true }));
        refAudio.input.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }

    if (refText.input) {
      if (refText.input.placeholder !== t.refTextPlaceholder) {
        refText.input.placeholder = t.refTextPlaceholder;
      }
      if (
        refText.label &&
        refText.label.children.length === 0 &&
        refText.label.textContent.trim() !== t.refTextLabel
      ) {
        refText.label.textContent = t.refTextLabel;
      }
      const curTxt = (refText.input.value || "").trim();
      if (forceValue && curTxt && DEFAULT_REF_TEXT_RE.test(curTxt)) {
        refText.input.value = "";
        refText.input.dispatchEvent(new Event("input", { bubbles: true }));
        refText.input.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }
    if (forceValue) lastRefLang = lang;
  };

  const hidePreviewBadge = () => {
    const { video } = getMediaElements();
    const container = video ? video.parentElement : document;
    if (!container) return;
    Array.from(container.querySelectorAll("div, span, p, label")).forEach((el) => {
      if (el.closest("#live-control-console") || el.classList.contains("lf-kill-preview")) return;
      if (/^(xem trước|preview|预览)\s*:/i.test((el.textContent || "").trim())) {
        el.classList.add("lf-kill-preview");
      }
    });
  };

  const getNativeBtn = (regex) =>
    Array.from(document.querySelectorAll("button")).find(
      (b) => regex.test(b.textContent || "") && !b.closest("#live-control-console")
    );

  const formatTime = (s) =>
    `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;

  const applyPlaybackRate = (rateVal) => {
    playbackRate = parseFloat(rateVal) || 1.0;
    const { video, audio } = getMediaElements();
    [video, audio].forEach((m) => {
      if (m) {
        try {
          m.playbackRate = playbackRate;
        } catch (_) {}
      }
    });
  };

  const startTimer = () => {
    if (timerId) return;
    timerId = setInterval(() => {
      liveSeconds++;
      if (els.timerVal) els.timerVal.textContent = formatTime(liveSeconds);
    }, 1000);
  };

  const stopTimer = () => {
    if (timerId) {
      clearInterval(timerId);
      timerId = null;
    }
    liveSeconds = 0;
    if (els.timerVal) els.timerVal.textContent = "00:00";
  };

  const checkIsLive = () => {
    const { video, feedImg } = getMediaElements();
    const pcConnected = Array.from(activePCs).some((p) =>
      ["connected", "connecting"].includes(p.connectionState)
    );
    const videoPlaying =
      video && !video.paused && !video.ended && (video.srcObject || video.currentSrc);
    const feedActive = feedImg && feedImg.style.display !== "none" && /video_feed/.test(feedImg.src);
    return !!(pcConnected || videoPlaying || feedActive);
  };

  const updateUIState = (liveOn) => {
    isLive = liveOn;
    hidePreviewBadge();
    const lang = getCurrentLang();
    updateRefFields(lang, lang !== lastRefLang);
    if (!els.dot) return;

    const t = I18N[lang] || I18N.vi;
    els.chk.checked = liveOn;
    els.spd.title = t.speed;
    els.reconnectBtn.textContent = t.reconnect;
    els.switchLabel.title = t.toggleTitle;
    els.mute.title = t.muteTitle;
    els.volSlider.title = t.volTitle;
    if (els.playBtn) els.playBtn.title = t.playTitle;

    if (liveOn) {
      const ov = document.getElementById("livePausedOverlay");
      if (ov) ov.style.display = "none";
      els.pill.style.background = "#ecfdf5";
      els.pill.style.borderColor = "#bbf7d0";
      els.dot.style.background = "#22c55e";
      els.dot.style.boxShadow = "0 0 0 3px rgba(34, 197, 94, 0.22)";
      els.statusText.textContent = `${t.connected} (${lang})`;
      els.toggleBtn.textContent = t.stop;
      els.toggleBtn.style.background = "#ef4444";
      els.liveBadge.style.display = "inline-flex";
      startTimer();
    } else {
      els.pill.style.background = "#f1f5f9";
      els.pill.style.borderColor = "#e2e8f0";
      els.dot.style.background = "#9ca3af";
      els.dot.style.boxShadow = "none";
      els.statusText.textContent = t.disconnected;
      els.toggleBtn.textContent = t.start;
      els.toggleBtn.style.background = "#2563eb";
      els.liveBadge.style.display = "none";
      stopTimer();
    }
    applyPlaybackRate(playbackRate);
    LiveAudioControl.apply();
  };

  const syncState = () => updateUIState(checkIsLive());

  let reconnectTimer = null;

  const executeStop = () => {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    const stopBtn = getNativeBtn(/dừng|ngắt kết nối|stop|disconnect|断开|停止/i);
    if (stopBtn && !stopBtn.disabled) stopBtn.click();
    if (typeof window.disconnectAvatar === "function") {
      window.disconnectAvatar();
    }
    activePCs.forEach((p) => {
      try {
        p.close();
      } catch (_) {}
    });
    activePCs.clear();
    try {
      if (typeof sessionId !== "undefined") sessionId = null;
      if (typeof setStatus === "function") setStatus(false, "Đã tạm ngưng");
      const fb = document.getElementById("avatarFallback");
      if (fb) {
        fb.removeAttribute("src");
        fb.style.display = "none";
      }
      const ov = document.getElementById("livePausedOverlay");
      if (ov) ov.style.display = "flex";
    } catch (_) {}
    const { video, audio, feedImg } = getMediaElements();
    [video, audio].forEach((m) => {
      if (!m) return;
      if (m.srcObject && m.srcObject.getTracks) {
        m.srcObject.getTracks().forEach((tr) => tr.stop());
        m.srcObject = null;
      }
      if (m.hasAttribute("src")) m.removeAttribute("src");
      try {
        m.pause();
      } catch (_) {}
    });
    if (feedImg && /video_feed/.test(feedImg.src)) {
      savedFeedSrc = feedImg.src;
      feedImg.removeAttribute("src");
    }
    // Giữ nguyên trạng thái âm lượng / mute khi tắt Live
    updateUIState(false);
  };

  const executeStart = () => {
    if (typeof window.isAvatarConnecting === "function" && window.isAvatarConnecting()) {
      return;
    }
    const ov = document.getElementById("livePausedOverlay");
    if (ov) ov.style.display = "none";
    // Áp dụng âm lượng ngay trong sự kiện click của người dùng để trình duyệt mở khóa autoplay có tiếng
    LiveAudioControl.apply();
    const { video, feedImg } = getMediaElements();
    if (feedImg && savedFeedSrc && !feedImg.getAttribute("src")) feedImg.src = savedFeedSrc;
    if (typeof window.connectAvatar === "function") {
      window.connectAvatar();
    } else {
      const startBtn = getNativeBtn(/bắt đầu kết nối|start|开始连接/i);
      if (startBtn) startBtn.click();
      else if (video) LiveAudioControl.ensureLiveAudioPlaying();
    }
    setTimeout(syncState, 300);
    setTimeout(syncState, 1000);
  };

  const executeReconnect = () => {
    if (reconnectTimer) clearTimeout(reconnectTimer);
    executeStop();
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      executeStart();
    }, 250);
  };

  const bindVideoEvents = () => {
    const { video, audio } = getMediaElements();
    if (audio && audio.dataset.lbAudio !== "1") {
      audio.dataset.lbAudio = "1";
      audio.addEventListener("volumechange", () => {
        if (isApplying) return;
        const aMuted = Boolean(audio.muted || audio.volume <= 0);
        if (aMuted) {
          if (currentVolume > 0) savedVolume = currentVolume;
          isMuted = true;
          currentVolume = 0;
        } else {
          isMuted = false;
          currentVolume = Math.max(0, Math.min(1, audio.volume));
          savedVolume = currentVolume;
        }
        updateAudioUI(aMuted, aMuted ? 0 : currentVolume);
        persistAudioState();
      });
    }
    if (!video || video.dataset.lb === "1") return;
    video.dataset.lb = "1";
    ["play", "playing", "pause", "ended", "emptied"].forEach((ev) =>
      video.addEventListener(ev, syncState)
    );
    video.addEventListener("volumechange", () => {
      if (isApplying || isTtsAudioPlaying() || hasLiveAudioStream()) return;
      const vMuted = Boolean(video.muted || video.volume <= 0);
      if (vMuted) {
        if (currentVolume > 0) savedVolume = currentVolume;
        isMuted = true;
        currentVolume = 0;
      } else {
        isMuted = false;
        currentVolume = Math.max(0, Math.min(1, video.volume));
        savedVolume = currentVolume;
      }
      updateAudioUI(vMuted, vMuted ? 0 : currentVolume);
      persistAudioState();
    });
  };

  const initConsole = () => {
    ["live-control-console", "live-flex-bar", "live-flex-wrap"].forEach((id) => {
      const e = document.getElementById(id);
      if (e) e.remove();
    });
    const startBtn = getNativeBtn(/bắt đầu kết nối|start|开始连接/i);
    if (startBtn) startBtn.style.display = "none";
    const { video, audio } = getMediaElements();
    const anchor = audio || video;
    if (!anchor || !anchor.parentNode) return;
    if (audio) {
      audio.controls = false;
      audio.style.display = "none";
    }

    if (!document.getElementById("live-control-console-style")) {
      const style = document.createElement("style");
      style.id = "live-control-console-style";
      style.textContent = `
        .lf-kill-preview { display: none !important; visibility: hidden !important; opacity: 0 !important; pointer-events: none !important; }
        #live-control-console { margin-top: 12px; border: 1px solid #e2e8f0; border-radius: 12px; background: #fff; padding: 10px 14px; display: flex; flex-direction: column; gap: 10px; box-shadow: 0 1px 3px rgba(0,0,0,.04); font-family: inherit; }
        #live-control-console .cc-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
        #live-control-console .cc-divider { height: 1px; background: #f1f5f9; margin: 1px 0; }
        #live-control-console .cc-left, #live-control-console .cc-right { display: flex; align-items: center; gap: 8px; }
        #live-control-console .cc-timer { display: inline-flex; align-items: center; gap: 6px; font-variant-numeric: tabular-nums; font-size: 13px; font-weight: 600; color: #1e293b; background: #f8fafc; border: 1px solid #e2e8f0; padding: 4px 10px; border-radius: 8px; }
        #live-control-console .cc-live-badge { font-size: 11px; font-weight: 700; color: #ef4444; background: #fef2f2; border: 1px solid #fca5a5; padding: 3px 8px; border-radius: 6px; align-items: center; gap: 4px; animation: ccPulse 1.8s infinite; }
        @keyframes ccPulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.6; } }
        #live-control-console .cc-speed-sel { border: 1px solid #cbd5e1; border-radius: 8px; padding: 4px 10px; font-size: 12.5px; font-weight: 600; color: #1e293b; background: #fff; cursor: pointer; outline: none; }
        #live-control-console .cc-vol-wrap { display: inline-flex; align-items: center; gap: 8px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 4px 10px; }
        #live-control-console .cc-mute-btn { border: none; background: transparent; padding: 0; margin: 0; display: inline-flex; align-items: center; justify-content: center; cursor: pointer; }
        #live-control-console .cc-vol-slider { -webkit-appearance: none; appearance: none; width: 76px; height: 5px; border-radius: 999px; outline: none; cursor: pointer; }
        #live-control-console .cc-vol-slider::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; width: 13px; height: 13px; border-radius: 50%; background: #2563eb; border: 2px solid #fff; box-shadow: 0 1px 3px rgba(37,99,235,.45); cursor: pointer; }
        #live-control-console .cc-status-pill { display: inline-flex; align-items: center; gap: 7px; padding: 4px 12px; border-radius: 999px; border: 1px solid #e2e8f0; font-size: 13px; font-weight: 600; color: #1e293b; background: #f1f5f9; transition: all .2s; }
        #live-control-console .cc-dot { width: 8px; height: 8px; border-radius: 50%; background: #9ca3af; transition: all .2s; }
        #live-control-console .cc-switch { position: relative; width: 40px; height: 22px; cursor: pointer; }
        #live-control-console .cc-switch input { opacity: 0; width: 0; height: 0; }
        #live-control-console .cc-slider { position: absolute; inset: 0; background: #cbd5e1; border-radius: 999px; transition: .2s; }
        #live-control-console .cc-slider:before { content: ''; position: absolute; height: 16px; width: 16px; left: 3px; top: 3px; background: #fff; border-radius: 50%; transition: .2s; box-shadow: 0 1px 2px rgba(0,0,0,.15); }
        #live-control-console input:checked + .cc-slider { background: #22c55e; }
        #live-control-console input:checked + .cc-slider:before { transform: translateX(18px); }
        #live-control-console button.cc-btn-act { border: none; border-radius: 8px; padding: 6px 14px; font-size: 13px; font-weight: 600; color: #fff; cursor: pointer; }
        #live-control-console .cc-btn-reconnect { background: #eff6ff; color: #2563eb; border: 1px solid #bfdbfe; border-radius: 8px; padding: 6px 14px; font-size: 13px; font-weight: 600; cursor: pointer; }
      `;
      document.head.appendChild(style);
    }

    const container = document.createElement("div");
    container.id = "live-control-console";
    const initPct = Math.round((isMuted ? 0 : currentVolume) * 100);
    container.innerHTML = `
      <div class="cc-row">
        <div class="cc-left">
          <span class="cc-timer">${SVG_CLOCK}<span class="cc-timer-val">00:00</span></span>
          <span class="cc-live-badge" style="display: none;">● LIVE</span>
        </div>
        <div class="cc-right">
          <select class="cc-speed-sel">
            <option value="0.5">0.5x</option><option value="0.75">0.75x</option>
            <option value="1" selected>1.0x</option><option value="1.25">1.25x</option>
            <option value="1.5">1.5x</option><option value="2">2.0x</option>
          </select>
          <div class="cc-vol-wrap">
            <button type="button" class="cc-play-btn" title="Phát / Tạm dừng âm thanh">
              <svg class="ic-play" width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
              <svg class="ic-pause" width="12" height="12" viewBox="0 0 24 24" fill="currentColor" style="display:none"><path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/></svg>
            </button>
            <button type="button" class="cc-mute-btn" aria-pressed="${isMuted}">${isMuted ? SVG_VOL_OFF : SVG_VOL_ON}</button>
            <input type="range" class="cc-vol-slider" min="0" max="1" step="0.05" value="${isMuted ? 0 : currentVolume}">
            <span class="cc-vol-pct">${initPct}%</span>
          </div>
        </div>
      </div>
      <div class="cc-divider"></div>
      <div class="cc-row">
        <div class="cc-left">
          <span class="cc-status-pill"><span class="cc-dot"></span><span class="cc-status-text">Chưa kết nối</span></span>
          <label class="cc-switch"><input type="checkbox"><span class="cc-slider"></span></label>
        </div>
        <div class="cc-right">
          <button type="button" class="cc-btn-act">▶ Bật Live</button>
          <button type="button" class="cc-btn-reconnect">↻ Kết nối lại</button>
        </div>
      </div>
    `;
    anchor.insertAdjacentElement("afterend", container);

    els = {
      timerVal: container.querySelector(".cc-timer-val"),
      liveBadge: container.querySelector(".cc-live-badge"),
      spd: container.querySelector(".cc-speed-sel"),
      playBtn: container.querySelector(".cc-play-btn"),
      mute: container.querySelector(".cc-mute-btn"),
      volSlider: container.querySelector(".cc-vol-slider"),
      volPct: container.querySelector(".cc-vol-pct"),
      pill: container.querySelector(".cc-status-pill"),
      dot: container.querySelector(".cc-dot"),
      statusText: container.querySelector(".cc-status-text"),
      switchLabel: container.querySelector(".cc-switch"),
      chk: container.querySelector("input[type='checkbox']"),
      toggleBtn: container.querySelector(".cc-btn-act"),
      reconnectBtn: container.querySelector(".cc-btn-reconnect")
    };

    els.spd.onchange = () => applyPlaybackRate(els.spd.value);
    els.mute.onclick = () => LiveAudioControl.toggleMute();
    els.volSlider.addEventListener("input", () => LiveAudioControl.setVolume(els.volSlider.value));
    els.volSlider.addEventListener("change", () => LiveAudioControl.setVolume(els.volSlider.value));
    els.chk.onchange = () => (els.chk.checked ? executeStart() : executeStop());
    els.toggleBtn.onclick = () => (isLive ? executeStop() : executeStart());
    els.reconnectBtn.onclick = executeReconnect;

    // Giữ nguyên âm lượng và trạng thái tắt/bật tiếng khi đổi nhân vật
    document.addEventListener("avatar-user-selection", () => LiveAudioControl.apply());
    const avatarInput = document.getElementById("avatarId");
    if (avatarInput) {
      avatarInput.addEventListener("change", () => LiveAudioControl.apply());
    }

    const langSel = getLangSelect();
    if (langSel) {
      langSel.addEventListener("change", () => {
        const l = getCurrentLang();
        updateRefFields(l, true);
        setTimeout(() => {
          updateRefFields(getCurrentLang(), true);
          syncState();
        }, 80);
      });
    }

    bindVideoEvents();
    setInterval(() => {
      bindVideoEvents();
      syncState();
    }, 500);

    hidePreviewBadge();
    LiveAudioControl.apply();
    updateRefFields(getCurrentLang(), true);
    syncState();
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initConsole);
  } else {
    initConsole();
  }
})();
