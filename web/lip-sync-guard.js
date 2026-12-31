(function () {
  // 1. Bảo vệ RTCPeerConnection.setRemoteDescription tránh lỗi "Called in wrong state: stable"
  const origSetRemote = RTCPeerConnection.prototype.setRemoteDescription;
  RTCPeerConnection.prototype.setRemoteDescription = async function (desc) {
    if (desc && desc.type === "answer" && this.signalingState !== "have-local-offer") {
      console.warn("[LipSyncGuard] Bỏ qua answer SDP vì state hiện tại là:", this.signalingState);
      return;
    }
    watchPeer(this);
    return origSetRemote.apply(this, arguments);
  };

  // 2. WebRTC: trình duyệt tự ghép tiếng và hình theo mốc RTCP. Không đổi playbackRate ở đây vì sẽ phá mốc đó;
  //    chỉ đo độ lệch thật tại lúc phát để kiểm tra. Xem bằng window.LipSyncGuard.offsetMs (dương = hình muộn).
  const guard = (window.LipSyncGuard = { offsetMs: null, history: [] });
  const watched = new WeakSet();

  function watchPeer(pc) {
    if (watched.has(pc)) return;
    watched.add(pc);
    const timer = setInterval(async () => {
      if (pc.connectionState === "closed" || pc.connectionState === "failed") {
        clearInterval(timer);
        guard.offsetMs = null;
        return;
      }
      if (pc.connectionState !== "connected") return;
      try {
        const at = {};
        (await pc.getStats()).forEach((s) => {
          if (s.type === "inbound-rtp" && s.estimatedPlayoutTimestamp) at[s.kind] = s.estimatedPlayoutTimestamp;
        });
        if (at.audio && at.video) {
          guard.offsetMs = Math.round(at.audio - at.video);
          guard.history.push(guard.offsetMs);
          if (guard.history.length > 120) guard.history.shift();
        }
      } catch (_) {}
    }, 1000);
  }

  // 3. Video dạng file (có thời lượng) đi kèm <audio>: bám theo đồng hồ của âm thanh
  function attachFileSync() {
    const MAX_DRIFT = 0.045;
    const HARD_SYNC = 0.3;
    setInterval(() => {
      const audio = document.getElementById("ttsAudio") || document.querySelector("audio");
      const video = document.getElementById("avatarVideo") || document.querySelector("video");
      if (!video || video.srcObject || video.id === "muxedVideo") return;
      if (!Number.isFinite(video.duration) || video.duration <= 0) return;
      if (!audio || audio.srcObject || audio.paused || audio.ended) {
        if (video.playbackRate !== 1.0) video.playbackRate = 1.0;
        return;
      }
      if (video.paused) video.play().catch(() => {});
      const target = audio.currentTime % video.duration;
      let drift = target - video.currentTime;
      if (drift > video.duration / 2) drift -= video.duration;
      if (drift < -video.duration / 2) drift += video.duration;
      const rate = audio.playbackRate || 1.0;
      if (Math.abs(drift) > HARD_SYNC) {
        video.currentTime = target;
        video.playbackRate = rate;
      } else if (Math.abs(drift) > MAX_DRIFT) {
        video.playbackRate = rate * (drift > 0 ? 1.08 : 0.92);
      } else if (video.playbackRate !== rate) {
        video.playbackRate = rate;
      }
    }, 80);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", attachFileSync);
  } else {
    attachFileSync();
  }
})();
