(function () {
  // 1. Bảo vệ RTCPeerConnection.setRemoteDescription tránh lỗi "Called in wrong state: stable"
  const origSetRemote = RTCPeerConnection.prototype.setRemoteDescription;
  RTCPeerConnection.prototype.setRemoteDescription = async function (desc) {
    if (desc && desc.type === "answer" && this.signalingState !== "have-local-offer") {
      console.warn("[LipSyncGuard] Bỏ qua answer SDP vì state hiện tại là:", this.signalingState);
      return;
    }
    return origSetRemote.apply(this, arguments);
  };

  // 2. Đồng bộ linh hoạt giữa thẻ <video> avatar và <audio> đang phát
  function attachFlexibleSync() {
    const video = document.querySelector("video");
    const audio = document.querySelector("audio");
    if (!video || !audio) return;

    const MAX_DRIFT = 0.12; // Lệch > 120ms sẽ tự căn chỉnh lại
    const HARD_SYNC = 0.45; // Lệch > 450ms sẽ nhảy thời gian trực tiếp

    setInterval(() => {
      const ctrl = window.LiveAudioController;
      const baseRate = ctrl ? ctrl.getPlaybackRate() : 1.0;
      const mux = document.getElementById("muxedVideo");
      const muxActive = Boolean(mux && mux.style.display !== "none");
      // Khi đang phát video .mp4 ghép cứng đồng bộ (Muxed A/V), không can thiệp tốc độ video nền
      if (muxActive) {
        if (Math.abs(mux.playbackRate - baseRate) > 0.01) {
          try { mux.playbackRate = baseRate; } catch (_) {}
        }
        return;
      }
      if (audio.paused || audio.ended) {
        if (Math.abs(video.playbackRate - baseRate) > 0.01) video.playbackRate = baseRate;
        return;
      }
      if (video.paused) {
        video.play().catch(() => {});
      }

      // Chỉ đồng bộ khi video là luồng file có duration hữu hạn
      if (Number.isFinite(video.duration) && video.duration > 0) {
        const targetTime = audio.currentTime % video.duration;
        let drift = targetTime - video.currentTime;

        // Xử lý vòng lặp video
        if (drift > video.duration / 2) drift -= video.duration;
        if (drift < -video.duration / 2) drift += video.duration;

        if (Math.abs(drift) > HARD_SYNC) {
          video.currentTime = targetTime;
          video.playbackRate = baseRate;
        } else if (Math.abs(drift) > MAX_DRIFT) {
          video.playbackRate = drift > 0 ? +(baseRate * 1.12).toFixed(2) : +(baseRate * 0.9).toFixed(2);
        } else if (Math.abs(video.playbackRate - baseRate) > 0.01) {
          video.playbackRate = baseRate;
        }
      }
    }, 80);

    audio.addEventListener("ended", () => {
      video.playbackRate = window.LiveAudioController ? window.LiveAudioController.getPlaybackRate() : 1.0;
    });
    console.log("[LipSyncGuard] Đã kích hoạt đồng bộ linh hoạt audio <-> video.");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", attachFlexibleSync);
  } else {
    attachFlexibleSync();
  }
})();
