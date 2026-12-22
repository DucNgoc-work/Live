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
      if (audio.paused || audio.ended) {
        if (video.playbackRate !== 1.0) video.playbackRate = 1.0;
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
          video.playbackRate = 1.0;
        } else if (Math.abs(drift) > MAX_DRIFT) {
          video.playbackRate = drift > 0 ? 1.12 : 0.9;
        } else if (video.playbackRate !== 1.0) {
          video.playbackRate = 1.0;
        }
      }
    }, 80);

    audio.addEventListener("ended", () => {
      video.playbackRate = 1.0;
    });
    console.log("[LipSyncGuard] Đã kích hoạt đồng bộ linh hoạt audio <-> video.");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", attachFlexibleSync);
  } else {
    attachFlexibleSync();
  }
})();
