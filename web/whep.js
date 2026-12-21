(function (global) {
  class WHEPClient {
    constructor(videoEl, options = {}) {
      this.videoEl = videoEl;
      this.iceServers = options.iceServers || [{ urls: "stun:stun.l.google.com:19302" }];
      this.pc = null;
      this.resourceUrl = null;
    }

    async connect(whepUrl) {
      this.disconnect();
      this.pc = new RTCPeerConnection({ iceServers: this.iceServers });
      this.pc.addTransceiver("video", { direction: "recvonly" });
      this.pc.addTransceiver("audio", { direction: "recvonly" });

      const stream = new MediaStream();
      this.videoEl.srcObject = stream;
      this.pc.ontrack = (evt) => {
        stream.addTrack(evt.track);
        this.videoEl.play().catch(() => {});
      };

      const offer = await this.pc.createOffer();
      await this.pc.setLocalDescription(offer);
      await this._waitIce(2500);

      const res = await fetch(whepUrl, {
        method: "POST",
        headers: { "Content-Type": "application/sdp" },
        body: this.pc.localDescription.sdp,
      });
      if (!res.ok) {
        throw new Error(`WHEP lỗi HTTP ${res.status}`);
      }
      this.resourceUrl = res.headers.get("Location");
      const answerSdp = await res.text();
      await this.pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
      return this.pc;
    }

    _waitIce(timeoutMs) {
      if (this.pc.iceGatheringState === "complete") return Promise.resolve();
      return new Promise((resolve) => {
        const t = setTimeout(resolve, timeoutMs);
        this.pc.addEventListener("icegatheringstatechange", () => {
          if (this.pc.iceGatheringState === "complete") {
            clearTimeout(t);
            resolve();
          }
        });
      });
    }

    disconnect() {
      if (this.resourceUrl) {
        fetch(this.resourceUrl, { method: "DELETE" }).catch(() => {});
        this.resourceUrl = null;
      }
      if (this.pc) {
        try { this.pc.close(); } catch {}
        this.pc = null;
      }
    }
  }

  global.WHEPClient = WHEPClient;
})(window);
