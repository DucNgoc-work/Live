(function (global) {
  class WebSocketConnectMethod {
    constructor(config = {}) {
      this.url = config.url || `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/asr`;
      this.msgHandle = config.msgHandle || (() => {});
      this.stateHandle = config.stateHandle || (() => {});
      this.ws = null;
    }

    wsStart() {
      this.wsStop();
      this.ws = new WebSocket(this.url);
      this.ws.binaryType = "arraybuffer";
      this.ws.onopen = () => this.stateHandle(0);
      this.ws.onclose = () => this.stateHandle(1);
      this.ws.onerror = (err) => this.stateHandle(2, err);
      this.ws.onmessage = (evt) => this.msgHandle(evt.data);
    }

    wsSend(data) {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(data);
      }
    }

    wsStop() {
      if (this.ws) {
        try { this.ws.close(); } catch {}
        this.ws = null;
      }
    }
  }

  global.WebSocketConnectMethod = WebSocketConnectMethod;
})(window);
