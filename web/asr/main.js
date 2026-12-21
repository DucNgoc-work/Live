(function () {
  let audioCtx = null;
  let mediaStream = null;
  let processor = null;
  let wsClient = null;
  let recording = false;

  async function startASRRecording(onText, onStatus) {
    if (recording) return;
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(mediaStream);
    processor = audioCtx.createScriptProcessor(4096, 1, 1);

    wsClient = new window.WebSocketConnectMethod({
      msgHandle: (msg) => onText && onText(msg),
      stateHandle: (code) => onStatus && onStatus(code),
    });
    wsClient.wsStart();

    processor.onaudioprocess = (e) => {
      if (!recording) return;
      const raw = e.inputBuffer.getChannelData(0);
      const down = window.PCMUtil.downsampleBuffer(raw, audioCtx.sampleRate, 16000);
      const pcm16 = window.PCMUtil.floatTo16BitPCM(down);
      wsClient.wsSend(pcm16.buffer);
    };

    source.connect(processor);
    processor.connect(audioCtx.destination);
    recording = true;
  }

  function stopASRRecording() {
    recording = false;
    if (processor) { try { processor.disconnect(); } catch {} processor = null; }
    if (audioCtx) { try { audioCtx.close(); } catch {} audioCtx = null; }
    if (mediaStream) { mediaStream.getTracks().forEach((t) => t.stop()); mediaStream = null; }
    if (wsClient) { wsClient.wsStop(); wsClient = null; }
  }

  window.startASRRecording = startASRRecording;
  window.stopASRRecording = stopASRRecording;
})();
