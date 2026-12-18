let pc = null;
let sessionId = null;

async function start() {
  document.getElementById("replyBox").innerText = "Đang kết nối WebRTC...";
  pc = new RTCPeerConnection();
  pc.addTransceiver("video", { direction: "recvonly" });
  pc.addTransceiver("audio", { direction: "recvonly" });

  pc.ontrack = (event) => {
    document.getElementById("video").srcObject = event.streams[0];
  };

  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);

  await new Promise((resolve) => {
    if (pc.iceGatheringState === "complete") resolve();
    else {
      pc.addEventListener("icegatheringstatechange", () => {
        if (pc.iceGatheringState === "complete") resolve();
      });
    }
  });

  const res = await fetch("/offer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sdp: pc.localDescription.sdp,
      type: pc.localDescription.type
    })
  });

  const answer = await res.json();
  sessionId = answer.sessionid;
  await pc.setRemoteDescription({ sdp: answer.sdp, type: answer.type });
  document.getElementById("replyBox").innerText = `Đã kết nối (Phiên: ${sessionId})`;
}

async function sendTalk(type) {
  const text = document.getElementById("inputText").value.trim();
  if (!sessionId) return alert("Hãy bấm '1. Kết nối Avatar' trước!");
  if (!text) return;

  document.getElementById("replyBox").innerText = "Đang xử lý giọng nói...";
  const res = await fetch("/human", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sessionid: sessionId, text, type })
  });
  const data = await res.json();
  document.getElementById("replyBox").innerText = data.reply ? `Mai: ${data.reply}` : `Lỗi: ${data.error}`;
}

async function interrupt() {
  if (!sessionId) return;
  await fetch("/interrupt_talk", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sessionid: sessionId })
  });
  document.getElementById("replyBox").innerText = "Đã ngắt lời.";
}
