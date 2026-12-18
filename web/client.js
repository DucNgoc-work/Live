let _pc = null;
async function start(avatarId = "ngoclinh") {
  if (_pc) _pc.close();
  _pc = new RTCPeerConnection();
  _pc.ontrack = (evt) => {
    const v = document.getElementById("v") || document.getElementById("avatarVideo");
    if (v && evt.streams && evt.streams[0]) v.srcObject = evt.streams[0];
  };
  _pc.addTransceiver("video", { direction: "recvonly" });
  _pc.addTransceiver("audio", { direction: "recvonly" });
  const offer = await _pc.createOffer();
  await _pc.setLocalDescription(offer);
  const res = await fetch("/offer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sdp: _pc.localDescription.sdp, type: _pc.localDescription.type, avatar_id: avatarId })
  });
  const ans = await res.json();
  if (ans.sdp) await _pc.setRemoteDescription(new RTCSessionDescription({ sdp: ans.sdp, type: ans.type }));
  return ans;
}
