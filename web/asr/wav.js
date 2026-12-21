(function (global) {
  function encodeWAV(samplesInt16, sampleRate = 16000, numChannels = 1) {
    const buffer = new ArrayBuffer(44 + samplesInt16.length * 2);
    const view = new DataView(buffer);

    function writeStr(offset, str) {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    }

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samplesInt16.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * numChannels * 2, true);
    view.setUint16(32, numChannels * 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samplesInt16.length * 2, true);

    let offset = 44;
    for (let i = 0; i < samplesInt16.length; i++, offset += 2) {
      view.setInt16(offset, samplesInt16[i], true);
    }
    return new Blob([view], { type: "audio/wav" });
  }

  global.WAVUtil = { encodeWAV };
})(window);
