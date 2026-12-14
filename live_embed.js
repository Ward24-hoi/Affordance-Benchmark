(() => {
  const host = element.querySelector("[data-affordance-live]");
  if (!host || host.dataset.socketReady === "1") return;
  host.dataset.socketReady = "1";
  const canvas = host.querySelector("[data-live-canvas]");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const placeholder = host.querySelector("[data-live-placeholder]");
  const cameraState = host.querySelector("[data-live-camera-state]");
  const stats = host.querySelector("[data-live-stats]");
  const legend = host.querySelector("[data-live-legend]");
  const gateway = __GATEWAY_WS__;
  const classNames = __CLASS_NAMES__;
  const palette = ["#e63946", "#1d78b5", "#f4a261", "#2a9d8f", "#7c5ba6", "#e9c46a", "#4caf50", "#d65db1", "#696969"];
  const paletteRGB = palette.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
  const heat = Array.from({ length: 256 }, (_, i) => {
    const v = i / 255;
    return [Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3))) * 255, Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2))) * 255, Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1))) * 255, 60 + 140 * v];
  });
  let socket = null, lastFrameAt = 0, fps = 0, active = false;
  const say = text => { placeholder.textContent = text; placeholder.hidden = false; };
  const threshold = () => {
    const input = document.querySelector("#live-threshold input[type=range]");
    return input ? Number(input.value) : 0.5;
  };
  function colorFor(id) { return palette[(id - 1) % palette.length]; }
  function renderLegend(ids) {
    legend.replaceChildren();
    if (!ids || !ids.length) { legend.hidden = true; return; }
    ids.forEach(id => {
      const item = document.createElement("span"); item.className = "live-legend-item";
      const swatch = document.createElement("i"); swatch.style.backgroundColor = colorFor(id);
      const label = document.createElement("span"); label.textContent = classNames[id - 1] || `Class ${id}`;
      item.append(swatch, label); legend.appendChild(item);
    });
    legend.hidden = false;
  }
  async function drawResult(buffer) {
    const bytes = new Uint8Array(buffer), view = new DataView(buffer);
    const headerLength = view.getUint32(0), header = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + headerLength)));
    const payloadStart = 4 + headerLength;
    if (header.error) { say(header.error); return; }
    const frameLength = header.frame_len || 0;
    const frameBlob = new Blob([bytes.slice(payloadStart, payloadStart + frameLength)], { type: "image/jpeg" });
    const maskBlob = new Blob([bytes.slice(payloadStart + frameLength)], { type: "image/png" });
    const [frame, maskBitmap] = await Promise.all([createImageBitmap(frameBlob), createImageBitmap(maskBlob, { colorSpaceConversion: "none" })]);
    canvas.width = frame.width; canvas.height = frame.height;
    ctx.drawImage(frame, 0, 0);
    const base = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const maskCanvas = document.createElement("canvas"); maskCanvas.width = canvas.width; maskCanvas.height = canvas.height;
    const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
    maskCtx.drawImage(maskBitmap, 0, 0, canvas.width, canvas.height);
    const mask = maskCtx.getImageData(0, 0, canvas.width, canvas.height).data;
    const data = base.data;
    if (header.kind === "classes") {
      for (let i = 0; i < mask.length; i += 4) {
        const id = mask[i]; if (!id) continue;
        const [r, g, b] = paletteRGB[(id - 1) % paletteRGB.length], a = 0.59;
        data[i] = data[i] * (1 - a) + r * a; data[i + 1] = data[i + 1] * (1 - a) + g * a; data[i + 2] = data[i + 2] * (1 - a) + b * a;
      }
      renderLegend(header.class_ids || []);
    } else {
      const cutoff = threshold();
      for (let i = 0; i < mask.length; i += 4) {
        const v = mask[i] / 255; if (v < cutoff) continue;
        const [r, g, b, alpha] = heat[mask[i]], a = alpha / 255;
        data[i] = data[i] * (1 - a) + r * a; data[i + 1] = data[i + 1] * (1 - a) + g * a; data[i + 2] = data[i + 2] * (1 - a) + b * a;
      }
      renderLegend([]);
    }
    ctx.putImageData(base, 0, 0); placeholder.hidden = true;
    const now = performance.now(); fps = lastFrameAt ? 0.8 * fps + 0.2 * (1000 / (now - lastFrameAt)) : 0; lastFrameAt = now;
    const latency = Number.isFinite(Number(header.ms)) ? `${Number(header.ms).toFixed(1)} ms` : "-";
    stats.textContent = `Latency ${latency}  |  FPS ${fps ? fps.toFixed(1) : "-"}`;
    cameraState.textContent = "Phone connected"; cameraState.classList.add("live-connected");
    active = true;
    frame.close(); maskBitmap.close();
  }
  function connect() {
    if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) return;
    socket = new WebSocket(`${gateway}/ws?role=viewer`); socket.binaryType = "arraybuffer";
    socket.onopen = () => {
      cameraState.textContent = "Waiting for phone";
      cameraState.classList.remove("live-connected");
      say("Dashboard connected. Scan the QR code to start the phone camera.");
      socket.send(JSON.stringify({ size: 960 }));
    };
    socket.onmessage = event => {
      if (typeof event.data === "string") {
        const message = JSON.parse(event.data);
        if ("camera" in message) {
          cameraState.textContent = message.camera ? "Phone connected" : "Waiting for phone";
          cameraState.classList.toggle("live-connected", Boolean(message.camera));
          if (message.camera) say("Phone connected. Waiting for the first model output…");
          else { active = false; say("Waiting for phone camera. Scan the QR code to connect."); }
        }
        return;
      }
      drawResult(event.data).catch(error => say(`Could not display model output: ${error.message}`));
    };
    socket.onclose = () => { cameraState.textContent = "Reconnecting"; cameraState.classList.remove("live-connected"); say("Connecting to the live service..."); setTimeout(connect, 1000); };
    socket.onerror = () => { try { socket.close(); } catch (_) {} };
  }
  connect();
})();
