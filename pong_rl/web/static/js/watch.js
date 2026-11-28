// Wires the /watch page: opens the SSE stream, hands each frame to PongRender and fills in
// the HUD. It only displays what the server sends.
(function () {
  "use strict";

  const canvas = document.getElementById("field");
  const select = document.getElementById("difficulty");
  const status = document.getElementById("status");
  const hud = {
    scoreLeft: document.getElementById("score-left"),
    scoreRight: document.getElementById("score-right"),
    rally: document.getElementById("rally"),
    agent: document.getElementById("agent"),
  };
  const AGENT_LABELS = { trained: "trained Q-table", untrained: "untrained (random)" };

  let source = null;
  let lastFrame = null;

  function show(frame) {
    lastFrame = frame;
    PongRender.drawFrame(canvas, frame);
    hud.scoreLeft.textContent = frame.score.left;
    hud.scoreRight.textContent = frame.score.right;
    hud.rally.textContent = frame.rally;
    hud.agent.textContent = AGENT_LABELS[frame.agent] || frame.agent;
  }

  function connect() {
    if (source) {
      source.close();
    }
    const params = new URLSearchParams({ difficulty: select.value });
    source = new EventSource(canvas.dataset.streamUrl + "?" + params);
    status.textContent = "connecting";
    source.onopen = () => {
      status.textContent = "live";
    };
    source.onmessage = (event) => show(JSON.parse(event.data));
    source.onerror = () => {
      // EventSource retries on its own unless the server refused the request.
      status.textContent = source.readyState === EventSource.CLOSED ? "disconnected" : "reconnecting";
    };
  }

  // Match the canvas resolution to its on-screen size so the drawing stays sharp.
  function resize() {
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(canvas.clientHeight * ratio);
    if (lastFrame) {
      PongRender.drawFrame(canvas, lastFrame);
    }
  }

  select.addEventListener("change", connect);
  window.addEventListener("resize", resize);
  window.addEventListener("pagehide", () => source && source.close());
  // A page restored from the back/forward cache keeps the closed stream: open a new one.
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) {
      connect();
    }
  });
  resize();
  connect();
})();
