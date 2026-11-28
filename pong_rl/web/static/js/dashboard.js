// Wires the /dashboard page: Start/Stop send commands to the server, and the /train/stream
// SSE feed fills the stats and the charts. Training runs on the server; this file only
// sends requests and draws what comes back.
(function () {
  "use strict";

  const MAX_POINTS = 2000; // matches the server's history cap

  const form = document.getElementById("controls");
  const inputs = {
    episodes: document.getElementById("episodes"),
    difficulty: document.getElementById("difficulty"),
    seed: document.getElementById("seed"),
  };
  const buttons = { start: document.getElementById("start"), stop: document.getElementById("stop") };
  const errorBox = document.getElementById("error");
  const stats = {
    status: document.getElementById("status"),
    episode: document.getElementById("episode"),
    total: document.getElementById("total"),
    reward: document.getElementById("reward"),
    winRate: document.getElementById("win-rate"),
    epsilon: document.getElementById("epsilon"),
  };
  const charts = [
    {
      canvas: document.getElementById("reward-chart"),
      options: { key: "reward", color: "#4fc3f7" },
    },
    {
      canvas: document.getElementById("win-chart"),
      options: {
        key: "win_rate",
        color: "#ffb74d",
        min: 0,
        max: 1,
        format: (value) => Math.round(value * 100) + "%",
      },
    },
  ];

  let points = [];
  let source = null;

  function drawCharts() {
    charts.forEach((chart) => PongChart.draw(chart.canvas, points, chart.options));
  }

  function showStatus(event) {
    const running = event.status === "running";
    stats.status.textContent = event.status === "error" ? "error: " + event.error : event.status;
    stats.episode.textContent = event.episode;
    stats.total.textContent = event.params ? event.params.episodes : "-";
    buttons.start.disabled = running;
    buttons.stop.disabled = !running;
    const last = points[points.length - 1];
    stats.reward.textContent = last ? last.reward.toFixed(3) : "-";
    stats.winRate.textContent = last ? (last.win_rate * 100).toFixed(1) + "%" : "-";
    stats.epsilon.textContent = last ? last.epsilon.toFixed(3) : "-";
  }

  function onMetrics(message) {
    const event = JSON.parse(message.data);
    points = event.reset ? event.points : points.concat(event.points);
    if (points.length > MAX_POINTS) {
      points = points.slice(points.length - MAX_POINTS);
    }
    showStatus(event);
    drawCharts();
  }

  function connect() {
    if (source) {
      source.close();
    }
    source = new EventSource(form.dataset.streamUrl);
    source.onmessage = onMetrics;
    source.onerror = () => {
      stats.status.textContent =
        source.readyState === EventSource.CLOSED ? "disconnected" : "reconnecting";
    };
  }

  async function send(url, body) {
    errorBox.textContent = "";
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        errorBox.textContent = data.error || "request failed (" + response.status + ")";
      }
    } catch (error) {
      errorBox.textContent = "could not reach the server";
    }
    // The stream reports the new status; the buttons follow it from there.
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    send(form.dataset.startUrl, {
      episodes: Number(inputs.episodes.value),
      difficulty: inputs.difficulty.value,
      seed: Number(inputs.seed.value),
    });
  });
  buttons.stop.addEventListener("click", () => send(form.dataset.stopUrl));

  // Match each canvas resolution to its on-screen size so the lines stay sharp.
  function resize() {
    const ratio = window.devicePixelRatio || 1;
    charts.forEach(({ canvas }) => {
      canvas.width = Math.round(canvas.clientWidth * ratio);
      canvas.height = Math.round(canvas.clientHeight * ratio);
    });
    drawCharts();
  }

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
