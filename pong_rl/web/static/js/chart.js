// A minimal canvas line chart for the dashboard: no library, drawing only.
// PongChart.draw(canvas, points, options) plots points[i][options.key] against
// points[i].episode. options.min / options.max fix the y range; when left out it is fitted to
// the data. options.format turns a y value into an axis label.
(function (global) {
  "use strict";

  const COLORS = { background: "#000", grid: "#2a2a2a", axis: "#888", empty: "#666" };
  const PAD = { left: 56, right: 16, top: 12, bottom: 28 };
  const Y_TICKS = 4;
  const X_TICKS = 5;

  function niceRange(values, min, max) {
    let low = min !== undefined ? min : Math.min(...values);
    let high = max !== undefined ? max : Math.max(...values);
    if (low === high) {
      // A flat line still needs some height to be drawn in.
      low -= 1;
      high += 1;
    }
    return { low, high };
  }

  function draw(canvas, points, options) {
    const ctx = canvas.getContext("2d");
    const ratio = global.devicePixelRatio || 1;
    const width = canvas.width / ratio;
    const height = canvas.height / ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = COLORS.background;
    ctx.fillRect(0, 0, width, height);
    ctx.font = "12px system-ui, sans-serif";

    if (points.length === 0) {
      ctx.fillStyle = COLORS.empty;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("no data yet: start a run", width / 2, height / 2);
      return;
    }

    const format = options.format || ((value) => value.toFixed(2));
    const values = points.map((point) => point[options.key]);
    const { low, high } = niceRange(values, options.min, options.max);
    const firstEpisode = points[0].episode;
    const lastEpisode = Math.max(points[points.length - 1].episode, firstEpisode + 1);
    const plotWidth = width - PAD.left - PAD.right;
    const plotHeight = height - PAD.top - PAD.bottom;
    const toX = (episode) =>
      PAD.left + ((episode - firstEpisode) / (lastEpisode - firstEpisode)) * plotWidth;
    const toY = (value) => PAD.top + (1 - (value - low) / (high - low)) * plotHeight;

    // Grid lines and labels.
    ctx.strokeStyle = COLORS.grid;
    ctx.fillStyle = COLORS.axis;
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= Y_TICKS; i++) {
      const value = low + ((high - low) * i) / Y_TICKS;
      const y = toY(value);
      ctx.beginPath();
      ctx.moveTo(PAD.left, y);
      ctx.lineTo(width - PAD.right, y);
      ctx.stroke();
      ctx.fillText(format(value), PAD.left - 6, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    let lastLabel = null;
    for (let i = 0; i <= X_TICKS; i++) {
      const episode = Math.round(firstEpisode + ((lastEpisode - firstEpisode) * i) / X_TICKS);
      if (episode !== lastLabel) {
        // Short runs round several ticks to the same episode: label it once.
        ctx.fillText(String(episode), toX(episode), height - PAD.bottom + 6);
        lastLabel = episode;
      }
    }

    // The line itself.
    ctx.strokeStyle = options.color;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    points.forEach((point, i) => {
      const x = toX(point.episode);
      const y = toY(point[options.key]);
      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();
  }

  global.PongChart = { draw };
})(window);
