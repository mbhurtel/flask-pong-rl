// Draws one /stream frame on a canvas. Drawing only: the server owns all game state and
// logic, and every size comes from frame.field, so this file has no game constants.
(function (global) {
  "use strict";

  const COLORS = {
    outside: "#000",
    field: "#0b1a12",
    line: "#2e4a3a",
    score: "#4f6f5d",
    left: "#4fc3f7",
    right: "#ffb74d",
    ball: "#ffffff",
  };

  // Scale the server's field to the canvas, keeping its aspect ratio (letterboxed).
  function fitField(canvas, field) {
    const scale = Math.min(canvas.width / field.width, canvas.height / field.height);
    const offsetX = (canvas.width - field.width * scale) / 2;
    const offsetY = (canvas.height - field.height * scale) / 2;
    return { scale, offsetX, offsetY };
  }

  function drawFrame(canvas, frame) {
    const ctx = canvas.getContext("2d");
    const field = frame.field;
    const { scale, offsetX, offsetY } = fitField(canvas, field);

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = COLORS.outside;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // From here on, draw in field coordinates (px of the server's field).
    ctx.setTransform(scale, 0, 0, scale, offsetX, offsetY);
    ctx.fillStyle = COLORS.field;
    ctx.fillRect(0, 0, field.width, field.height);

    ctx.strokeStyle = COLORS.line;
    ctx.lineWidth = 2;
    ctx.setLineDash([10, 10]);
    ctx.beginPath();
    ctx.moveTo(field.width / 2, 0);
    ctx.lineTo(field.width / 2, field.height);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = COLORS.score;
    ctx.font = "bold 48px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(String(frame.score.left), field.width / 4, 16);
    ctx.fillText(String(frame.score.right), (field.width * 3) / 4, 16);

    const top = (y) => y - field.paddle_height / 2;
    ctx.fillStyle = COLORS.left;
    ctx.fillRect(field.paddle_margin, top(frame.paddles.left), field.paddle_width, field.paddle_height);
    ctx.fillStyle = COLORS.right;
    ctx.fillRect(
      field.width - field.paddle_margin - field.paddle_width,
      top(frame.paddles.right),
      field.paddle_width,
      field.paddle_height
    );

    ctx.fillStyle = COLORS.ball;
    ctx.beginPath();
    ctx.arc(frame.ball.x, frame.ball.y, field.ball_radius, 0, 2 * Math.PI);
    ctx.fill();
  }

  global.PongRender = { drawFrame };
})(window);
