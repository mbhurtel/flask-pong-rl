// Wires the /play page: keys move the left paddle, the session's SSE stream draws the game
// through PongRender (the /watch renderer). The server owns the game; this file only sends
// the held direction and draws what comes back. An input is sent only when the direction
// changes (a key goes down or up), never once per frame.
(function () {
  "use strict";

  const canvas = document.getElementById("field");
  const status = document.getElementById("status");
  const hud = {
    scoreLeft: document.getElementById("score-left"),
    scoreRight: document.getElementById("score-right"),
    rally: document.getElementById("rally"),
  };
  // event.code names the physical key, so Shift or Caps Lock (W vs. w) cannot leave a key
  // stuck.
  const KEYS = { KeyW: "up", ArrowUp: "up", KeyS: "down", ArrowDown: "down" };

  // Keys currently down, oldest first: the last one pressed decides the direction, so
  // pressing down while up is held moves down, and letting go of down moves up again.
  const held = [];
  let sent = "stay";
  let source = null;
  let lastFrame = null;
  let ended = false;

  function direction() {
    return held.length ? KEYS[held[held.length - 1]] : "stay";
  }

  // One request at a time: two in flight could reach the threaded server out of order and
  // leave the paddle moving after the key was released. While one is out, later changes
  // only update `held`; the loop sends the newest direction once the request returns.
  let sending = false;

  async function sendIfChanged() {
    if (sending) {
      return;
    }
    sending = true;
    try {
      while (!ended && direction() !== sent) {
        const action = direction();
        const response = await fetch(canvas.dataset.inputUrl, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session: canvas.dataset.session, action }),
        });
        if (response.status === 404) {
          endSession();
        } else if (response.ok) {
          sent = action;
        } else {
          status.textContent = "input refused (" + response.status + ")";
          break;
        }
      }
    } catch (error) {
      status.textContent = "could not reach the server";
    } finally {
      sending = false;
    }
  }

  function endSession() {
    ended = true;
    if (source) {
      source.close();
    }
    status.textContent = "session expired: press New game";
  }

  // Keys typed into the form (arrows in a select) belong to the form, not the paddle.
  const inForm = (event) => event.target.closest && event.target.closest("form");

  document.addEventListener("keydown", (event) => {
    if (!(event.code in KEYS) || inForm(event)) {
      return;
    }
    event.preventDefault(); // the arrows would scroll the page
    if (!held.includes(event.code)) {
      held.push(event.code); // auto-repeat sends keydown again: count each key once
    }
    sendIfChanged();
  });
  document.addEventListener("keyup", (event) => {
    const index = held.indexOf(event.code);
    if (index !== -1) {
      held.splice(index, 1);
      sendIfChanged();
    }
  });
  // A key released while the tab is in the background never sends keyup: stop moving.
  window.addEventListener("blur", () => {
    held.length = 0;
    sendIfChanged();
  });

  function show(frame) {
    lastFrame = frame;
    PongRender.drawFrame(canvas, frame);
    hud.scoreLeft.textContent = frame.score.left;
    hud.scoreRight.textContent = frame.score.right;
    hud.rally.textContent = frame.rally;
  }

  function connect() {
    if (source) {
      source.close();
    }
    source = new EventSource(canvas.dataset.streamUrl);
    status.textContent = "connecting";
    source.onopen = () => {
      status.textContent = "live";
    };
    source.onmessage = (event) => show(JSON.parse(event.data));
    source.onerror = () => {
      // A refused stream (404: the session expired) closes for good; anything else retries.
      if (source.readyState === EventSource.CLOSED) {
        endSession();
      } else {
        status.textContent = "reconnecting";
      }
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

  window.addEventListener("resize", resize);
  window.addEventListener("pagehide", () => source && source.close());
  window.addEventListener("pageshow", (event) => {
    if (event.persisted && !ended) {
      connect();
    }
  });
  resize();
  canvas.focus();
  connect();
})();
