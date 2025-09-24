// static/app.js
(function () {
  const startBtn = document.getElementById('startBtn');
  const stopBtn = document.getElementById('stopBtn');
  const statusBadge = document.getElementById('statusBadge');
  const logBox = document.getElementById('logBox');
  const tgStatus = document.getElementById('tgStatus');
  const vidSrc = document.getElementById('vidSrc');
  const room1Label = document.getElementById('room1Label');
  const liveState = document.getElementById('liveState');
  const liveMonitor = document.getElementById('liveMonitor');
  const alarmOverlay = document.getElementById('alarmOverlay');

  // Noise for placeholder monitors
  function setupNoiseCanvas(canvas, fps = 12) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    function resize() {
      const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(2, Math.floor(rect.width * dpr));
      canvas.height = Math.max(2, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener('resize', resize);

    let last = 0;
    function frame(t) {
      requestAnimationFrame(frame);
      if (t - last < 1000 / fps) return;
      last = t;
      const width = canvas.width, height = canvas.height;
      const img = ctx.createImageData(width, height);
      const buf = img.data;
      for (let i = 0; i < buf.length; i += 4) {
        const v = Math.random() * 255;
        buf[i] = v; buf[i+1] = v; buf[i+2] = v; buf[i+3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    }
    requestAnimationFrame(frame);
  }
  ['noise2','noise3','noise4'].forEach(id => setupNoiseCanvas(document.getElementById(id), 10));

  async function refreshStatus() {
    try {
      const res = await fetch('/status');
      const s = await res.json();
      statusBadge.textContent = s.running ? '執行中' : '未執行';
      statusBadge.className = 'badge ' + (s.running ? 'ok' : 'idle');
      tgStatus.textContent = s.telegram_ready ? '已設定 ✅' : '未設定 ⚠️';
      vidSrc.textContent = s.video_src;
      if (s.room_name && room1Label) room1Label.textContent = s.room_name;
      if (liveState) liveState.textContent = s.running ? '偵測執行中' : '等待啟動...';
    } catch (e) {
      statusBadge.textContent = '狀態錯誤';
      statusBadge.className = 'badge warn';
      if (liveState) liveState.textContent = '狀態錯誤';
    }
  }

  function appendLog(item) {
    if (item.kind === "state") return; // 隱藏 state
    const p = document.createElement('div');
    p.className = 'log-item ' + (item.kind || 'info');
    const pre = document.createElement('pre');
    pre.textContent = `[${item.ts || '--'}] (${item.kind}) ${item.msg}`;
    p.appendChild(pre);
    logBox.prepend(p);

    // 警報事件 → 觸發視覺/音效
    if (item.kind === 'alert') {
      triggerAlarm();
    }
  }

  // 視覺 + 音效警報（8 秒）：紅色閃爍覆蓋 + 3 聲嗶音
  function triggerAlarm() {
    if (liveMonitor) {
      liveMonitor.classList.add('alarm');
      if (alarmOverlay) alarmOverlay.classList.add('show');
      setTimeout(() => {
        liveMonitor.classList.remove('alarm');
        if (alarmOverlay) alarmOverlay.classList.remove('show');
      }, 8000);
    }
    // 嗶音（Web Audio）：需要用戶互動（按過啟動鍵）後才允許自動播放
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const beep = (t0, freq = 880, dur = 0.15) => {
        const o = ctx.createOscillator();
        const g = ctx.createGain();
        o.type = 'sine'; o.frequency.value = freq;
        o.connect(g); g.connect(ctx.destination);
        g.gain.setValueAtTime(0.0001, t0);
        g.gain.exponentialRampToValueAtTime(0.4, t0 + 0.01);
        g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
        o.start(t0); o.stop(t0 + dur + 0.02);
      };
      const t = ctx.currentTime + 0.05;
      beep(t, 980, 0.18);
      beep(t + 0.35, 880, 0.18);
      beep(t + 0.70, 780, 0.18);
      setTimeout(() => ctx.close(), 4000);
    } catch {}
  }

  function connectSSE() {
    const es = new EventSource('/events');
    es.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        appendLog(data);
      } catch (e) {
        console.error('SSE parse error', e);
      }
    };
    es.onerror = () => {
      appendLog({ ts: new Date().toISOString(), kind: 'warn', msg: 'SSE 連線中斷，稍後自動重試' });
    };
  }

  startBtn.addEventListener('click', async () => {
    await fetch('/start', { method: 'POST' });
    await refreshStatus();
  });

  stopBtn.addEventListener('click', async () => {
    await fetch('/stop', { method: 'POST' });
    await refreshStatus();
  });

  // init
  connectSSE();
  refreshStatus();
  setInterval(refreshStatus, 4000);
})();