() => {
  // Interface Woyofal : états du personnage + synchronisation des lèvres. PROPRIÉTAIRE : Harouna.
  //
  // États (attribut data-state de .fatou-stage, mis par les événements Gradio via window.woyofal.set) :
  //   idle      : respire, cligne des yeux
  //   listening : le client parle -> Fatou se penche, main derrière l'oreille, ondes vers l'oreille
  //   paused    : enregistrement en pause
  //   thinking  : recherche de la réponse -> regard en l'air, bulle de pensée
  //   speaking  : la voix de synthèse joue -> la bouche suit le volume et le timbre en direct
  //
  // Lèvres : HTMLMediaElement.captureStream() copie le son vers un AnalyserNode SANS dévier la
  // sortie du lecteur : si l'analyse échoue, la réponse reste audible et la bouche bouge en
  // mouvement simulé. On n'utilise jamais createMediaElementSource (il peut rendre le lecteur muet).

  // Couleurs de marque toujours en thème clair, même si le système est en mode sombre.
  const url = new URL(window.location.href);
  if (url.searchParams.get("__theme") !== "light") {
    url.searchParams.set("__theme", "light");
    window.location.replace(url.toString());
    return;
  }

  const W = (window.woyofal = window.woyofal || {});
  const CAPTIONS = {
    idle: "Bonjour ! Posez votre question sur votre compteur Woyofal.",
    listening: "Je vous écoute…",
    paused: "En pause. Appuyez sur « Reprendre » pour continuer.",
    thinking: "Je cherche la réponse…",
    speaking: "Je vous réponds.",
  };
  const MOUTH = { cx: 180, cy: 247 };
  const hooked = new WeakSet();
  let ctx = null;
  let analyser = null;
  let timeData = null;
  let freqData = null;
  let source = null;
  let open = 0;
  let width = 1;

  W.state = "idle";
  W.paused = false;
  W.expectingReply = false;
  W.playing = null;

  const stage = () => document.querySelector(".fatou-stage");

  W.set = (state) => {
    W.state = state;
    const s = stage();
    if (s) s.dataset.state = state;
    const caption = document.getElementById("fatou-caption");
    if (caption) caption.textContent = CAPTIONS[state] || "";
    document.body.classList.toggle("wf-recording", state === "listening" || state === "paused");
    if (state === "listening") {
      W.paused = false;
      W.expectingReply = false;
      stopPlayback(); // le client reprend la parole : Fatou se tait
    }
    if (state === "thinking") W.expectingReply = true;
  };

  W.togglePause = () => {
    if (W.state !== "listening" && W.state !== "paused") return;
    W.paused = !W.paused;
    W.set(W.paused ? "paused" : "listening");
    W.paused = W.state === "paused";
  };

  // Fin de la réponse côté serveur : si aucun son ne joue (TTS en panne), retour au repos.
  W.done = () => {
    setTimeout(() => {
      if (!W.playing && W.state === "thinking") W.set("idle");
    }, 1500);
  };

  function stopPlayback() {
    document.querySelectorAll("#reponse-audio audio").forEach((a) => a.pause());
    if (W.playing) W.playing.pause();
  }

  function ensureContext() {
    try {
      if (!ctx) {
        ctx = new (window.AudioContext || window.webkitAudioContext)();
        analyser = ctx.createAnalyser();
        analyser.fftSize = 1024;
        analyser.smoothingTimeConstant = 0.55;
        timeData = new Uint8Array(analyser.fftSize);
        freqData = new Uint8Array(analyser.frequencyBinCount);
      }
      if (ctx.state === "suspended") ctx.resume();
    } catch (e) {
      ctx = null; // pas de Web Audio : mouvement simulé
    }
  }
  // Le navigateur n'autorise le son qu'après un geste de l'utilisateur.
  document.addEventListener("pointerdown", ensureContext, { capture: true });
  document.addEventListener("keydown", ensureContext, { capture: true });

  function isReplyPlayer(a) {
    if (a.closest && a.closest("#reponse-audio")) return true;
    // lecteur hors page (créé par le composant Gradio) : on ne l'anime que si on attend une réponse
    return !a.isConnected && W.expectingReply;
  }

  function connect(a) {
    if (!ctx || typeof a.captureStream !== "function") return;
    try {
      const stream = a.captureStream();
      if (!stream.getAudioTracks().length) return;
      if (source) source.disconnect();
      source = ctx.createMediaStreamSource(stream); // copie : la sortie du lecteur est intacte
      source.connect(analyser);
    } catch (e) {
      source = null;
    }
  }

  function hook(a) {
    if (hooked.has(a)) return;
    hooked.add(a);
    const onStart = () => {
      if (!isReplyPlayer(a)) return;
      W.playing = a;
      ensureContext();
      connect(a);
      W.set("speaking");
    };
    const onStop = () => {
      if (W.playing !== a) return;
      W.playing = null;
      // petite attente : en flux, la phrase suivante enchaîne souvent tout de suite
      setTimeout(() => {
        if (!W.playing && W.state === "speaking") W.set("idle");
      }, 700);
    };
    a.addEventListener("playing", onStart);
    a.addEventListener("pause", onStop);
    a.addEventListener("ended", onStop);
  }

  // Lecteurs créés hors de la page (play() direct) et lecteurs présents dans la page (autoplay).
  const nativePlay = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function (...args) {
    try { hook(this); } catch (e) { /* jamais bloquer la lecture */ }
    return nativePlay.apply(this, args);
  };
  setInterval(() => document.querySelectorAll("audio").forEach(hook), 400);

  // ---- animation des lèvres --------------------------------------------------------
  function level() {
    // volume (0..1) et largeur de bouche : aigus (s, i, é) -> bouche large, graves (o, ou) -> ronde
    if (source && analyser) {
      analyser.getByteTimeDomainData(timeData);
      let sum = 0;
      for (let i = 0; i < timeData.length; i++) {
        const v = (timeData[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / timeData.length);
      analyser.getByteFrequencyData(freqData);
      let low = 0;
      let high = 0;
      for (let i = 2; i < 20; i++) low += freqData[i];
      for (let i = 40; i < 120; i++) high += freqData[i];
      const ratio = high / 80 / (low / 18 + 1);
      return { vol: Math.min(1, Math.max(0, (rms - 0.015) * 7)), wide: 0.85 + Math.min(0.35, ratio * 0.6) };
    }
    const t = performance.now() / 1000; // mouvement simulé, syllabes d'environ 5 par seconde
    const syl = Math.abs(Math.sin(t * 10.5)) * (0.55 + 0.45 * Math.abs(Math.sin(t * 2.3)));
    return { vol: 0.15 + 0.6 * syl, wide: 0.95 + 0.15 * Math.sin(t * 4.1) };
  }

  function mouthPath(o, w) {
    const { cx, cy } = MOUTH;
    const half = 20 * w * (1 - 0.22 * o);
    const top = cy + 7 - o * 13; // bouche fermée : sourire en croissant
    const bottom = cy + 11 + o * 22;
    return `M${(cx - half).toFixed(1)} ${cy} Q${cx} ${top.toFixed(1)} ${(cx + half).toFixed(1)} ${cy} ` +
           `Q${cx} ${bottom.toFixed(1)} ${(cx - half).toFixed(1)} ${cy} Z`;
  }

  function frame() {
    const speaking = W.state === "speaking";
    let target = 0;
    let targetWidth = 1;
    if (speaking) {
      const l = level();
      target = l.vol;
      targetWidth = l.wide;
    }
    open += (target - open) * (target > open ? 0.55 : 0.3); // ouvre vite, ferme plus doucement
    width += (targetWidth - width) * 0.25;
    const d = mouthPath(open, width);
    for (const id of ["fatou-mouth-shape", "fatou-mouth-clip-path", "fatou-lips"]) {
      const el = document.getElementById(id);
      if (el) el.setAttribute("d", d);
    }
    const tongue = document.getElementById("fatou-tongue");
    if (tongue) tongue.setAttribute("cy", (MOUTH.cy + 3 + open * 9).toFixed(1));
    const brows = document.getElementById("fatou-brows");
    if (brows) brows.style.transform = speaking ? `translateY(${(-open * 4).toFixed(1)}px)` : "";
    const s = stage();
    if (s) s.style.setProperty("--level", open.toFixed(3));
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  // L'état initial s'applique dès que la scène est dans la page.
  const ready = setInterval(() => {
    if (stage()) {
      W.set(W.state);
      clearInterval(ready);
    }
  }, 100);
}
