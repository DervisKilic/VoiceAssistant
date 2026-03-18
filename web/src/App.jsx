import React, {
  startTransition,
  useDeferredValue,
  useEffect,
  useRef,
  useState,
} from "react";

const initialSession = {
  wakeWord: "hej bamse",
  mode: "idle",
  status: "idle",
  listeningEnabled: false,
  messages: [],
  ttsModel: "",
  ttsModels: [],
  llmRouterEnabled: false,
  llmIntentModel: "",
  llmFallbackModel: "",
  llmConfidenceThreshold: 0.75,
  llmBaseUrl: "",
};

const LOOPBACK_INPUT_HINTS = [
  "blackhole",
  "loopback",
  "soundflower",
  "stereo mix",
  "monitor of",
  "what u hear",
  "vb-audio",
];

function App() {
  const audioContextRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const sourceNodeRef = useRef(null);
  const processorRef = useRef(null);
  const audioChunksRef = useRef([]);
  const flushTimerRef = useRef(null);
  const uploadingAudioRef = useRef(false);
  const sessionRef = useRef(initialSession);

  const [session, setSession] = useState(initialSession);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [micSupported, setMicSupported] = useState(false);
  const [micState, setMicState] = useState("idle");
  const [micTranscript, setMicTranscript] = useState("");
  const [error, setError] = useState("");
  const deferredMessages = useDeferredValue(session.messages);
  const displayedMessages = [...deferredMessages].reverse();

  useEffect(() => {
    void fetchSession();
  }, []);

  useEffect(() => {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const canRecord =
      Boolean(navigator.mediaDevices?.getUserMedia) && Boolean(AudioContextClass);
    setMicSupported(canRecord);

    return () => {
      clearListeningTimer();
      void teardownRecorder();
    };
  }, []);

  async function fetchSession() {
    try {
      const response = await fetch("/api/session");
      if (!response.ok) {
        throw new Error("Kunde inte läsa sessionsdata.");
      }
      const payload = await response.json();
      applySession(payload);
    } catch (fetchError) {
      setError(fetchError.message);
    }
  }

  function applySession(payload) {
    const nextSession = {
      wakeWord: payload.wakeWord,
      mode: payload.mode,
      status: payload.status,
      listeningEnabled: Boolean(payload.listeningEnabled),
      messages: payload.messages || [],
      ttsModel: payload.ttsModel || "",
      ttsModels: payload.ttsModels || [],
      llmRouterEnabled: Boolean(payload.llmRouterEnabled),
      llmIntentModel: payload.llmIntentModel || "",
      llmFallbackModel: payload.llmFallbackModel || "",
      llmConfidenceThreshold:
        typeof payload.llmConfidenceThreshold === "number"
          ? payload.llmConfidenceThreshold
          : initialSession.llmConfidenceThreshold,
      llmBaseUrl: payload.llmBaseUrl || "",
    };

    sessionRef.current = nextSession;
    startTransition(() => {
      setSession(nextSession);
    });
  }

  async function submitInput(text, kind = "command", source = "text") {
    const cleaned = text.trim();
    if (!cleaned) {
      return;
    }

    setBusy(true);
    setError("");

    try {
      const response = await fetch("/api/session/input", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text: cleaned, kind, source }),
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Kunde inte skicka kommandot.");
      }

      applySession(payload);
      setDraft("");
      setMicTranscript("");
    } catch (submitError) {
      setError(submitError.message);
    } finally {
      setBusy(false);
    }
  }

  async function setListeningEnabled(enabled) {
    const response = await fetch("/api/session/listening", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ enabled }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Kunde inte ändra lyssningsläget.");
    }

    applySession(payload);
  }

  async function handleReset() {
    setBusy(true);
    setError("");

    clearListeningTimer();
    await teardownRecorder();
    setMicState("idle");
    setMicTranscript("");

    try {
      const response = await fetch("/api/session/reset", { method: "POST" });
      if (!response.ok) {
        throw new Error("Kunde inte återställa sessionen.");
      }
      const payload = await response.json();
      applySession(payload);
      setDraft("");
    } catch (resetError) {
      setError(resetError.message);
    } finally {
      setBusy(false);
    }
  }

  async function updateTtsModel(modelId) {
    const selected = modelId.trim();
    if (!selected || selected === sessionRef.current.ttsModel) {
      return;
    }

    setBusy(true);
    setError("");

    try {
      const response = await fetch("/api/session/tts-model", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ model: selected }),
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Kunde inte byta TTS-modell.");
      }

      applySession(payload);
    } catch (modelError) {
      setError(modelError.message);
    } finally {
      setBusy(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    void submitInput(draft, "command", "text");
  }

  function clearListeningTimer() {
    if (flushTimerRef.current) {
      window.clearInterval(flushTimerRef.current);
      flushTimerRef.current = null;
    }
  }

  async function teardownRecorder() {
    try {
      processorRef.current?.disconnect();
    } catch {}
    try {
      sourceNodeRef.current?.disconnect();
    } catch {}

    if (mediaStreamRef.current) {
      for (const track of mediaStreamRef.current.getTracks()) {
        track.stop();
      }
    }

    if (audioContextRef.current) {
      try {
        await audioContextRef.current.close();
      } catch {}
    }

    processorRef.current = null;
    sourceNodeRef.current = null;
    mediaStreamRef.current = null;
    audioContextRef.current = null;
    audioChunksRef.current = [];
  }

  function encodeWav(audioBuffer, sampleRate) {
    const frameCount = audioBuffer.length;
    const buffer = new ArrayBuffer(44 + frameCount * 2);
    const view = new DataView(buffer);

    function writeString(offset, value) {
      for (let index = 0; index < value.length; index += 1) {
        view.setUint8(offset + index, value.charCodeAt(index));
      }
    }

    writeString(0, "RIFF");
    view.setUint32(4, 36 + frameCount * 2, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, "data");
    view.setUint32(40, frameCount * 2, true);

    let offset = 44;
    for (let index = 0; index < frameCount; index += 1) {
      const sample = Math.max(-1, Math.min(1, audioBuffer[index]));
      view.setInt16(
        offset,
        sample < 0 ? Math.round(sample * 0x8000) : Math.round(sample * 0x7fff),
        true,
      );
      offset += 2;
    }

    return new Blob([buffer], { type: "audio/wav" });
  }

  async function flushAudioChunk(force = false) {
    if (!audioContextRef.current || uploadingAudioRef.current) {
      return;
    }

    const sampleRate = audioContextRef.current.sampleRate;
    const totalLength = audioChunksRef.current.reduce((sum, chunk) => sum + chunk.length, 0);
    if (totalLength === 0) {
      return;
    }
    if (!force && totalLength < sampleRate * 1.5) {
      return;
    }

    const combined = new Float32Array(totalLength);
    let offset = 0;
    for (const chunk of audioChunksRef.current) {
      combined.set(chunk, offset);
      offset += chunk.length;
    }
    audioChunksRef.current = [];

    uploadingAudioRef.current = true;
    try {
      const wavBlob = encodeWav(combined, sampleRate);
      const response = await fetch("/api/session/audio-chunk", {
        method: "POST",
        headers: {
          "Content-Type": "audio/wav",
        },
        body: wavBlob,
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Kunde inte skicka ljudchunk.");
      }

      if (payload.transcript) {
        setMicTranscript(`Hörde: ${payload.transcript}`);
      } else if (sessionRef.current.mode === "command") {
        setMicTranscript("Väntar på kommando efter wake word...");
      } else {
        setMicTranscript(`Lyssnar efter "${sessionRef.current.wakeWord}"...`);
      }

      applySession(payload);
    } catch (flushError) {
      setError(flushError.message);
    } finally {
      uploadingAudioRef.current = false;
    }
  }

  async function startListening() {
    if (!micSupported) {
      setError("Den här webbläsaren stödjer inte mikrofoninspelning här.");
      return;
    }

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
      setError("AudioContext saknas i webbläsaren.");
      return;
    }

    setBusy(true);
    setError("");

    try {
      await setListeningEnabled(true);

      const buildAudioConstraints = (deviceId) => ({
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
      });

      const looksLikeLoopback = (label) => {
        const normalized = (label || "").toLowerCase();
        return LOOPBACK_INPUT_HINTS.some((hint) => normalized.includes(hint));
      };

      let stream = await navigator.mediaDevices.getUserMedia({
        audio: buildAudioConstraints(),
      });
      const initialTrack = stream.getAudioTracks()[0];

      if (initialTrack && looksLikeLoopback(initialTrack.label)) {
        const allDevices = await navigator.mediaDevices.enumerateDevices();
        const fallbackInput = allDevices.find(
          (device) =>
            device.kind === "audioinput" &&
            !looksLikeLoopback(device.label) &&
            device.deviceId !== initialTrack.getSettings()?.deviceId,
        );
        if (fallbackInput) {
          const saferStream = await navigator.mediaDevices.getUserMedia({
            audio: buildAudioConstraints(fallbackInput.deviceId),
          });
          for (const track of stream.getTracks()) {
            track.stop();
          }
          stream = saferStream;
        }
      }

      const audioContext = new AudioContextClass();
      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(4096, 1, 1);

      audioChunksRef.current = [];
      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        audioChunksRef.current.push(new Float32Array(input));
        event.outputBuffer.getChannelData(0).fill(0);
      };

      source.connect(processor);
      processor.connect(audioContext.destination);

      mediaStreamRef.current = stream;
      audioContextRef.current = audioContext;
      sourceNodeRef.current = source;
      processorRef.current = processor;

      clearListeningTimer();
      flushTimerRef.current = window.setInterval(() => {
        void flushAudioChunk(false);
      }, 2200);

      setMicState("listening");
      setMicTranscript(`Lyssnar efter "${sessionRef.current.wakeWord}"...`);
    } catch (startError) {
      setError(
        startError?.name === "NotAllowedError"
          ? "Mikrofonåtkomst nekades i webbläsaren."
          : startError.message || "Kunde inte starta lyssningsläget.",
      );
      clearListeningTimer();
      await teardownRecorder();
      setMicState("idle");
      try {
        await setListeningEnabled(false);
      } catch {}
    } finally {
      setBusy(false);
    }
  }

  async function stopListening(syncBackend = true) {
    setBusy(true);
    clearListeningTimer();
    await teardownRecorder();
    setMicState("idle");
    setMicTranscript("Lyssning stoppad.");

    if (syncBackend) {
      try {
        await setListeningEnabled(false);
      } catch (stopError) {
        setError(stopError.message);
      }
    }

    setBusy(false);
  }

  function handleMicToggle() {
    if (session.listeningEnabled || micState === "listening") {
      void stopListening(true);
      return;
    }

    if (micState === "processing") {
      return;
    }

    void startListening();
  }

  const statusLabel = session.listeningEnabled
    ? session.mode === "command"
      ? "Väntar på kommando"
      : "Lyssnar efter wake word"
    : session.status === "thinking"
      ? "Tänker"
      : session.status === "error"
        ? "Fel"
        : "Redo";

  return (
    <div className="app-shell">
      <div className="backdrop backdrop-one" />
      <div className="backdrop backdrop-two" />
      <main className="app-frame">
        <section className="hero panel">
          <div className="hero-header">
            <div>
              <p className="eyebrow">Voice Control Panel</p>
              <h1>Voice</h1>
            </div>
            <p className="hero-caption">Lyssningsläge kan slås av och på direkt i UI:t.</p>
          </div>

          <div className="hero-grid">
            <div className="composer-card">
              <form className="composer" onSubmit={handleSubmit}>
                <label className="label" htmlFor="voice-command">
                  Kommando
                </label>
                <textarea
                  id="voice-command"
                  value={draft}
                  onChange={(event) => setDraft(event.target.value)}
                  placeholder="Exempel: Hur blir vädret i Göteborg imorgon?"
                  rows={4}
                  disabled={busy}
                />
                <div className="composer-actions">
                  <button className="primary" type="submit" disabled={busy || !draft.trim()}>
                    Skicka kommando
                  </button>
                  <button
                    className={`mic-button ${session.listeningEnabled ? "active" : ""}`}
                    type="button"
                    onClick={handleMicToggle}
                    disabled={busy}
                  >
                    {session.listeningEnabled ? "Stoppa lyssning" : "Starta lyssning"}
                  </button>
                </div>
              </form>

              <div className="mic-readout">
                <span className="readout-label">Mikrofon</span>
                <strong>
                  {micSupported
                    ? session.listeningEnabled
                      ? session.mode === "command"
                        ? "Wake word träffat, väntar på kommando"
                        : "Lyssnar kontinuerligt efter wake word"
                      : "Lyssningsläge är avstängt"
                    : "Mikrofonuppladdning stöds inte här"}
                </strong>
                <p>{micTranscript || "Ingen pågående lyssning."}</p>
              </div>
            </div>

            <aside className="status-stack">
              <div className="status-card panel inset">
                <span className="status-pill">{statusLabel}</span>
                <dl>
                  <div>
                    <dt>Väckningsord</dt>
                    <dd>{session.wakeWord}</dd>
                  </div>
                  <div>
                    <dt>Lyssningsläge</dt>
                    <dd>{session.listeningEnabled ? "Aktivt" : "Av"}</dd>
                  </div>
                  <div>
                    <dt>LLM-router</dt>
                    <dd>{session.llmRouterEnabled ? "På" : "Av"}</dd>
                  </div>
                  <div>
                    <dt>Intentmodell</dt>
                    <dd className="status-mono">{session.llmIntentModel || "-"}</dd>
                  </div>
                  <div>
                    <dt>Fallbackmodell</dt>
                    <dd className="status-mono">{session.llmFallbackModel || "-"}</dd>
                  </div>
                  <div>
                    <dt>Intent-tröskel</dt>
                    <dd>{session.llmConfidenceThreshold.toFixed(2)}</dd>
                  </div>
                  <div>
                    <dt>Ollama</dt>
                    <dd className="status-mono">{session.llmBaseUrl || "-"}</dd>
                  </div>
                </dl>
                <div className="tts-control">
                  <label className="label" htmlFor="tts-model-select">
                    TTS-modell
                  </label>
                  <select
                    id="tts-model-select"
                    value={session.ttsModel}
                    onChange={(event) => {
                      void updateTtsModel(event.target.value);
                    }}
                    disabled={busy || session.ttsModels.length === 0}
                  >
                    {session.ttsModels.length === 0 ? (
                      <option value="">Inga ONNX-modeller hittades</option>
                    ) : (
                      session.ttsModels.map((model) => (
                        <option key={model.id} value={model.id}>
                          {model.name}
                        </option>
                      ))
                    )}
                  </select>
                </div>
              </div>

              <div className="quick-actions panel inset">
                <button className="ghost" type="button" onClick={handleReset} disabled={busy}>
                  Återställ session
                </button>
              </div>
            </aside>
          </div>

          {error ? <p className="error-banner">{error}</p> : null}
        </section>

        <section className="history panel">
          <div className="history-header">
            <div>
              <p className="eyebrow">Aktivitet</p>
              <h2>Senaste händelser</h2>
            </div>
            <p className="history-caption">
              Wake word och kommandon loggas här när lyssningsläget fångar upp dem.
            </p>
          </div>

          <div className="message-list" role="log" aria-live="polite">
            {displayedMessages.length === 0 ? (
              <div className="empty-state">
                <p>Inga kommandon ännu.</p>
              </div>
            ) : (
              displayedMessages.map((message, index) => (
                <article
                  className={`message message-${message.role}`}
                  key={`${message.role}-${message.kind}-${index}`}
                >
                  <span className="message-role">
                    {message.role === "assistant"
                      ? "Assistant"
                      : message.role === "user"
                        ? "Du"
                        : "System"}
                  </span>
                  <p>{message.text}</p>
                </article>
              ))
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
