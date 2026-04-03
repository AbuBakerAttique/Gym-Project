import { useEffect, useState } from "react";
import "./App.css";

async function postJson(url) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  return r.json();
}

async function setExercise(ex) {
  await fetch("/api/exercise", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ exercise: ex }),
  });
}

export default function App() {
  const [stats, setStats] = useState({
    running: false,
    total_reps: 0,
    set_number: 1,
    reps_in_set: 0,
    reps_per_set: 10,
    exercise: "Bicep curl",
    form_accuracy: 100,
    form_frames: 0,
    warnings: [],
    form_ok: true,
  });
  const [exercise, setExerciseChoice] = useState("curl");
  const [apiOk, setApiOk] = useState(false);

  useEffect(() => {
    const id = setInterval(async () => {
      try {
        const r = await fetch("/api/stats");
        if (r.ok) {
          setStats(await r.json());
          setApiOk(true);
        } else {
          setApiOk(false);
        }
      } catch {
        setApiOk(false);
      }
    }, 400);
    return () => clearInterval(id);
  }, []);

  const onExerciseChange = async (e) => {
    const v = e.target.value;
    setExerciseChoice(v);
    await setExercise(v);
  };

  const repProgress = stats.reps_per_set > 0 ? Math.min(100, (stats.reps_in_set / stats.reps_per_set) * 100) : 0;
  const formPct = Math.max(0, Math.min(100, Number(stats.form_accuracy) || 0));

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <div className="brand-text">
            <span className="brand-title">AI Gym Tracker</span>
            <span className="brand-tagline">Pose-guided reps &amp; form feedback</span>
          </div>
        </div>
        <div className={`conn-pill ${apiOk ? "conn-pill--live" : "conn-pill--off"}`}>
          <span className="conn-dot" aria-hidden="true" />
          {apiOk ? "Backend connected" : "Waiting for server"}
        </div>
      </header>

      <p className="hint">
        Run <code>python app.py</code> then open this page — live video streams from your camera.
      </p>

      <main className="dashboard">
        <section className="stream-panel" aria-label="Live camera">
          <div className="stream-card">
            <div className="stream-toolbar">
              <span className="stream-label">Live pose</span>
              <span className={`live-badge ${stats.running ? "live-badge--on" : ""}`}>
                {stats.running ? "Recording" : "Idle"}
              </span>
            </div>
            <div className="stream-frame">
              <img src="/video_feed" alt="Live pose stream from camera" width={640} height={480} />
            </div>
          </div>
        </section>

        <aside className="side-panel">
          <div className="card">
            <h2 className="card-title">
              <span className={`status-led ${stats.running ? "status-led--on" : ""}`} aria-hidden="true" />
              Session
            </h2>
            <div className="btn-row">
              <button type="button" className="btn btn-primary" onClick={() => postJson("/api/start")}>
                Start workout
              </button>
              <button type="button" className="btn btn-danger" onClick={() => postJson("/api/stop")}>
                Stop
              </button>
            </div>
            <label className="field-label" htmlFor="ex">
              Exercise
            </label>
            <select id="ex" className="select" value={exercise} onChange={onExerciseChange}>
              <option value="curl">Bicep curl</option>
              <option value="squat">Squat</option>
              <option value="pushup">Push-up</option>
            </select>
          </div>

          <div className="card">
            <h2 className="card-title">Overview</h2>
            <div className="kpi-grid">
              <div className="kpi">
                <span className="kpi-label">Exercise</span>
                <span className="kpi-value kpi-value--sm">{stats.exercise}</span>
              </div>
              <div className="kpi">
                <span className="kpi-label">Total reps</span>
                <span className="kpi-value">{stats.total_reps}</span>
              </div>
              <div className="kpi kpi--wide">
                <span className="kpi-label">Set progress</span>
                <span className="kpi-sub">
                  Set {stats.set_number} · {stats.reps_in_set} / {stats.reps_per_set} reps
                </span>
                <div className="progress-track" role="progressbar" aria-valuenow={repProgress} aria-valuemin={0} aria-valuemax={100}>
                  <div className="progress-fill" style={{ width: `${repProgress}%` }} />
                </div>
              </div>
              <div className="kpi kpi--wide">
                <span className="kpi-label">Form accuracy</span>
                <span className="kpi-sub">{formPct}% · {stats.form_frames} frames scored</span>
                <div className="progress-track progress-track--accent" role="progressbar" aria-valuenow={formPct} aria-valuemin={0} aria-valuemax={100}>
                  <div className="progress-fill progress-fill--accent" style={{ width: `${formPct}%` }} />
                </div>
              </div>
            </div>
          </div>

          <div className="card card--flush">
            <h2 className="card-title card-title--pad">Form feedback</h2>
            <div className="alerts">
              {stats.warnings && stats.warnings.length > 0 ? (
                stats.warnings.map((w, i) => (
                  <div key={`${i}-${w}`} className="alert alert--warn">
                    {w}
                  </div>
                ))
              ) : stats.running ? (
                <div className="alert alert--ok">No active form warnings — keep it up.</div>
              ) : (
                <div className="alert alert--muted">Start a workout to see live coaching tips.</div>
              )}
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}
