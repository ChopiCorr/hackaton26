import React, { useRef, useState } from "react";
import {
  Upload,
  FileJson,
  Activity,
  FolderOpen,
  ChevronRight,
} from "lucide-react";
import sample from "../../docs/examples/minimal.bms.json?raw";
import { openLog } from "./log";

export function ImportLog({ onOpen, cancel }) {
  const input = useRef(null),
    pending = useRef(false);
  const [busy, setBusy] = useState(""),
    [error, setError] = useState(""),
    [drag, setDrag] = useState(false);
  async function load(file) {
    if (!file || pending.current) return;
    pending.current = true;
    setBusy(file.name);
    setError("");
    try {
      onOpen(await openLog(file));
    } catch (e) {
      setError(e.message);
    } finally {
      pending.current = false;
      setBusy("");
    }
  }
  return (
    <div className="intake">
      <header className="top">
        <div className="brand">
          <div className="brand-icon">
            <Activity size={23} />
          </div>
          IonTrace <span>/</span>
          <small>Battery Forensics</small>
        </div>
      </header>
      <main className="import-main">
        <div className="crumb">
          <FolderOpen size={15} /> Workspace <ChevronRight size={13} /> Import
        </div>
        <section className="import-card">
          <div className="import-header">
            <div className="eyebrow">
              <FileJson size={16} /> BATTERY FORENSICS
            </div>
            <h1>Open a measurement log</h1>
            <p>
              Inspect drives, compare battery readings and review the evidence
              behind a diagnosis.
            </p>
          </div>
          <div
            className={"dropzone" + (drag ? " drag" : "")}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              if (e.dataTransfer.files.length === 1)
                load(e.dataTransfer.files[0]);
              else setError("Drop one log at a time.");
            }}
          >
            <Upload size={32} />
            <h2>Drop your JSON log here</h2>
            <p>BMS export or BMW i3 measurement rows · up to 200 MB</p>
            <button
              className="primary"
              disabled={!!busy}
              onClick={() => input.current.click()}
            >
              Choose file
            </button>
            <input
              ref={input}
              type="file"
              accept=".json,application/json"
              hidden
              onChange={(e) => {
                load(e.target.files[0]);
                e.target.value = "";
              }}
            />
          </div>
          {busy && <p role="status">Opening {busy}…</p>}
          {error && (
            <p role="alert" className="import-error">
              {error}
            </p>
          )}
          <div className="import-links">
            <button
              disabled={!!busy}
              onClick={() =>
                load(
                  new File([sample], "minimal.bms.json", {
                    type: "application/json",
                  }),
                )
              }
            >
              <FileJson size={16} /> Open example log
            </button>
            {cancel && (
              <button disabled={!!busy} onClick={cancel}>
                Back to current log
              </button>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
