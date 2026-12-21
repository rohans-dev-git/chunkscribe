const $ = (id) => document.getElementById(id);
let picked = null;      // File object
let uploadedName = null;
let es = null;

const KNOWN_NO_DURATION = ["webm"]; // often lacks duration -> auto .mka
const fmtSize = (b) => b > 1e9 ? (b / 1e9).toFixed(2) + " GB" : (b / 1e6).toFixed(1) + " MB";
const fmtTime = (s) => { s = Math.max(0, s | 0); const h = (s / 3600) | 0, m = ((s % 3600) / 60) | 0; return (h ? h + "h " : "") + (h || m ? m + "m " : "") + (s % 60) + "s"; };
const ext = (n) => (n.split(".").pop() || "").toLowerCase();

function showFlow(name) {
  if (!name) { $("flow").textContent = ""; return; }
  const e = ext(name);
  $("flow").textContent = KNOWN_NO_DURATION.includes(e) || $("remux").checked
    ? `.${e}: duration may be missing → likely .mka conversion first, then txt/srt`
    : `.${e}: direct → txt/srt (auto .mka conversion only if the duration is missing)`;
}

let curXhr = null;
let pickId = 0;

function resetTracks(text) {
  const t = $("track");
  t.innerHTML = `<option value="">${text}</option>`;
  t.disabled = true;
  $("trackInfo").textContent = "";
}

async function pick(f) {
  const myId = ++pickId;
  if (curXhr) { curXhr.abort(); curXhr = null; }
  if (uploadedName && !f) fetch("/api/discard", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ file: uploadedName }) });
  picked = f; uploadedName = null;
  $("fileinfo").textContent = f ? `${f.name} · ${fmtSize(f.size)}` : "";
  $("dropPrompt").hidden = !!f;
  $("fileCard").hidden = !f;
  if (!f) $("file").value = "";
  showFlow(f && f.name);
  resetTracks(f ? "inspecting…" : "select a file first");
  $("go").disabled = true;
  if (!f) return;
  try {
    const name = await upload(f, (p) => { if (myId === pickId) $("trackInfo").textContent = `uploading ${p.toFixed(0)}%`; });
    if (myId !== pickId) return;
    uploadedName = name;
    $("trackInfo").textContent = "inspecting audio tracks…";
    const j = await (await fetch("/api/tracks?file=" + encodeURIComponent(name))).json();
    if (myId !== pickId) return;
    if (j.error) throw new Error(j.error);
    const n = j.tracks.length;
    if (!n) { resetTracks("no audio found"); $("trackInfo").textContent = "No audio track detected in this file."; return; }
    const t = $("track");
    t.innerHTML = j.tracks.map((x) => `<option value="${x.index}">${x.label}</option>`).join("");
    t.value = String(j.default);
    t.disabled = n < 2;
    $("trackInfo").textContent = n === 1 ? "1 audio track detected" : `${n} audio tracks detected — choose one`;
    if (typeof modelsOk === "undefined" || modelsOk) $("go").disabled = false;
  } catch (err) {
    if (myId !== pickId || err.message === "aborted") return;
    resetTracks("inspect failed");
    $("trackInfo").textContent = err.message;
  }
}
let modelsOk = true;
$("removeFile").onclick = () => { if ($("cancel").hidden) pick(null); };

const drop = $("drop");
$("browse").onclick = () => $("file").click();
$("file").onchange = (e) => pick(e.target.files[0]);
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { if (!picked && e.dataTransfer.files[0]) pick(e.dataTransfer.files[0]); });
$("remux").onchange = () => showFlow(picked ? picked.name : "");

function upload(file, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    curXhr = x;
    x.open("POST", "/api/upload?name=" + encodeURIComponent(file.name));
    x.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress((100 * e.loaded) / e.total);
    };
    x.onabort = () => reject(new Error("aborted"));
    x.onload = () => x.status === 200 ? resolve(JSON.parse(x.responseText).file) : reject(new Error("Upload failed"));
    x.onerror = () => reject(new Error("Upload failed"));
    x.send(file);
  });
}

const ORDER = ["upload", "probe", "mka", "transcribe", "assemble", "done"];
const LABEL = { upload: "Upload", probe: "Probe", mka: "Convert to .mka", transcribe: "Transcribe", assemble: "Assemble", done: "Done" };

function renderStages(s, usingUpload) {
  const showMka = s.usesMka || $("remux").checked || (picked && KNOWN_NO_DURATION.includes(ext(picked.name)) && s.stage === "mka");
  const list = ORDER.filter((k) => (k !== "mka" || showMka) && (k !== "upload" || usingUpload));
  const cur = list.indexOf(s.stage);
  $("stages").innerHTML = list.map((k, i) => {
    const c = s.status === "done" || i < cur ? "done" : i === cur ? "active" : "";
    return `<li class="${c}">${LABEL[k]}</li>`;
  }).join("");
}

function render(s, usingUpload) {
  renderStages(s, usingUpload);
  const fill = $("fill");
  const running = s.status === "running";
  fill.className = s.status === "done" ? "ok" : s.status === "error" ? "bad" : (running && !s.total ? "indet" : "");
  if (s.total || !running) fill.style.width = (s.percent || 0) + "%";
  let meta = s.total ? `${s.percent}% · chunk ${s.done}/${s.total}` : "Preparing…";
  if (s.eta) meta += ` · ETA ${s.eta}`;
  meta += ` · elapsed ${fmtTime(s.elapsed)}`;
  $("meta").textContent = meta;
  $("msg").textContent = s.message || "";
  $("log").textContent = (s.log || []).join("\n");
  if (s.status === "done") {
    $("results").innerHTML = s.outputs.map((o) => {
      const name = o.path.split(/[\\/]/).pop();
      return `<a href="/api/download?name=${encodeURIComponent(name)}">Download .${o.fmt}</a>`;
    }).join("");
  }
}

function listen(usingUpload) {
  if (es) es.close();
  es = new EventSource("/api/events");
  es.onmessage = (e) => {
    const s = JSON.parse(e.data);
    if (s.status === "idle") return;
    render(s, usingUpload);
    if (["done", "error", "cancelled"].includes(s.status)) {
      es.close(); $("go").disabled = !picked || !modelsOk; $("cancel").hidden = true;
      if (s.status === "done" && $("delUp").checked) uploadedName = null; // server removed the copy
    }
  };
  es.onerror = () => { /* stream closes at end; ignore */ };
}

$("go").onclick = async () => {
  if (!picked) { alert("Choose a file first."); return; }
  const formats = [...document.querySelectorAll(".fmt:checked")].map((c) => c.value);
  if (!formats.length) { alert("Select at least one output format."); return; }
  $("go").disabled = true; $("status").hidden = false; $("results").innerHTML = ""; $("cancel").hidden = false;
  const usingUpload = true;
  try {
    if (!uploadedName) {
      renderStages({ stage: "upload", status: "running" }, true);
      $("meta").textContent = "Uploading…";
      uploadedName = await upload(picked, (p) => { $("fill").className = ""; $("fill").style.width = p + "%"; $("meta").textContent = `Uploading… ${p.toFixed(0)}%`; });
    }
    const r = await fetch("/api/start", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file: uploadedName, localPath: "",
        profile: $("profile").value, lang: $("lang").value.trim() || "auto-lock",
        formats, audioTrack: $("track").disabled ? "" : $("track").value, forceRemux: $("remux").checked,
        deleteUpload: $("delUp").checked,
        prompt: "", translate: $("translate").checked,
      }),
    });
    if (!r.ok) throw new Error((await r.json()).error || "Start failed");
    listen(usingUpload);
  } catch (err) {
    $("msg").textContent = err.message; $("fill").className = "bad";
    $("go").disabled = false; $("cancel").hidden = true;
  }
};

// Enable only profiles whose model file is installed in models/
fetch("/api/profiles").then((r) => r.json()).then((p) => {
  const sel = $("profile");
  let firstOk = null;
  [...sel.options].forEach((o) => {
    const info = p[o.value];
    const ok = info && info.installed;
    o.disabled = !ok;
    o.textContent = ok ? o.value : `${o.value} (not installed: ${info ? info.file : "?"})`;
    if (ok && !firstOk) firstOk = o.value;
  });
  if (firstOk && sel.selectedOptions[0].disabled) sel.value = firstOk;
  if (!firstOk) { modelsOk = false; $("go").disabled = true; $("msg").textContent = "No Whisper model found in models/"; $("status").hidden = false; }
});

$("cancel").onclick = () => fetch("/api/cancel", { method: "POST" });

$("tracksBtn").onclick = async () => {
  let q;
  if (picked) { $("tracks").hidden = false; $("tracks").textContent = "Uploading to inspect…"; uploadedName = await upload(picked); q = "file=" + encodeURIComponent(uploadedName); }
  else return;
  const r = await fetch("/api/tracks?" + q);
  const j = await r.json();
  $("tracks").hidden = false; $("tracks").textContent = j.text || j.error;
};
