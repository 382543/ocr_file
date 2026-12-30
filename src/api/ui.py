"""Minimal, clean web UI for uploading documents/Excel files and chatting with the Excel Feedback AI."""

EXCEL_AI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Document OCR &amp; Excel Feedback AI</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#38bdf8; --ok:#22c55e; --border:#334155; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .wrap { max-width: 1100px; margin: 0 auto; display: grid; grid-template-columns: 340px 1fr; gap: 20px; }
    @media (max-width: 860px) { .wrap { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    h1 { margin: 0 0 18px; font-size: 22px; }
    h2 { margin: 0 0 12px; font-size: 16px; color: var(--accent); }
    label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; }
    input[type="file"], select, textarea, button { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #0b1220; color: var(--text); padding: 10px; font-size: 14px; }
    button { background: var(--accent); color: #082f49; font-weight: 600; cursor: pointer; border: none; margin-top: 8px; }
    button:hover { filter: brightness(1.08); }
    .muted { color: var(--muted); font-size: 12px; }
    .chat-box { height: 420px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; padding: 14px; background: #0b1220; margin-bottom: 12px; display: flex; flex-direction: column; gap: 12px; }
    .msg { padding: 10px 14px; border-radius: 10px; max-width: 88%; line-height: 1.45; font-size: 14px; }
    .user { align-self: flex-end; background: #1d4ed8; }
    .ai { align-self: flex-start; background: #1e293b; border: 1px solid var(--border); }
    .msg ul { margin: 8px 0 0 18px; padding: 0; }
    .msg li { margin-bottom: 4px; }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .chip { width: auto; padding: 5px 10px; font-size: 12px; margin: 0; background: #334155; color: var(--text); }
    .status { margin-top: 8px; font-size: 12px; color: var(--ok); word-break: break-word; }
    hr { border: none; border-top: 1px solid var(--border); margin: 16px 0; }
  </style>
</head>
<body>
  <div style="max-width:1100px;margin:0 auto;">
    <h1>Document Digitization &amp; Excel Feedback AI</h1>
  </div>
  <div class="wrap">
    <div class="card">
      <h2>1. Digitize Any File (OCR &rarr; Excel)</h2>
      <label for="docFile">Choose a document, image, spreadsheet, or e-book</label>
      <input type="file" id="docFile" />
      <button onclick="uploadDoc()">Extract &amp; Save to Excel + DB</button>
      <div class="status" id="docStatus"></div>
      <hr />
      <h2>2. Store Any Excel / CSV File</h2>
      <label>Upload your .xlsx / .csv workbook directly</label>
      <input type="file" id="xlFile" accept=".xlsx,.xlsm,.csv" />
      <button onclick="uploadExcel()">Store Excel File</button>
      <div class="status" id="xlStatus"></div>
      <hr />
      <label>Active Workbook for AI Q&amp;A</label>
      <select id="fileSelect"></select>
      <div class="muted" id="sheetInfo" style="margin-top:6px;"></div>
    </div>

    <div class="card">
      <h2>3. Ask Any Question About Your Excel File</h2>
      <div class="chips">
        <button class="chip" onclick="quickAsk('Give career path feedback based on the resume data in my Excel file')">Career path feedback</button>
        <button class="chip" onclick="quickAsk('Analyze my rent bills and invoices and give spending feedback')">Bill &amp; expense feedback</button>
        <button class="chip" onclick="quickAsk('Summarize all sheets and important records in this Excel file')">Summarize workbook</button>
      </div>
      <div class="chat-box" id="chatBox"></div>
      <textarea id="question" rows="2" placeholder="Ask about career path, rent bills, invoices, totals, anomalies, or any sheet..."></textarea>
      <button onclick="askAI()">Ask Excel AI</button>
    </div>
  </div>

  <script>
    const history = [];

    async function refreshFiles() {
      const res = await fetch('/excel-ai/files');
      const files = await res.json();
      const sel = document.getElementById('fileSelect');
      sel.innerHTML = '';
      if (!files.length) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'No Excel files yet (upload or digitize a file)';
        sel.appendChild(opt);
        document.getElementById('sheetInfo').textContent = '';
        return;
      }
      files.forEach(f => {
        const opt = document.createElement('option');
        opt.value = f.file_id;
        opt.textContent = `${f.file_name} (${f.sheets.join(', ')})`;
        opt.dataset.meta = JSON.stringify(f);
        sel.appendChild(opt);
      });
      updateMeta();
    }

    function updateMeta() {
      const sel = document.getElementById('fileSelect');
      const opt = sel.options[sel.selectedIndex];
      if (!opt || !opt.dataset.meta) return;
      const meta = JSON.parse(opt.dataset.meta);
      const counts = Object.entries(meta.row_counts).map(([k, v]) => `${k}: ${v} rows`).join(' | ');
      document.getElementById('sheetInfo').textContent = counts;
    }
    document.getElementById('fileSelect').addEventListener('change', updateMeta);

    async function uploadDoc() {
      const input = document.getElementById('docFile');
      if (!input.files.length) return;
      const fd = new FormData();
      fd.append('file', input.files[0]);
      document.getElementById('docStatus').textContent = 'Processing...';
      const res = await fetch('/documents/digitize', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) {
        document.getElementById('docStatus').textContent = data.detail || 'Error';
        return;
      }
      const messages = [`Saved as '${data.classification.doc_type}' (${data.status}).`];
      if (data.error_message) messages.push(data.error_message);
      if (data.exported_files?.some(path => path.toLowerCase().endsWith('.xlsx'))) {
        messages.push('Exported to Excel.');
      }
      document.getElementById('docStatus').textContent = messages.join(' ');
      await refreshFiles();
    }

    async function uploadExcel() {
      const input = document.getElementById('xlFile');
      if (!input.files.length) return;
      const fd = new FormData();
      fd.append('file', input.files[0]);
      const res = await fetch('/excel-ai/upload', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) {
        document.getElementById('xlStatus').textContent = data.detail || 'Error';
        return;
      }
      document.getElementById('xlStatus').textContent = `Stored '${data.file_name}' (${data.sheets.length} sheet(s)).`;
      await refreshFiles();
      document.getElementById('fileSelect').value = data.file_id;
      updateMeta();
    }

    function appendMsg(role, text, points = []) {
      const box = document.getElementById('chatBox');
      const div = document.createElement('div');
      div.className = `msg ${role}`;
      const p = document.createElement('div');
      p.textContent = text;
      div.appendChild(p);
      if (points && points.length) {
        const ul = document.createElement('ul');
        points.forEach(pt => {
          const li = document.createElement('li');
          li.textContent = pt;
          ul.appendChild(li);
        });
        div.appendChild(ul);
      }
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    function quickAsk(text) {
      document.getElementById('question').value = text;
      askAI();
    }

    async function askAI() {
      const qEl = document.getElementById('question');
      const question = qEl.value.trim();
      if (!question) return;
      const fileId = document.getElementById('fileSelect').value || null;
      appendMsg('user', question);
      qEl.value = '';
      const res = await fetch('/excel-ai/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, file_id: fileId, history })
      });
      const data = await res.json();
      if (!res.ok) {
        appendMsg('ai', data.detail || 'Error answering question.');
        return;
      }
      appendMsg('ai', data.answer, data.feedback_points);
      history.push({ role: 'user', content: question }, { role: 'assistant', content: data.answer });
    }

    refreshFiles();
  </script>
</body>
</html>
"""
