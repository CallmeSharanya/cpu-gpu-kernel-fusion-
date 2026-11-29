import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>CPU-GPU Kernel Fusion — Performance Dashboard</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    h1 { margin-top: 0; font-size: 1.5rem; }
    .meta { color: #94a3b8; font-size: 0.9rem; margin-bottom: 20px; }
    table { width: 100%; border-collapse: collapse; margin-bottom: 24px; background: #1e293b; border-radius: 8px; overflow: hidden; }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #334155; font-size: 0.9rem; }
    th { background: #0f172a; color: #93c5fd; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
    .card { background: #1e293b; padding: 14px; border-radius: 8px; border: 1px solid #334155; }
    .card img { width: 100%; height: auto; border-radius: 4px; display: block; }
  </style>
</head>
<body>
  <h1>Adaptive CPU–GPU Placement &amp; Kernel Fusion Dashboard</h1>
  <div class="meta" id="meta">Loading CSV telemetry...</div>
  <table>
    <thead>
      <tr>
        <th>Method</th><th>Median (ms)</th><th>IQR (ms)</th><th>p95 (ms)</th>
        <th>p99 (ms)</th><th>Miss %</th><th>FPS</th><th>Sched (µs)</th>
      </tr>
    </thead>
    <tbody id="tbody"></tbody>
  </table>
  <div class="grid">
    <div class="card"><h3>Latency Comparison</h3><img src="/assets/latency_comparison.png" alt="Latency Comparison" /></div>
    <div class="card"><h3>Deadline Miss Rate</h3><img src="/assets/deadline_miss_rate.png" alt="Deadline Miss Rate" /></div>
    <div class="card"><h3>Frame Trace &amp; Adaptation</h3><img src="/assets/frame_trace.png" alt="Frame Trace" /></div>
  </div>
  <script>
    async function refresh() {
      const res = await fetch('/api/metrics');
      const data = await res.json();
      document.getElementById('meta').textContent =
        `Source: ${data.csv_name} | Total rows: ${data.total_rows} | Deadline: ${data.deadline_ms} ms`;
      const tbody = document.getElementById('tbody');
      tbody.innerHTML = '';
      for (const r of data.summary) {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td><strong>${r.method}</strong></td>
          <td>${r.median_ms}</td>
          <td>${r.iqr_ms}</td>
          <td>${r.p95_ms}</td>
          <td>${r.p99_ms}</td>
          <td>${r.miss_pct}%</td>
          <td>${r.fps}</td>
          <td>${r.sched_us}</td>`;
        tbody.appendChild(tr);
      }
    }
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>
"""


def build_payload(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    summary = []
    for method, grp in df.groupby("method", sort=False):
        lat = grp["total_latency_ms"].to_numpy(dtype=float)
        q25, med, q75 = [float(x) for x in pd.Series(lat).quantile([0.25, 0.50, 0.75])]
        p95, p99 = [float(x) for x in pd.Series(lat).quantile([0.95, 0.99])]
        mean_lat = float(lat.mean())
        summary.append({
            "method": method,
            "median_ms": round(med, 3),
            "iqr_ms": round(q75 - q25, 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
            "miss_pct": round(float((1.0 - grp["deadline_met"].mean()) * 100.0), 2),
            "fps": round(1000.0 / mean_lat if mean_lat > 0 else 0.0, 1),
            "sched_us": round(float(grp["scheduler_overhead_us"].median()), 1),
        })
    return {
        "csv_name": csv_path.name,
        "total_rows": int(len(df)),
        "deadline_ms": float(df["deadline_ms"].iloc[0]),
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description="Serve live performance dashboard & JSON API.")
    parser.add_argument("--csv", required=True, help="Path to metrics_*.csv")
    parser.add_argument("--plots-dir", default="plots/output", help="Directory containing PNG charts")
    parser.add_argument("--port", type=int, default=8050, help="Port to listen on (default 8050)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    csv_path = Path(args.csv)
    plots_dir = repo_root / args.plots_dir

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                body = HTML_TEMPLATE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/metrics":
                body = json.dumps(build_payload(csv_path)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path.startswith("/assets/"):
                fname = Path(path).name
                img_path = plots_dir / fname
                if img_path.exists() and img_path.suffix == ".png":
                    data = img_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Dashboard running at http://127.0.0.1:{args.port}")
    print(f"JSON API endpoint:   http://127.0.0.1:{args.port}/api/metrics")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()