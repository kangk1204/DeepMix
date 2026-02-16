from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def _coerce_list(x: Any) -> list[Any]:
    if isinstance(x, list):
        return x
    return []


def _metrics_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = report.get("metrics", {})
    if not isinstance(metrics, dict):
        return []
    rows: list[dict[str, Any]] = []
    for model, rec in metrics.items():
        if not isinstance(rec, dict):
            continue
        mse = rec.get("mse_test")
        if mse is None:
            continue
        rows.append(
            {
                "model": str(model),
                "mse_test": _safe_float(mse),
                "train_time_sec": _safe_float(rec.get("train_time_sec"), default=0.0),
            }
        )
    rows = [r for r in rows if r["mse_test"] == r["mse_test"]]
    rows.sort(key=lambda r: r["mse_test"])
    return rows


def _top_exposure_rows(report: dict[str, Any], *, max_rows: int = 20) -> list[dict[str, Any]]:
    rows = _coerce_list(report.get("weights", {}).get("rows"))
    out: list[dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        share = r.get("deepmix_shap_absnorm")
        if share is None:
            share = r.get("deepmix_absnorm")
        out.append(
            {
                "exposure": str(r.get("exposure", "")),
                "share_pct": 100.0 * _safe_float(share, default=0.0),
                "deepmix_grad_mean": _safe_float(r.get("deepmix_grad_mean"), default=0.0),
                "qgcomp_beta": _safe_float(r.get("qgcomp_beta"), default=0.0),
                "wqs_weight": _safe_float(r.get("wqs_weight"), default=0.0),
                "deepmix_perm_delta_mse": _safe_float(r.get("deepmix_perm_delta_mse"), default=0.0),
                "deepmix_perm_pvalue": _safe_float(r.get("deepmix_perm_pvalue"), default=float("nan")),
                "deepmix_selected_perm_bh": bool(r.get("deepmix_selected_perm_bh", False)),
            }
        )
    out.sort(key=lambda r: -r["share_pct"])
    return out[: max(1, int(max_rows))]


def _top_pair_rows(report: dict[str, Any], *, max_rows: int = 20) -> list[dict[str, Any]]:
    rows = _coerce_list(report.get("interactions", {}).get("top_attention_pairs"))
    out: list[dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        pair = _coerce_list(r.get("pair"))
        if len(pair) != 2:
            continue
        out.append(
            {
                "pair": [str(pair[0]), str(pair[1])],
                "label": f"{pair[0]} x {pair[1]}",
                "weight": _safe_float(r.get("weight"), default=0.0),
                "share_pct": _safe_float(r.get("share_pct"), default=0.0),
            }
        )
    out.sort(key=lambda r: -abs(r["weight"]))
    return out[: max(1, int(max_rows))]


def summarize_for_beginner(report: dict[str, Any]) -> dict[str, Any]:
    metric_rows = _metrics_rows(report)
    top_expo = _top_exposure_rows(report, max_rows=1)
    top_pair = _top_pair_rows(report, max_rows=1)
    mix = report.get("mixture", {})
    causal = report.get("causal_shift", {})

    deepmix_mse = float("nan")
    best_baseline_mse = float("nan")
    best_baseline_name = "n/a"
    if metric_rows:
        deepmix = [r for r in metric_rows if r["model"] == "deepmix"]
        if deepmix:
            deepmix_mse = deepmix[0]["mse_test"]
        baseline_rows = [r for r in metric_rows if r["model"] != "deepmix"]
        if baseline_rows:
            best = min(baseline_rows, key=lambda r: r["mse_test"])
            best_baseline_mse = best["mse_test"]
            best_baseline_name = str(best["model"])

    improvement_pct = float("nan")
    if (
        deepmix_mse == deepmix_mse
        and best_baseline_mse == best_baseline_mse
        and best_baseline_mse > 0.0
    ):
        improvement_pct = 100.0 * (best_baseline_mse - deepmix_mse) / best_baseline_mse

    return {
        "deepmix_mse": deepmix_mse,
        "best_baseline_mse": best_baseline_mse,
        "best_baseline_name": best_baseline_name,
        "improvement_pct_vs_best_baseline": improvement_pct,
        "top_exposure": (top_expo[0] if top_expo else None),
        "top_pair": (top_pair[0] if top_pair else None),
        "deepmix_psi_grad_sum": _safe_float(mix.get("deepmix_psi_grad_sum")),
        "deepmix_psi_delta1": _safe_float(mix.get("deepmix_psi_delta1")),
        "causal_dr_effect": _safe_float(causal.get("dr_effect")),
        "causal_dr_effect_ci95": causal.get("dr_effect_ci95"),
    }


def build_interactive_report_html(
    *,
    report: dict[str, Any],
    title: str = "DeepMix Interactive Report",
) -> str:
    metrics = _metrics_rows(report)
    top_exposures = _top_exposure_rows(report, max_rows=30)
    top_pairs = _top_pair_rows(report, max_rows=30)
    summary = summarize_for_beginner(report)
    dose_curves = _coerce_list(report.get("dose_response", {}).get("curves"))
    fairness = report.get("fairness", {}) if isinstance(report.get("fairness", {}), dict) else {}
    payload = {
        "title": str(title),
        "summary": summary,
        "metrics": metrics,
        "top_exposures": top_exposures,
        "top_pairs": top_pairs,
        "dose_curves": dose_curves,
        "fairness": fairness,
        "causal_shift": report.get("causal_shift", {}),
        "mixture": report.get("mixture", {}),
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    title_esc = str(title)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title_esc}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #f3f7f9;
      --card: #ffffff;
      --ink: #0f2230;
      --sub: #4b6472;
      --line: #d3e0e8;
      --accent: #0e7c86;
      --accent2: #ff8f3f;
      --ok: #1f9d57;
      --warn: #c97a00;
    }}
    html, body {{
      margin: 0;
      padding: 0;
      background: linear-gradient(180deg, #eef4f8 0%, #f9fbfc 100%);
      color: var(--ink);
      font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", sans-serif;
    }}
    .page {{
      max-width: 1240px;
      margin: 0 auto;
      padding: 20px 16px 56px;
    }}
    .hero {{
      background: linear-gradient(120deg, #0e7c86 0%, #145e83 55%, #1f3f68 100%);
      color: #f7fbfd;
      border-radius: 16px;
      padding: 20px 24px;
      box-shadow: 0 12px 26px rgba(17, 49, 78, 0.2);
      margin-bottom: 16px;
    }}
    .hero h1 {{
      margin: 0 0 6px;
      font-size: 1.5rem;
      letter-spacing: 0.2px;
    }}
    .hero p {{
      margin: 0;
      opacity: 0.95;
      line-height: 1.45;
    }}
    .grid {{
      display: grid;
      gap: 14px;
    }}
    .grid.cards {{
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      margin-bottom: 14px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 14px 14px 12px;
      box-shadow: 0 4px 10px rgba(30, 58, 86, 0.06);
    }}
    .kpi-label {{
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--sub);
      text-transform: uppercase;
      letter-spacing: 0.5px;
      margin-bottom: 8px;
    }}
    .kpi-value {{
      font-size: 1.25rem;
      font-weight: 700;
      margin-bottom: 4px;
    }}
    .kpi-note {{
      font-size: 0.86rem;
      color: var(--sub);
      line-height: 1.35;
    }}
    .section {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 12px;
      box-shadow: 0 4px 10px rgba(30, 58, 86, 0.06);
    }}
    .section h2 {{
      margin: 4px 4px 10px;
      font-size: 1.05rem;
      color: #133145;
      letter-spacing: 0.2px;
    }}
    .row2 {{
      display: grid;
      gap: 14px;
      grid-template-columns: 1fr;
      margin-bottom: 14px;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 2px 4px 8px;
      align-items: center;
    }}
    .controls label {{
      font-size: 0.86rem;
      color: var(--sub);
    }}
    .controls select,
    .controls input {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 6px 8px;
      font-size: 0.9rem;
      background: #fff;
      color: var(--ink);
      min-width: 180px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      border-bottom: 1px solid #e7eef3;
      text-align: left;
      padding: 8px 8px;
      vertical-align: top;
    }}
    th {{
      color: #274456;
      background: #f8fbfd;
      font-weight: 700;
      position: sticky;
      top: 0;
    }}
    .table-wrap {{
      max-height: 320px;
      overflow: auto;
      border: 1px solid #e7eef3;
      border-radius: 10px;
    }}
    .pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      background: #e6f3f5;
      color: #165a64;
    }}
    .tiny {{
      font-size: 0.82rem;
      color: var(--sub);
      margin: 6px 4px 0;
      line-height: 1.35;
    }}
    @media (min-width: 980px) {{
      .row2 {{
        grid-template-columns: 1fr 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <section class="hero">
      <h1>{title_esc}</h1>
      <p>Beginner-friendly dashboard with performance, key exposures, interaction evidence, dose-response, and fairness summary.</p>
    </section>

    <section class="grid cards">
      <div class="card">
        <div class="kpi-label">DeepMix Test MSE</div>
        <div id="kpi-deepmix" class="kpi-value">-</div>
        <div id="kpi-improvement" class="kpi-note">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">Top Exposure</div>
        <div id="kpi-top-exposure" class="kpi-value">-</div>
        <div id="kpi-top-exposure-note" class="kpi-note">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">Top Interaction Pair</div>
        <div id="kpi-top-pair" class="kpi-value">-</div>
        <div id="kpi-top-pair-note" class="kpi-note">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">Mixture/Causal Effect</div>
        <div id="kpi-mixture" class="kpi-value">-</div>
        <div id="kpi-causal" class="kpi-note">-</div>
      </div>
    </section>

    <section class="row2">
      <div class="section">
        <h2>Performance Comparison</h2>
        <div id="metrics-chart"></div>
      </div>
      <div class="section">
        <h2>Top Exposure Importance (DeepMix)</h2>
        <div id="exposure-chart"></div>
      </div>
    </section>

    <section class="row2">
      <div class="section">
        <h2>Top Interaction Evidence</h2>
        <div id="interaction-chart"></div>
      </div>
      <div class="section">
        <h2>Dose-Response Explorer</h2>
        <div class="controls">
          <label for="dose-select">Exposure</label>
          <select id="dose-select"></select>
        </div>
        <div id="dose-chart"></div>
      </div>
    </section>

    <section class="row2">
      <div class="section">
        <h2>Top Exposure Table</h2>
        <div class="controls">
          <label for="expo-filter">Filter</label>
          <input id="expo-filter" type="text" placeholder="Search exposure..." />
        </div>
        <div class="table-wrap">
          <table id="expo-table">
            <thead>
              <tr>
                <th>Exposure</th>
                <th>DeepMix Share %</th>
                <th>Gradient</th>
                <th>qgcomp beta</th>
                <th>WQS weight</th>
                <th>Perm ΔMSE</th>
                <th>Perm p-value</th>
                <th>Perm BH</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
      <div class="section">
        <h2>Interaction Table</h2>
        <div class="controls">
          <label for="pair-filter">Filter</label>
          <input id="pair-filter" type="text" placeholder="Search pair..." />
        </div>
        <div class="table-wrap">
          <table id="pair-table">
            <thead>
              <tr>
                <th>Pair</th>
                <th>Weight</th>
                <th>Share %</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Fairness Snapshot</h2>
      <div id="fairness-box" class="tiny">No fairness analysis available in this report.</div>
    </section>
  </div>

  <script>
    const data = {payload_json};

    function num(x, d = 4) {{
      const v = Number(x);
      if (!Number.isFinite(v)) return "n/a";
      return v.toFixed(d);
    }}

    function pct(x, d = 2) {{
      const v = Number(x);
      if (!Number.isFinite(v)) return "n/a";
      return `${{v.toFixed(d)}}%`;
    }}

    function renderKpi() {{
      const s = data.summary || {{}};
      document.getElementById("kpi-deepmix").textContent = num(s.deepmix_mse, 6);
      const bname = s.best_baseline_name || "baseline";
      document.getElementById("kpi-improvement").textContent =
        `vs ${{bname}}: ${{pct(s.improvement_pct_vs_best_baseline)}} lower MSE`;

      if (s.top_exposure) {{
        document.getElementById("kpi-top-exposure").textContent = s.top_exposure.exposure || "n/a";
        document.getElementById("kpi-top-exposure-note").textContent =
          `Share ${{pct(s.top_exposure.share_pct)}} | grad ${{num(s.top_exposure.deepmix_grad_mean)}}`;
      }}

      if (s.top_pair) {{
        document.getElementById("kpi-top-pair").textContent = s.top_pair.label || "n/a";
        document.getElementById("kpi-top-pair-note").textContent =
          `Weight ${{num(s.top_pair.weight)}} | share ${{pct(s.top_pair.share_pct)}}`;
      }}

      document.getElementById("kpi-mixture").textContent =
        `psi=${{num(s.deepmix_psi_grad_sum)}}`;
      document.getElementById("kpi-causal").textContent =
        `Causal DR effect: ${{num(s.causal_dr_effect)}}`;
    }}

    function renderMetricChart() {{
      const rows = data.metrics || [];
      const x = rows.map((r) => String(r.model));
      const y = rows.map((r) => Number(r.mse_test));
      Plotly.newPlot(
        "metrics-chart",
        [{{
          type: "bar",
          x,
          y,
          marker: {{
            color: x.map((m) => (m === "deepmix" ? "#0e7c86" : "#9ab2c0")),
            line: {{ color: "#355163", width: 1 }}
          }},
          hovertemplate: "%{{x}}<br>MSE=%{{y:.6f}}<extra></extra>",
        }}],
        {{
          margin: {{ t: 12, r: 12, b: 64, l: 56 }},
          yaxis: {{ title: "Test MSE" }},
          xaxis: {{ tickangle: -25 }},
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }},
        {{ responsive: true }}
      );
    }}

    function renderExposureChart() {{
      const rows = (data.top_exposures || []).slice(0, 15);
      const x = rows.map((r) => Number(r.share_pct)).reverse();
      const y = rows.map((r) => String(r.exposure)).reverse();
      Plotly.newPlot(
        "exposure-chart",
        [{{
          type: "bar",
          orientation: "h",
          x,
          y,
          marker: {{
            color: "#ff8f3f",
            line: {{ color: "#7b4b25", width: 1 }}
          }},
          hovertemplate: "%{{y}}<br>Share=%{{x:.2f}}%<extra></extra>",
        }}],
        {{
          margin: {{ t: 12, r: 12, b: 42, l: 170 }},
          xaxis: {{ title: "Share (%)" }},
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }},
        {{ responsive: true }}
      );
    }}

    function renderInteractionChart() {{
      const rows = (data.top_pairs || []).slice(0, 15);
      const x = rows.map((r) => Number(r.weight)).reverse();
      const y = rows.map((r) => String(r.label)).reverse();
      Plotly.newPlot(
        "interaction-chart",
        [{{
          type: "bar",
          orientation: "h",
          x,
          y,
          marker: {{
            color: x.map((v) => (v >= 0 ? "#1f9d57" : "#cc5a3a")),
            line: {{ color: "#425a66", width: 1 }}
          }},
          hovertemplate: "%{{y}}<br>Weight=%{{x:.6f}}<extra></extra>",
        }}],
        {{
          margin: {{ t: 12, r: 12, b: 42, l: 220 }},
          xaxis: {{ title: "Interaction weight" }},
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }},
        {{ responsive: true }}
      );
    }}

    function renderDoseChart() {{
      const curves = data.dose_curves || [];
      const select = document.getElementById("dose-select");
      select.innerHTML = "";
      if (!curves.length) {{
        Plotly.newPlot(
          "dose-chart",
          [{{ x: [0], y: [0], mode: "markers", marker: {{ opacity: 0 }} }}],
          {{
            margin: {{ t: 12, r: 12, b: 50, l: 54 }},
            annotations: [{{
              text: "No dose-response curves in this report.",
              xref: "paper", yref: "paper", x: 0.5, y: 0.5, showarrow: false, font: {{ size: 14 }}
            }}],
            xaxis: {{ visible: false }},
            yaxis: {{ visible: false }},
          }},
          {{ responsive: true }}
        );
        return;
      }}

      curves.forEach((c, i) => {{
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = String(c.exposure || `Exposure ${{i + 1}}`);
        select.appendChild(opt);
      }});

      function draw(idx) {{
        const c = curves[idx] || curves[0];
        const x = c.x_grid || [];
        const y = (c.yhat_centered && c.yhat_centered.length === x.length) ? c.yhat_centered : (c.yhat_grid || []);
        Plotly.newPlot(
          "dose-chart",
          [{{
            x,
            y,
            mode: "lines+markers",
            line: {{ color: "#145e83", width: 2.5 }},
            marker: {{ size: 5, color: "#0e7c86" }},
            hovertemplate: "x=%{{x:.3f}}<br>y=%{{y:.4f}}<extra></extra>",
          }}],
          {{
            margin: {{ t: 12, r: 12, b: 50, l: 56 }},
            xaxis: {{ title: "Exposure level" }},
            yaxis: {{ title: "Predicted response" }},
            plot_bgcolor: "#ffffff",
            paper_bgcolor: "#ffffff",
          }},
          {{ responsive: true }}
        );
      }}

      select.addEventListener("change", () => draw(Number(select.value)));
      draw(0);
    }}

    function fillTable(tableId, rows, rowFn) {{
      const tb = document.querySelector(`#${{tableId}} tbody`);
      tb.innerHTML = "";
      rows.forEach((r) => {{
        const tr = document.createElement("tr");
        tr.innerHTML = rowFn(r);
        tb.appendChild(tr);
      }});
    }}

    function bindFilter(inputId, tableId) {{
      const inp = document.getElementById(inputId);
      const tb = document.querySelector(`#${{tableId}} tbody`);
      inp.addEventListener("input", () => {{
        const q = String(inp.value || "").toLowerCase().trim();
        Array.from(tb.querySelectorAll("tr")).forEach((tr) => {{
          const txt = String(tr.textContent || "").toLowerCase();
          tr.style.display = (!q || txt.includes(q)) ? "" : "none";
        }});
      }});
    }}

    function renderTables() {{
      fillTable("expo-table", data.top_exposures || [], (r) => `
        <td>${{r.exposure || ""}}</td>
        <td>${{pct(r.share_pct)}}</td>
        <td>${{num(r.deepmix_grad_mean)}}</td>
        <td>${{num(r.qgcomp_beta)}}</td>
        <td>${{num(r.wqs_weight)}}</td>
        <td>${{num(r.deepmix_perm_delta_mse)}}</td>
        <td>${{num(r.deepmix_perm_pvalue, 4)}}</td>
        <td>${{r.deepmix_selected_perm_bh ? "yes" : "-"}}</td>
      `);
      fillTable("pair-table", data.top_pairs || [], (r) => `
        <td>${{r.label || ""}}</td>
        <td>${{num(r.weight, 6)}}</td>
        <td>${{pct(r.share_pct)}}</td>
      `);
      bindFilter("expo-filter", "expo-table");
      bindFilter("pair-filter", "pair-table");
    }}

    function renderFairness() {{
      const box = document.getElementById("fairness-box");
      const fair = data.fairness || {{}};
      if (!fair.enabled) {{
        box.textContent = "No fairness analysis available in this report.";
        return;
      }}
      const attrs = fair.attributes || {{}};
      const names = Object.keys(attrs);
      if (!names.length) {{
        box.textContent = "Fairness enabled, but no attribute-level summary found.";
        return;
      }}
      const chunks = names.map((name) => {{
        const rec = attrs[name] || {{}};
        const dm = (rec.models || {{}}).deepmix || {{}};
        const mit = dm.mitigated || null;
        const baseTxt = `DPD=${{num(dm.dpd)}} | EOD=${{num(dm.equalized_odds_diff)}}`;
        const mitTxt = mit ? ` -> mitigated DPD=${{num(mit.dpd)}} | EOD=${{num(mit.equalized_odds_diff)}}` : "";
        return `<div><span class="pill">${{name}}</span> ${{baseTxt}}${{mitTxt}}</div>`;
      }});
      box.innerHTML = chunks.join("");
    }}

    renderKpi();
    renderMetricChart();
    renderExposureChart();
    renderInteractionChart();
    renderDoseChart();
    renderTables();
    renderFairness();
  </script>
</body>
</html>
"""


def write_interactive_report(
    *,
    report: dict[str, Any],
    out_path: Path,
    title: str | None = None,
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = build_interactive_report_html(
        report=report,
        title=("DeepMix Interactive Report" if title is None else str(title)),
    )
    out.write_text(html, encoding="utf-8")
    return out


def write_interactive_report_from_json(
    *,
    report_path: Path,
    out_path: Path,
    title: str | None = None,
) -> Path:
    src = Path(report_path)
    report = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"Expected JSON object report at {src}, got {type(report).__name__}")
    return write_interactive_report(
        report=report,
        out_path=Path(out_path),
        title=title,
    )
