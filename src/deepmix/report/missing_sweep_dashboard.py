from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _coerce_list(x: Any) -> list[Any]:
    return x if isinstance(x, list) else []


def build_missing_sweep_dashboard_html(
    *,
    summary: dict[str, Any],
    title: str = "DeepMix Missing-Data Strategy Dashboard",
) -> str:
    runs = _coerce_list(summary.get("runs"))
    strategy_case = _coerce_list(summary.get("strategy_case_summary"))
    strategy_run = _coerce_list(summary.get("strategy_run_summary"))
    strategy_model = _coerce_list(summary.get("strategy_model_performance"))
    top_gain = _coerce_list(summary.get("top_gain_cases"))[:30]
    top_loss = _coerce_list(summary.get("top_loss_cases"))[:30]

    payload = {
        "title": str(title),
        "n_runs": int(summary.get("n_runs", 0)),
        "runs": runs,
        "strategy_case": strategy_case,
        "strategy_run": strategy_run,
        "strategy_model": strategy_model,
        "top_gain": top_gain,
        "top_loss": top_loss,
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
      --bg: #f4f8fb;
      --card: #ffffff;
      --ink: #0f2230;
      --sub: #4d6573;
      --line: #d7e3ea;
      --accent: #106a8e;
      --accent2: #ef7e34;
      --good: #1d9a58;
      --bad: #c84e3a;
    }}
    html, body {{
      margin: 0;
      padding: 0;
      background: linear-gradient(180deg, #edf4f8 0%, #f9fcfd 100%);
      color: var(--ink);
      font-family: "Avenir Next", "Segoe UI", sans-serif;
    }}
    .page {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 18px 16px 40px;
    }}
    .hero {{
      background: linear-gradient(120deg, #0f5e8a 0%, #0e7a84 60%, #2a4768 100%);
      color: #f7fbff;
      border-radius: 14px;
      padding: 16px 18px;
      box-shadow: 0 8px 22px rgba(27, 54, 87, 0.2);
      margin-bottom: 14px;
    }}
    .hero h1 {{
      margin: 0 0 4px;
      font-size: 1.45rem;
    }}
    .hero p {{
      margin: 0;
      font-size: 0.95rem;
      opacity: 0.95;
    }}
    .grid {{
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      margin-bottom: 12px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      box-shadow: 0 4px 10px rgba(30, 58, 86, 0.05);
    }}
    .kpi-label {{
      color: var(--sub);
      font-size: 0.78rem;
      text-transform: uppercase;
      font-weight: 700;
      margin-bottom: 6px;
    }}
    .kpi-value {{
      font-size: 1.22rem;
      font-weight: 700;
      margin-bottom: 2px;
    }}
    .kpi-note {{
      color: var(--sub);
      font-size: 0.86rem;
    }}
    .row2 {{
      display: grid;
      gap: 12px;
      grid-template-columns: 1fr;
      margin-bottom: 12px;
    }}
    .section {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px;
      box-shadow: 0 4px 10px rgba(30, 58, 86, 0.05);
    }}
    .section h2 {{
      margin: 2px 4px 10px;
      font-size: 1rem;
      color: #123247;
    }}
    .table-wrap {{
      max-height: 360px;
      overflow: auto;
      border: 1px solid #e7eef3;
      border-radius: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }}
    th, td {{
      border-bottom: 1px solid #e7eef3;
      text-align: left;
      padding: 7px 8px;
      vertical-align: top;
    }}
    th {{
      background: #f8fbfd;
      color: #2d4655;
      position: sticky;
      top: 0;
    }}
    .tiny {{
      margin: 6px 4px 0;
      color: var(--sub);
      font-size: 0.82rem;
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
      <p>결측 전략별 일반화 성능, 표본 보존율, DeepMix 상대 우위(또는 열위)를 한 화면에서 확인합니다.</p>
    </section>

    <section class="grid">
      <div class="card">
        <div class="kpi-label">Runs Compared</div>
        <div id="kpi-runs" class="kpi-value">-</div>
        <div class="kpi-note">stage26 결과 폴더 개수</div>
      </div>
      <div class="card">
        <div class="kpi-label">Best Strategy (Win-Rate)</div>
        <div id="kpi-best-win" class="kpi-value">-</div>
        <div id="kpi-best-win-note" class="kpi-note">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">Best Strategy (Delta MSE)</div>
        <div id="kpi-best-delta" class="kpi-value">-</div>
        <div id="kpi-best-delta-note" class="kpi-note">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">Max Sample Gain</div>
        <div id="kpi-best-gain" class="kpi-value">-</div>
        <div id="kpi-best-gain-note" class="kpi-note">-</div>
      </div>
    </section>

    <section class="row2">
      <div class="section">
        <h2>Figure 1. Strategy-Level Win-Rate and Delta MSE</h2>
        <div id="fig-win-delta"></div>
      </div>
      <div class="section">
        <h2>Figure 2. Model MSE Heatmap by Strategy</h2>
        <div id="fig-heatmap"></div>
      </div>
    </section>

    <section class="row2">
      <div class="section">
        <h2>Figure 3. Sample Gain vs DeepMix Delta (Run-Level)</h2>
        <div id="fig-scatter"></div>
      </div>
      <div class="section">
        <h2>Figure 4. DeepMix Rank by Strategy</h2>
        <div id="fig-rank"></div>
      </div>
    </section>

    <section class="row2">
      <div class="section">
        <h2>Table 1. Strategy Summary (Run-Level)</h2>
        <div class="table-wrap">
          <table id="tbl-strategy-run">
            <thead>
              <tr>
                <th>Strategy</th>
                <th>N runs</th>
                <th>Win-rate</th>
                <th>Delta MSE</th>
                <th>Train gain %</th>
                <th>Test gain %</th>
                <th>DeepMix rank</th>
                <th>Top1 rate</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
      <div class="section">
        <h2>Table 2. Top Gain Cases (DeepMix - Baseline)</h2>
        <div class="table-wrap">
          <table id="tbl-top-gain">
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Scenario</th>
                <th>Panel</th>
                <th>Outcome</th>
                <th>Delta MSE</th>
                <th>Improvement %</th>
                <th>Best baseline</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Table 3. Top Loss Cases (Failure Boundary)</h2>
      <div class="table-wrap">
        <table id="tbl-top-loss">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Scenario</th>
              <th>Panel</th>
              <th>Outcome</th>
              <th>Delta MSE</th>
              <th>Improvement %</th>
              <th>Best baseline</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
      <div class="tiny">Delta MSE = (best baseline MSE - DeepMix MSE), 양수일수록 DeepMix 우위.</div>
    </section>
  </div>

  <script>
    const data = {payload_json};

    function f(x, d = 4) {{
      const v = Number(x);
      if (!Number.isFinite(v)) return "n/a";
      return v.toFixed(d);
    }}
    function p(x, d = 2) {{
      const v = Number(x);
      if (!Number.isFinite(v)) return "n/a";
      return `${{v.toFixed(d)}}%`;
    }}
    function baseName(path) {{
      const s = String(path || "");
      const i = s.lastIndexOf("/");
      return i >= 0 ? s.slice(i + 1) : s;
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

    function renderKpi() {{
      document.getElementById("kpi-runs").textContent = String(data.n_runs || 0);
      const sr = Array.isArray(data.strategy_run) ? data.strategy_run : [];
      if (!sr.length) return;

      const byWin = [...sr].sort((a, b) =>
        (Number(b.deepmix_win_rate_run_mean) - Number(a.deepmix_win_rate_run_mean)) ||
        (Number(b.delta_mean_mse_run_mean) - Number(a.delta_mean_mse_run_mean))
      )[0];
      document.getElementById("kpi-best-win").textContent = String(byWin.missing_strategy || "n/a");
      document.getElementById("kpi-best-win-note").textContent =
        `Win-rate ${{p(100 * Number(byWin.deepmix_win_rate_run_mean || 0), 2)}}`;

      const byDelta = [...sr].sort((a, b) => Number(b.delta_mean_mse_run_mean) - Number(a.delta_mean_mse_run_mean))[0];
      document.getElementById("kpi-best-delta").textContent = String(byDelta.missing_strategy || "n/a");
      document.getElementById("kpi-best-delta-note").textContent =
        `Delta MSE ${{f(byDelta.delta_mean_mse_run_mean, 6)}}`;

      const byGain = [...sr].sort((a, b) => Number(b.test_sample_gain_pct_mean) - Number(a.test_sample_gain_pct_mean))[0];
      document.getElementById("kpi-best-gain").textContent = String(byGain.missing_strategy || "n/a");
      document.getElementById("kpi-best-gain-note").textContent =
        `Test gain ${{p(Number(byGain.test_sample_gain_pct_mean || 0), 2)}}`;
    }}

    function renderFigWinDelta() {{
      const rows = Array.isArray(data.strategy_case) ? data.strategy_case : [];
      const x = rows.map((r) => String(r.missing_strategy));
      const win = rows.map((r) => 100 * Number(r.deepmix_win_rate || 0));
      const delta = rows.map((r) => Number(r.delta_mse_mean || 0));

      Plotly.newPlot(
        "fig-win-delta",
        [
          {{
            type: "bar",
            x, y: win, name: "Win-rate (%)",
            marker: {{ color: "#0f7f87", line: {{ color: "#385969", width: 1 }} }},
            yaxis: "y1",
          }},
          {{
            type: "scatter",
            x, y: delta, name: "Delta MSE",
            mode: "lines+markers",
            marker: {{ color: "#ef7e34", size: 8 }},
            line: {{ color: "#ef7e34", width: 2 }},
            yaxis: "y2",
          }},
        ],
        {{
          margin: {{ t: 12, r: 54, b: 58, l: 56 }},
          xaxis: {{ tickangle: -20 }},
          yaxis: {{ title: "Win-rate (%)", rangemode: "tozero" }},
          yaxis2: {{ title: "Delta MSE", overlaying: "y", side: "right" }},
          legend: {{ orientation: "h", y: 1.12 }},
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }},
        {{ responsive: true }}
      );
    }}

    function renderFigHeatmap() {{
      const rows = Array.isArray(data.strategy_model) ? data.strategy_model : [];
      const strat = [...new Set(rows.map((r) => String(r.missing_strategy)))];
      const models = [...new Set(rows.map((r) => String(r.model)))];
      const z = strat.map((s) =>
        models.map((m) => {{
          const hit = rows.find((r) => String(r.missing_strategy) === s && String(r.model) === m);
          return hit ? Number(hit.mean) : null;
        }})
      );
      Plotly.newPlot(
        "fig-heatmap",
        [{{
          type: "heatmap",
          x: models,
          y: strat,
          z,
          colorscale: "YlGnBu",
          colorbar: {{ title: "Mean MSE" }},
          hovertemplate: "Strategy=%{{y}}<br>Model=%{{x}}<br>MSE=%{{z:.6f}}<extra></extra>",
        }}],
        {{
          margin: {{ t: 12, r: 12, b: 100, l: 90 }},
          xaxis: {{ tickangle: -35 }},
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }},
        {{ responsive: true }}
      );
    }}

    function renderFigScatter() {{
      const rows = Array.isArray(data.runs) ? data.runs : [];
      const strat = [...new Set(rows.map((r) => String(r.missing_strategy)))];
      const traces = strat.map((s, i) => {{
        const rr = rows.filter((r) => String(r.missing_strategy) === s);
        return {{
          type: "scatter",
          mode: "markers",
          name: s,
          x: rr.map((r) => Number(r.test_sample_gain_pct_mean)),
          y: rr.map((r) => Number(r.delta_mean_mse_vs_best_baseline)),
          text: rr.map((r) => baseName(r.run_dir)),
          marker: {{ size: 10, opacity: 0.85 }},
          hovertemplate:
            "Strategy=" + s +
            "<br>Run=%{{text}}" +
            "<br>Test sample gain=%{{x:.2f}}%" +
            "<br>Delta MSE=%{{y:.6f}}" +
            "<extra></extra>",
        }};
      }});
      Plotly.newPlot(
        "fig-scatter",
        traces,
        {{
          margin: {{ t: 12, r: 12, b: 54, l: 62 }},
          xaxis: {{ title: "Test sample gain vs complete-case (%)" }},
          yaxis: {{ title: "Delta MSE (baseline - DeepMix)" }},
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }},
        {{ responsive: true }}
      );
    }}

    function renderFigRank() {{
      const rows = Array.isArray(data.strategy_run) ? data.strategy_run : [];
      const x = rows.map((r) => String(r.missing_strategy));
      const y = rows.map((r) => Number(r.deepmix_rank_mean));
      Plotly.newPlot(
        "fig-rank",
        [{{
          type: "bar",
          x, y,
          marker: {{
            color: y.map((v) => (v <= 2.0 ? "#1d9a58" : "#c84e3a")),
            line: {{ color: "#3e5967", width: 1 }},
          }},
          hovertemplate: "Strategy=%{{x}}<br>Mean rank=%{{y:.3f}}<extra></extra>",
        }}],
        {{
          margin: {{ t: 12, r: 12, b: 58, l: 54 }},
          yaxis: {{ title: "DeepMix mean rank (lower is better)" }},
          xaxis: {{ tickangle: -20 }},
          plot_bgcolor: "#ffffff",
          paper_bgcolor: "#ffffff",
        }},
        {{ responsive: true }}
      );
    }}

    function renderTables() {{
      fillTable("tbl-strategy-run", data.strategy_run || [], (r) => `
        <td>${{r.missing_strategy || ""}}</td>
        <td>${{r.n_runs ?? ""}}</td>
        <td>${{p(100 * Number(r.deepmix_win_rate_run_mean || 0), 2)}}</td>
        <td>${{f(r.delta_mean_mse_run_mean, 6)}}</td>
        <td>${{p(r.train_sample_gain_pct_mean, 2)}}</td>
        <td>${{p(r.test_sample_gain_pct_mean, 2)}}</td>
        <td>${{f(r.deepmix_rank_mean, 3)}}</td>
        <td>${{p(100 * Number(r.deepmix_top1_rate_mean || 0), 2)}}</td>
      `);

      fillTable("tbl-top-gain", data.top_gain || [], (r) => `
        <td>${{r.missing_strategy || ""}}</td>
        <td>${{r.scenario || ""}}</td>
        <td>${{r.panel || ""}}</td>
        <td>${{r.outcome || ""}}</td>
        <td>${{f(r.delta_mse, 6)}}</td>
        <td>${{p(r.improvement_pct, 2)}}</td>
        <td>${{r.best_baseline_model || ""}}</td>
      `);

      fillTable("tbl-top-loss", data.top_loss || [], (r) => `
        <td>${{r.missing_strategy || ""}}</td>
        <td>${{r.scenario || ""}}</td>
        <td>${{r.panel || ""}}</td>
        <td>${{r.outcome || ""}}</td>
        <td>${{f(r.delta_mse, 6)}}</td>
        <td>${{p(r.improvement_pct, 2)}}</td>
        <td>${{r.best_baseline_model || ""}}</td>
      `);
    }}

    function init() {{
      renderKpi();
      renderFigWinDelta();
      renderFigHeatmap();
      renderFigScatter();
      renderFigRank();
      renderTables();
    }}
    init();
  </script>
</body>
</html>
"""


def write_missing_sweep_dashboard(
    *,
    summary: dict[str, Any],
    out_path: Path,
    title: str = "DeepMix Missing-Data Strategy Dashboard",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = build_missing_sweep_dashboard_html(summary=summary, title=title)
    out.write_text(html, encoding="utf-8")
    return out

