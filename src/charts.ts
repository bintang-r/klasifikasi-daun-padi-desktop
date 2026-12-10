import {
  Chart,
  BarController,
  BarElement,
  DoughnutController,
  ArcElement,
  LineController,
  LineElement,
  PointElement,
  ScatterController,
  CategoryScale,
  LinearScale,
  LogarithmicScale,
  Tooltip,
  Legend,
  Filler,
  type ChartConfiguration,
} from "chart.js";
import type { ClassificationOutput, EvaluationReport, HistoryEntry } from "./types";

Chart.register(
  BarController,
  BarElement,
  DoughnutController,
  ArcElement,
  LineController,
  LineElement,
  PointElement,
  ScatterController,
  CategoryScale,
  LinearScale,
  LogarithmicScale,
  Tooltip,
  Legend,
  Filler
);

const CLASS_COLORS: Record<string, string> = {
  Bercak: "#b87914",
  Blas: "#b9382c",
  "Hawar Daun": "#7a4d8b",
  "Hawar Pelepah": "#2b5b73",
  Sehat: "#1d6a45",
  Tungro: "#c95b2a",
};

const FALLBACK_PALETTE = [
  "#1d6a45",
  "#b9382c",
  "#2b5b73",
  "#b87914",
  "#7a4d8b",
  "#c95b2a",
  "#3b7a57",
  "#8c3b3b",
];

export function colorForClass(name: string, index = 0): string {
  return CLASS_COLORS[name] ?? FALLBACK_PALETTE[index % FALLBACK_PALETTE.length];
}

const activeCharts = new Map<string, Chart>();

export function destroyChart(key: string): void {
  const existing = activeCharts.get(key);
  if (existing) {
    existing.destroy();
    activeCharts.delete(key);
  }
}

export function destroyChartsByPrefix(prefix: string): void {
  for (const key of Array.from(activeCharts.keys())) {
    if (key.startsWith(prefix)) {
      destroyChart(key);
    }
  }
}

export function destroyEvalCharts(): void {
  destroyChartsByPrefix("eval_");
}

function mountChart(key: string, canvas: HTMLCanvasElement, config: ChartConfiguration): Chart {
  destroyChart(key);
  const chart = new Chart(canvas, config);
  activeCharts.set(key, chart);
  return chart;
}

export interface TimelinePoint {
  label: string;
  probs: Record<string, number>;
  isRice: boolean;
}

export function renderLiveTimelineChart(
  canvas: HTMLCanvasElement,
  classes: string[],
  history: TimelinePoint[]
): void {
  const labels = history.map((p) => p.label);
  const datasets = classes.map((cls, idx) => ({
    label: cls,
    data: history.map((p) => (p.isRice ? p.probs[cls] ?? 0 : 0)),
    borderColor: colorForClass(cls, idx),
    backgroundColor: colorForClass(cls, idx),
    borderWidth: cls === "Sehat" ? 2.2 : 1.7,
    pointRadius: history.length > 25 ? 0 : 2.5,
    tension: 0.2,
  }));

  mountChart("live_timeline", canvas, {
    type: "line",
    data: { labels, datasets },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        y: {
          min: 0,
          max: 100,
          title: { display: true, text: "Probabilitas (%)", font: { size: 11 } },
          grid: { color: "#e5ece7" },
        },
        x: {
          ticks: { maxTicksLimit: 8, font: { size: 10 } },
          grid: { display: false },
        },
      },
      plugins: {
        legend: {
          position: "bottom",
          labels: { boxWidth: 10, padding: 10, font: { size: 11 } },
        },
      },
    },
  });
}

export function renderClassDistributionChart(
  canvas: HTMLCanvasElement,
  report: EvaluationReport
): void {
  const classes = report.classes;
  const counts = classes.map((c) => report.dataset_summary.class_distribution[c] ?? 0);

  mountChart("eval_dist", canvas, {
    type: "bar",
    data: {
      labels: classes,
      datasets: [
        {
          label: "Jumlah Citra",
          data: counts,
          backgroundColor: classes.map((c, i) => colorForClass(c, i)),
          borderRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, grid: { color: "#e5ece7" } },
        x: { grid: { display: false } },
      },
    },
  });
}

export function renderModelComparisonChart(
  canvas: HTMLCanvasElement,
  report: EvaluationReport
): void {
  const rows = report.model_comparison;
  const labels = rows.map((r) => {
    const parts = r.model.split(". ");
    return parts.length > 1 ? parts[1] : r.model;
  });

  mountChart("eval_comp", canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Validation Accuracy (%)",
          data: rows.map((r) => +(r.val_acc * 100).toFixed(2)),
          backgroundColor: "#1d6a45",
          borderRadius: 4,
        },
        {
          label: "Validation Macro F1 (%)",
          data: rows.map((r) => +(r.val_macro_f1 * 100).toFixed(2)),
          backgroundColor: "#b87914",
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: 0, max: 100, grid: { color: "#e5ece7" } },
        x: { grid: { display: false }, ticks: { font: { size: 10.5 } } },
      },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 12 } },
      },
    },
  });
}

export function renderVarSmoothingChart(
  canvas: HTMLCanvasElement,
  report: EvaluationReport
): void {
  const rows = report.var_smoothing_tuning;
  mountChart("eval_vs", canvas, {
    type: "line",
    data: {
      labels: rows.map((r) => r.var_smoothing.toExponential(0)),
      datasets: [
        {
          label: "Train Macro F1 (%)",
          data: rows.map((r) => +(r.train_macro_f1 * 100).toFixed(2)),
          borderColor: "#2b5b73",
          backgroundColor: "#2b5b73",
          tension: 0.2,
          borderWidth: 2,
        },
        {
          label: "Validation Macro F1 (%)",
          data: rows.map((r) => +(r.val_macro_f1 * 100).toFixed(2)),
          borderColor: "#1d6a45",
          backgroundColor: "#1d6a45",
          tension: 0.2,
          borderWidth: 2.5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { grid: { color: "#e5ece7" }, title: { display: true, text: "Macro F1 (%)" } },
        x: { grid: { display: false }, title: { display: true, text: "var_smoothing" } },
      },
      plugins: { legend: { position: "bottom" } },
    },
  });
}

export function renderRocCurvesChart(
  canvas: HTMLCanvasElement,
  report: EvaluationReport
): void {
  const rocMap = report.final_test_evaluation.roc_curves;
  const datasets = report.classes.map((cls, idx) => {
    const entry = rocMap[cls];
    const pts = entry
      ? entry.fpr.map((x, i) => ({ x, y: entry.tpr[i] }))
      : [];
    return {
      label: `${cls} (AUC ${entry ? entry.auc.toFixed(3) : "-"})`,
      data: pts,
      borderColor: colorForClass(cls, idx),
      backgroundColor: colorForClass(cls, idx),
      borderWidth: 2,
      pointRadius: 0,
      showLine: true,
      fill: false,
    };
  });

  datasets.push({
    label: "Acak (AUC 0.500)",
    data: [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
    ],
    borderColor: "#98aca0",
    backgroundColor: "#98aca0",
    borderWidth: 1.2,
    pointRadius: 0,
    showLine: true,
    fill: false,
  });

  mountChart("eval_roc", canvas, {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "False Positive Rate" }, grid: { color: "#e5ece7" } },
        y: { min: 0, max: 1, title: { display: true, text: "True Positive Rate" }, grid: { color: "#e5ece7" } },
      },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 11, font: { size: 11 } } },
      },
    },
  });
}

export function renderPcaScatterChart(
  canvas: HTMLCanvasElement,
  report: EvaluationReport
): void {
  const pca = report.final_test_evaluation.pca_2d_scatter;
  const datasets = report.classes.map((cls, idx) => {
    const pts = pca.points
      .filter((p) => p.label === cls)
      .map((p) => ({ x: p.x, y: p.y }));
    return {
      label: cls,
      data: pts,
      backgroundColor: colorForClass(cls, idx) + "aa",
      borderColor: colorForClass(cls, idx),
      pointRadius: 3.2,
      borderWidth: 0.6,
    };
  });

  mountChart("eval_pca", canvas, {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          title: {
            display: true,
            text: `PC1 (${pca.explained_variance_pct[0]}% varians)`,
          },
          grid: { color: "#e5ece7" },
        },
        y: {
          title: {
            display: true,
            text: `PC2 (${pca.explained_variance_pct[1]}% varians)`,
          },
          grid: { color: "#e5ece7" },
        },
      },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } },
      },
    },
  });
}

export function buildConfusionMatrixHtml(
  report: EvaluationReport,
  normalized: boolean,
  highlightClass?: string | null
): string {
  const classes = report.classes;
  const matrix = normalized
    ? report.final_test_evaluation.confusion_matrix_normalized_pct
    : report.final_test_evaluation.confusion_matrix;

  let maxVal = 1;
  for (const row of matrix) {
    for (const v of row) {
      if (v > maxVal) maxVal = v;
    }
  }

  const headCols = classes
    .map((c) => {
      const hi = highlightClass && c === highlightClass;
      return `<th class="${hi ? "cm-hl-head" : ""}">${escapeHtml(c)}</th>`;
    })
    .join("");
  const bodyRows = classes
    .map((cls, rIdx) => {
      const rowHi = highlightClass && cls === highlightClass;
      const cells = matrix[rIdx]
        .map((val, cIdx) => {
          const ratio = normalized ? val / 100.0 : val / maxVal;
          const alpha = 0.08 + ratio * 0.78;
          const isDiag = rIdx === cIdx;
          const colHi = highlightClass && classes[cIdx] === highlightClass;
          const bg = isDiag
            ? `rgba(29, 106, 69, ${alpha.toFixed(2)})`
            : `rgba(185, 56, 44, ${(ratio * 0.65).toFixed(2)})`;
          const textColor = ratio > 0.52 ? "#ffffff" : "#14211a";
          const formatted = normalized ? `${val.toFixed(1)}%` : `${val}`;
          const outlineStyle =
            rowHi && colHi
              ? "outline:2px solid #14211a;outline-offset:-1px;"
              : colHi || rowHi
                ? "box-shadow:inset 0 0 0 1.5px rgba(20,33,26,0.38);"
                : "";
          return `<td class="cm-cell" style="background:${bg};color:${textColor};${outlineStyle}" title="Aktual: ${escapeHtml(cls)} | Prediksi: ${escapeHtml(classes[cIdx])} = ${formatted}">${formatted}</td>`;
        })
        .join("");
      return `<tr><th class="row-label ${rowHi ? "cm-hl-head" : ""}">${escapeHtml(cls)}</th>${cells}</tr>`;
    })
    .join("");

  return `
    <table class="cm-table">
      <thead>
        <tr>
          <th class="row-label" style="color:var(--ink-muted)">Aktual \\ Prediksi</th>
          ${headCols}
        </tr>
      </thead>
      <tbody>${bodyRows}</tbody>
    </table>
  `;
}

export function renderSampleProbabilityChart(
  key: string,
  canvas: HTMLCanvasElement,
  res: ClassificationOutput
): void {
  const rows = res.class_calculations;
  mountChart(key, canvas, {
    type: "bar",
    data: {
      labels: rows.map((r) => r.class_name),
      datasets: [
        {
          label: "Probabilitas (%)",
          data: rows.map((r) => r.probability_pct),
          backgroundColor: rows.map((r, i) =>
            res.is_rice_leaf ? colorForClass(r.class_name, i) : "#98aca0"
          ),
          borderRadius: 4,
        },
      ],
    },
    options: {
      animation: false,
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 100, grid: { color: "#e5ece7" }, title: { display: true, text: "Probabilitas (%)", font: { size: 11 } } },
        y: { grid: { display: false }, ticks: { font: { size: 11 } } },
      },
    },
  });
}

export function renderSampleLogLikelihoodChart(
  key: string,
  canvas: HTMLCanvasElement,
  res: ClassificationOutput
): void {
  const rows = res.class_calculations;
  mountChart(key, canvas, {
    type: "bar",
    data: {
      labels: rows.map((r) => r.class_name),
      datasets: [
        {
          label: "Log-Likelihood",
          data: rows.map((r) => +r.log_likelihood.toFixed(2)),
          backgroundColor: "#2b5b73",
          borderRadius: 4,
        },
        {
          label: "Joint Log-Posterior",
          data: rows.map((r) => +r.joint_log_posterior.toFixed(2)),
          backgroundColor: "#1d6a45",
          borderRadius: 4,
        },
      ],
    },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } } },
      scales: {
        y: { grid: { color: "#e5ece7" }, title: { display: true, text: "Skor Log (makin tinggi = makin cocok)", font: { size: 10.5 } } },
        x: { grid: { display: false }, ticks: { font: { size: 10.5 } } },
      },
    },
  });
}

export function renderMobileNetFeatureChart(
  key: string,
  canvas: HTMLCanvasElement,
  res: ClassificationOutput
): void {
  const bins = res.feature_summary.profile_bins ?? [];
  const labels = bins.map((_, i) => `G${i + 1}`);
  mountChart(key, canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Rata-rata aktivasi kanal (80 ch/grup)",
          data: bins,
          backgroundColor: "#1d6a45",
          borderRadius: 3,
        },
      ],
    },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, grid: { color: "#e5ece7" }, title: { display: true, text: "Aktivasi ReLU6", font: { size: 10.5 } } },
        x: { grid: { display: false }, ticks: { font: { size: 10 } } },
      },
    },
  });
}

export function renderHsvCompositionChart(
  key: string,
  canvas: HTMLCanvasElement,
  res: ClassificationOutput
): void {
  const greenPct = +(res.severity.green_pixel_ratio * 100).toFixed(1);
  const lesionPct = +Math.max(0, (res.severity.leaf_pixel_ratio - res.severity.green_pixel_ratio) * 100).toFixed(1);
  const bgPct = +Math.max(0, 100 - greenPct - lesionPct).toFixed(1);

  mountChart(key, canvas, {
    type: "doughnut",
    data: {
      labels: ["Daun Hijau Sehat (%)", "Area Bercak/Lesi (%)", "Latar Belakang (%)"],
      datasets: [
        {
          data: [greenPct, lesionPct, bgPct],
          backgroundColor: ["#1d6a45", "#b9382c", "#d4ddd6"],
          borderWidth: 1,
          borderColor: "#ffffff",
        },
      ],
    },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } },
      },
    },
  });
}

export function renderHistorySummaryChart(
  canvas: HTMLCanvasElement,
  entries: HistoryEntry[]
): void {
  const counts: Record<string, number> = {};
  for (const e of entries) {
    const k = e.result.predicted_class;
    counts[k] = (counts[k] ?? 0) + 1;
  }
  const labels = Object.keys(counts);
  const values = labels.map((k) => counts[k]);
  mountChart("history_summary", canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Jumlah Inspeksi",
          data: values,
          backgroundColor: labels.map((l, i) =>
            l === "Bukan Daun Padi" ? "#8c9690" : colorForClass(l, i)
          ),
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, ticks: { stepSize: 1 }, grid: { color: "#e5ece7" } },
        x: { grid: { display: false }, ticks: { font: { size: 11 } } },
      },
    },
  });
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
