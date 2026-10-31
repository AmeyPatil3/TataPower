/**
 * Frontend Application Controller for Tata Power Load Analysis Platform.
 * Coordinates Chart.js visualizations, DTW overlays, Causal/HTE cards, Safe Parameter-to-SQL,
 * and Grounded Local LLM explanations (LM Studio / gemma-4-e2b).
 */

const API_BASE = "";

// Safety alias for JSON.stringify
if (typeof window !== "undefined" && typeof window.jsonString === "undefined") {
  window.jsonString = JSON.stringify;
}

// Global Chart References
let loadCurveChart = null;
let hteChart = null;
let shapChart = null;

let currentDayData = null;
let currentDtwMatches = [];
let showDtwOverlay = true;
let currentDayHteData = [];
let hteViewMode = "all"; // 'all' (all 6 treatment drivers) or 'temp' (temperature only)

// DOM Elements
const yearSelect = document.getElementById("yearSelect");
const seasonSelect = document.getElementById("seasonSelect");
const dateSelect = document.getElementById("dateSelect");
const dayMeanLoadEl = document.getElementById("dayMeanLoad");
const dayPeakLoadEl = document.getElementById("dayPeakLoad");
const dayMeanTempEl = document.getElementById("dayMeanTemp");

const tabBtnAnalysis = document.getElementById("tabBtnAnalysis");
const tabBtnChat = document.getElementById("tabBtnChat");
const tabAnalysis = document.getElementById("tabAnalysis");
const tabChat = document.getElementById("tabChat");
const tabStatusPill = document.getElementById("tabStatusPill");
const activeContextBadge = document.getElementById("activeContextBadge");

// Theme Toggle Elements & Storage
const themeToggleBtn = document.getElementById("themeToggleBtn");
const themeToggleIcon = document.getElementById("themeToggleIcon");
const themeToggleLabel = document.getElementById("themeToggleLabel");
const THEME_STORAGE_KEY = "tata_power_theme";

function applyTheme(theme) {
  const isDark = theme === "dark";
  if (isDark) {
    document.body.classList.remove("light-theme");
    document.body.classList.add("dark-theme");
    if (themeToggleIcon) themeToggleIcon.textContent = "☀️";
    if (themeToggleLabel) themeToggleLabel.textContent = "Light Mode";
    if (themeToggleBtn) themeToggleBtn.setAttribute("title", "Switch to Tata Light Mode");
  } else {
    document.body.classList.remove("dark-theme");
    document.body.classList.add("light-theme");
    if (themeToggleIcon) themeToggleIcon.textContent = "🌙";
    if (themeToggleLabel) themeToggleLabel.textContent = "Dark Mode";
    if (themeToggleBtn) themeToggleBtn.setAttribute("title", "Switch to Dark Mode");
  }

  try {
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch (e) {
    console.warn("Unable to persist theme:", e);
  }

  updateChartsTheme(isDark);
}

function updateChartsTheme(isDark) {
  const gridColor = isDark ? "rgba(255, 255, 255, 0.08)" : "rgba(0, 0, 0, 0.05)";
  const tickColor = isDark ? "#94a3b8" : "#64748b";
  const titleColor = isDark ? "#cbd5e1" : "#475569";
  const tooltipBg = isDark ? "#0b1329" : "#0f172a";
  const tooltipBorder = isDark ? "#1e293b" : "#e2e8f0";

  if (loadCurveChart) {
    if (loadCurveChart.options.scales && loadCurveChart.options.scales.x) {
      loadCurveChart.options.scales.x.grid.color = gridColor;
      loadCurveChart.options.scales.x.ticks.color = tickColor;
    }
    if (loadCurveChart.options.scales && loadCurveChart.options.scales.y) {
      loadCurveChart.options.scales.y.grid.color = gridColor;
      loadCurveChart.options.scales.y.ticks.color = tickColor;
      if (loadCurveChart.options.scales.y.title) {
        loadCurveChart.options.scales.y.title.color = titleColor;
      }
    }
    if (loadCurveChart.options.plugins && loadCurveChart.options.plugins.legend) {
      loadCurveChart.options.plugins.legend.labels.color = titleColor;
    }
    if (loadCurveChart.options.plugins && loadCurveChart.options.plugins.tooltip) {
      loadCurveChart.options.plugins.tooltip.backgroundColor = tooltipBg;
      loadCurveChart.options.plugins.tooltip.borderColor = tooltipBorder;
    }
    if (loadCurveChart.data.datasets && loadCurveChart.data.datasets.length > 0) {
      loadCurveChart.data.datasets[0].borderColor = isDark ? "#10b981" : "#059669";
      loadCurveChart.data.datasets[0].backgroundColor = isDark ? "rgba(16, 185, 129, 0.2)" : "rgba(16, 185, 129, 0.12)";
    }
    loadCurveChart.update();
  }

  if (hteChart) {
    if (hteChart.options.scales && hteChart.options.scales.x) {
      hteChart.options.scales.x.grid.color = gridColor;
      hteChart.options.scales.x.ticks.color = tickColor;
      if (hteChart.options.scales.x.title) {
        hteChart.options.scales.x.title.color = titleColor;
      }
    }
    if (hteChart.options.scales && hteChart.options.scales.y) {
      hteChart.options.scales.y.grid.color = gridColor;
      hteChart.options.scales.y.ticks.color = tickColor;
      if (hteChart.options.scales.y.title) {
        hteChart.options.scales.y.title.color = titleColor;
      }
    }
    if (hteChart.options.plugins && hteChart.options.plugins.legend) {
      hteChart.options.plugins.legend.labels.color = titleColor;
    }
    if (hteChart.options.plugins && hteChart.options.plugins.tooltip) {
      hteChart.options.plugins.tooltip.backgroundColor = tooltipBg;
      hteChart.options.plugins.tooltip.borderColor = tooltipBorder;
    }
    hteChart.update();
  }

  if (shapChart) {
    if (shapChart.options.scales && shapChart.options.scales.x) {
      shapChart.options.scales.x.grid.color = gridColor;
      shapChart.options.scales.x.ticks.color = tickColor;
    }
    if (shapChart.options.scales && shapChart.options.scales.y) {
      shapChart.options.scales.y.ticks.color = isDark ? "#f1f5f9" : "#0f172a";
    }
    if (shapChart.data.datasets && shapChart.data.datasets.length > 0) {
      shapChart.data.datasets[0].backgroundColor = isDark ? "rgba(16, 185, 129, 0.85)" : "rgba(5, 150, 105, 0.85)";
      shapChart.data.datasets[0].borderColor = isDark ? "#10b981" : "#047857";
    }
    shapChart.update();
  }
}


function switchTab(target) {
  if (target === "analysis") {
    if (tabBtnAnalysis) tabBtnAnalysis.classList.add("active");
    if (tabBtnChat) tabBtnChat.classList.remove("active");
    if (tabAnalysis) tabAnalysis.classList.remove("hidden");
    if (tabChat) tabChat.classList.add("hidden");
    if (tabStatusPill) tabStatusPill.style.display = "flex";

    // Force charts to resize smoothly upon becoming visible
    if (loadCurveChart) loadCurveChart.resize();
    if (hteChart) hteChart.resize();
    if (shapChart) shapChart.resize();
  } else {
    if (tabBtnChat) tabBtnChat.classList.add("active");
    if (tabBtnAnalysis) tabBtnAnalysis.classList.remove("active");
    if (tabChat) tabChat.classList.remove("hidden");
    if (tabAnalysis) tabAnalysis.classList.add("hidden");
    if (tabStatusPill) tabStatusPill.style.display = "none";

    if (llmPromptInput) llmPromptInput.focus();
  }
}

function updateContextBadge() {
  if (!activeContextBadge) return;
  const yr = yearSelect ? yearSelect.value : "";
  const sn = seasonSelect ? seasonSelect.value : "";
  const dt = dateSelect ? dateSelect.value : "";
  activeContextBadge.textContent = `${yr} ${sn} • ${dt || "Loading..."}`;
}

const hteDateBadge = document.getElementById("hteDateBadge");
const hteDateDisplay = document.getElementById("hteDateDisplay");
const hteViewAllBtn = document.getElementById("hteViewAllBtn");
const hteViewTempBtn = document.getElementById("hteViewTempBtn");

const betaTempValueEl = document.getElementById("betaTempValue");
const tempCiEl = document.getElementById("tempCi");
const betaRhValueEl = document.getElementById("betaRhValue");
const rhCiEl = document.getElementById("rhCi");
const betaFestValueEl = document.getElementById("betaFestValue");
const festCiEl = document.getElementById("festCi");

const dtwMatchesList = document.getElementById("dtwMatchesList");
const toggleDtwMatchesBtn = document.getElementById("toggleDtwMatchesBtn");

const nlQueryInput = document.getElementById("nlQueryInput");
const runQueryBtn = document.getElementById("runQueryBtn");
const sqlPreviewCode = document.getElementById("sqlPreviewCode");
const queryAnswerVal = document.getElementById("queryAnswerVal");
const querySampleVal = document.getElementById("querySampleVal");

const newChatBtn = document.getElementById("newChatBtn");
const generateExplanationBtn = document.getElementById("generateExplanationBtn");
const clearChatBtn = document.getElementById("clearChatBtn");
const chatMessagesThread = document.getElementById("chatMessagesThread");
const llmPromptInput = document.getElementById("llmPromptInput");
const askLlmBtn = document.getElementById("askLlmBtn");

// Persistent Chat Session ID
const CHAT_SESSION_KEY = "tata_power_chat_session_id";
let currentSessionId = localStorage.getItem(CHAT_SESSION_KEY) || "default";

// Helper to cleanly format effect numbers with proper signs
function formatEffect(val, unit = "") {
  if (val === undefined || val === null || isNaN(val)) return `-- <span class="unit">${unit}</span>`;
  const num = Number(val);
  const sign = num > 0 ? "+" : "";
  return `${sign}${num.toFixed(4)} <span class="unit">${unit}</span>`;
}

// Helper to cleanly format 95% confidence intervals without double signs
function formatCi(ciLower, ciUpper) {
  if (ciLower === undefined || ciLower === null || ciUpper === undefined || ciUpper === null) return "[--, --]";
  const low = Number(ciLower);
  const high = Number(ciUpper);
  const [minVal, maxVal] = low <= high ? [low, high] : [high, low];
  const minSign = minVal > 0 ? "+" : "";
  const maxSign = maxVal > 0 ? "+" : "";
  return `[${minSign}${minVal.toFixed(4)}, ${maxSign}${maxVal.toFixed(4)}]`;
}

let allSeasonsData = [];

// Dynamically populate Year and Season dropdowns across 2018-2026
async function loadAvailableYearsAndSeasons() {
  try {
    const res = await fetch(`${API_BASE}/api/seasons`);
    const data = await res.json();
    if (data.seasons && data.seasons.length > 0) {
      allSeasonsData = data.seasons;

      // Extract unique years sorted descending
      const years = Array.from(new Set(allSeasonsData.map((s) => s.year))).sort((a, b) => b - a);
      if (yearSelect) {
        yearSelect.innerHTML = "";
        years.forEach((yr) => {
          const opt = document.createElement("option");
          opt.value = yr;
          opt.textContent = yr;
          if (yr === 2024) opt.selected = true;
          yearSelect.appendChild(opt);
        });
        if (!yearSelect.value && years.length > 0) {
          yearSelect.value = years[0];
        }
      }

      updateSeasonDropdownForYear(false);
    }
  } catch (err) {
    console.error("Failed to load seasons from API:", err);
  }
}

function updateSeasonDropdownForYear(triggerChange = true) {
  const selectedYear = parseInt(yearSelect.value, 10);
  const seasonsForYear = allSeasonsData
    .filter((s) => s.year === selectedYear)
    .map((s) => s.season);

  const prevSeason = seasonSelect.value;
  seasonSelect.innerHTML = "";

  const preferredOrder = ["Autumn", "Monsoon", "Summer", "Winter"];
  const seasonsToShow = [];
  preferredOrder.forEach((s) => {
    if (seasonsForYear.includes(s)) seasonsToShow.push(s);
  });
  seasonsForYear.forEach((s) => {
    if (!seasonsToShow.includes(s)) seasonsToShow.push(s);
  });

  seasonsToShow.forEach((sn) => {
    const opt = document.createElement("option");
    opt.value = sn;
    opt.textContent = sn;
    seasonSelect.appendChild(opt);
  });

  if (seasonsToShow.includes(prevSeason)) {
    seasonSelect.value = prevSeason;
  } else if (seasonsToShow.includes("Autumn")) {
    seasonSelect.value = "Autumn";
  } else if (seasonsToShow.length > 0) {
    seasonSelect.selectedIndex = 0;
  }

  if (triggerChange) {
    handleSeasonOrYearChange();
  }
}

// Initialize Application
document.addEventListener("DOMContentLoaded", async () => {
  const savedTheme = localStorage.getItem(THEME_STORAGE_KEY) || "light";
  applyTheme(savedTheme);
  initCharts();
  updateChartsTheme(savedTheme === "dark");
  setupEventListeners();
  await loadAvailableYearsAndSeasons();
  await handleSeasonOrYearChange();
  await loadChatHistory();
});

function initCharts() {
  // 1. 96-Interval Diurnal Load Curve Chart
  const ctxLoad = document.getElementById("loadCurveChart").getContext("2d");
  const timeLabels = [];
  for (let h = 0; h < 24; h++) {
    for (let m = 0; m < 60; m += 15) {
      const hh = h.toString().padStart(2, "0");
      const mm = m.toString().padStart(2, "0");
      timeLabels.push(`${hh}:${mm}`);
    }
  }

  loadCurveChart = new Chart(ctxLoad, {
    type: "line",
    data: {
      labels: timeLabels,
      datasets: []
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          position: "top",
          labels: { color: "#475569", font: { family: "Inter", size: 12 } }
        },
        tooltip: {
          backgroundColor: "#0f172a",
          titleColor: "#f8fafc",
          bodyColor: "#f8fafc",
          borderColor: "#e2e8f0",
          borderWidth: 1
        }
      },
      scales: {
        x: {
          grid: { color: "rgba(0, 0, 0, 0.05)" },
          ticks: { color: "#64748b", maxTicksLimit: 12 }
        },
        y: {
          grid: { color: "rgba(0, 0, 0, 0.05)" },
          ticks: { color: "#64748b" },
          title: { display: true, text: "Grid Load (MW)", color: "#475569" }
        }
      }
    }
  });

  // 2. Diurnal 24-Hour HTE Chart (Dynamic single-day multi-driver diurnal effects)
  const ctxHte = document.getElementById("hteChart").getContext("2d");
  const hoursLabels = Array.from({ length: 24 }, (_, i) => `${i}:00`);

  hteChart = new Chart(ctxHte, {
    type: "line",
    data: {
      labels: hoursLabels,
      datasets: []
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          display: true,
          position: "top",
          labels: {
            color: "#475569",
            font: { family: "Inter", size: 11 },
            usePointStyle: true,
            boxWidth: 8,
            padding: 12
          }
        },
        tooltip: {
          backgroundColor: "#0f172a",
          titleColor: "#f8fafc",
          bodyColor: "#f8fafc",
          borderColor: "#e2e8f0",
          borderWidth: 1,
          padding: 10,
          callbacks: {
            label: (ctx) => {
              const val = ctx.raw !== null && ctx.raw !== undefined ? Number(ctx.raw).toFixed(2) : "0.00";
              const prefix = Number(ctx.raw) > 0 ? "+" : "";
              return ` ${ctx.dataset.label}: ${prefix}${val} MW`;
            }
          }
        }
      },
      scales: {
        x: {
          grid: { color: "rgba(0, 0, 0, 0.05)" },
          ticks: { color: "#64748b", maxRotation: 0, autoSkip: false },
          title: { display: true, text: "Hour of the Day (0-23)", color: "#475569" }
        },
        y: {
          grid: { color: "rgba(0, 0, 0, 0.05)" },
          ticks: { color: "#64748b" },
          title: { display: true, text: "Treatment Effect (MW)", color: "#475569" }
        }
      }
    }
  });

  // 3. SHAP Feature Importance Chart
  const ctxShap = document.getElementById("shapChart").getContext("2d");
  shapChart = new Chart(ctxShap, {
    type: "bar",
    data: {
      labels: [],
      datasets: [
        {
          label: "Global SHAP Importance",
          data: [],
          backgroundColor: "rgba(5, 150, 105, 0.85)",
          borderColor: "#047857",
          borderWidth: 1,
          borderRadius: 4
        }
      ]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: {
          grid: { color: "rgba(0, 0, 0, 0.05)" },
          ticks: { color: "#64748b" }
        },
        y: {
          grid: { display: false },
          ticks: { color: "#0f172a", font: { family: "JetBrains Mono", size: 11 } }
        }
      }
    }
  });
}

function setupEventListeners() {
  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      const isCurrentlyDark = document.body.classList.contains("dark-theme");
      applyTheme(isCurrentlyDark ? "light" : "dark");
    });
  }

  if (tabBtnAnalysis) tabBtnAnalysis.addEventListener("click", () => switchTab("analysis"));
  if (tabBtnChat) tabBtnChat.addEventListener("click", () => switchTab("chat"));

  if (yearSelect) {
    yearSelect.addEventListener("change", () => {
      updateSeasonDropdownForYear(true);
    });
  }
  seasonSelect.addEventListener("change", handleSeasonOrYearChange);
  dateSelect.addEventListener("change", handleDateChange);

  toggleDtwMatchesBtn.addEventListener("click", () => {
    showDtwOverlay = !showDtwOverlay;
    toggleDtwMatchesBtn.classList.toggle("active", showDtwOverlay);
    renderLoadCurve();
  });

  if (hteViewAllBtn) {
    hteViewAllBtn.addEventListener("click", () => {
      hteViewMode = "all";
      hteViewAllBtn.classList.add("active");
      if (hteViewTempBtn) hteViewTempBtn.classList.remove("active");
      renderHteChart(dateSelect.value);
    });
  }

  if (hteViewTempBtn) {
    hteViewTempBtn.addEventListener("click", () => {
      hteViewMode = "temp";
      hteViewTempBtn.classList.add("active");
      if (hteViewAllBtn) hteViewAllBtn.classList.remove("active");
      renderHteChart(dateSelect.value);
    });
  }

  runQueryBtn.addEventListener("click", executeNlQuery);
  nlQueryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") executeNlQuery();
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      nlQueryInput.value = chip.getAttribute("data-q");
      executeNlQuery();
    });
  });

  if (newChatBtn) newChatBtn.addEventListener("click", handleNewChat);
  if (generateExplanationBtn) generateExplanationBtn.addEventListener("click", handleGenerateExplanation);
  if (clearChatBtn) clearChatBtn.addEventListener("click", handleClearChat);

  if (askLlmBtn) askLlmBtn.addEventListener("click", handleUserPrompt);

  if (llmPromptInput) {
    llmPromptInput.addEventListener("input", () => {
      llmPromptInput.style.height = "auto";
      llmPromptInput.style.height = Math.min(llmPromptInput.scrollHeight, 140) + "px";
    });
    llmPromptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleUserPrompt();
      }
    });
  }

  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const p = chip.getAttribute("data-p");
      if (p && llmPromptInput) {
        llmPromptInput.value = p;
        handleUserPrompt();
      }
    });
  });
}

async function handleSeasonOrYearChange() {
  const year = yearSelect ? parseInt(yearSelect.value, 10) : 2024;
  const season = seasonSelect ? seasonSelect.value : "Autumn";

  // 1. Fetch available dates for this specific season & year
  const resDates = await fetch(`${API_BASE}/api/dates?season=${encodeURIComponent(season)}&year=${year}`);
  const dataDates = await resDates.json();

  dateSelect.innerHTML = "";
  if (dataDates.dates && dataDates.dates.length > 0) {
    dataDates.dates.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d;
      opt.textContent = d;
      dateSelect.appendChild(opt);
    });

    // Select a relevant date (e.g. Diwali date for Autumn 2024 if present, else middle day)
    if (year === 2024 && season === "Autumn" && dataDates.dates.includes("2024-11-01")) {
      dateSelect.value = "2024-11-01";
    } else {
      dateSelect.value = dataDates.dates[Math.floor(dataDates.dates.length / 2)];
    }
  }

  // 2. Fetch Causal Effects and Diurnal HTE for this specific season & year
  const resCausal = await fetch(`${API_BASE}/api/causal/${encodeURIComponent(season)}?year=${year}`);
  const dataCausal = await resCausal.json();

  if (dataCausal.ate) {
    const t = dataCausal.ate.temp;
    if (t && betaTempValueEl) {
      betaTempValueEl.innerHTML = formatEffect(t.effect_value, "MW / °C");
      tempCiEl.textContent = formatCi(t.ci_lower, t.ci_upper);
    }
    const rh = dataCausal.ate.rh;
    if (rh && betaRhValueEl) {
      betaRhValueEl.innerHTML = formatEffect(rh.effect_value, "MW / %");
      rhCiEl.textContent = formatCi(rh.ci_lower, rh.ci_upper);
    }
    const fest = dataCausal.ate.festival;
    if (fest && betaFestValueEl) {
      betaFestValueEl.innerHTML = formatEffect(fest.effect_value, "MW");
      festCiEl.textContent = formatCi(fest.ci_lower, fest.ci_upper);
    }
  }

  // 3. Fetch SHAP Feature Importances
  try {
    const resXai = await fetch(`${API_BASE}/api/xai/${encodeURIComponent(season)}`);
    const dataXai = await resXai.json();
    if (dataXai.shap_features && shapChart) {
      shapChart.data.labels = dataXai.shap_features.map((f) => f.feature);
      shapChart.data.datasets[0].data = dataXai.shap_features.map((f) => f.importance);
      shapChart.update();
    }
  } catch (err) {
    console.error("SHAP features error:", err);
  }

  await handleDateChange();
}

async function handleDateChange() {
  const dateStr = dateSelect.value;
  if (!dateStr) return;

  updateContextBadge();

  // 1. Fetch Day Curve
  const resDay = await fetch(`${API_BASE}/api/day/${dateStr}`);
  currentDayData = await resDay.json();

  dayMeanLoadEl.textContent = `${currentDayData.mean_load.toFixed(1)} MW`;
  dayPeakLoadEl.textContent = `${currentDayData.peak_load.toFixed(1)} MW`;
  dayMeanTempEl.textContent = `${currentDayData.mean_temp.toFixed(1)} °C`;

  // 2. Fetch Day-Specific 24-Hour Diurnal HTE (dynamic directly from SQLite load_data)
  try {
    const resHte = await fetch(`${API_BASE}/api/hte/day/${dateStr}`);
    const dataHte = await resHte.json();
    currentDayHteData = dataHte.hourly_hte || [];
    renderHteChart(dateStr);
  } catch (err) {
    console.error("Failed to load day diurnal HTE:", err);
  }

  // 3. Fetch DTW Top Matches
  dtwMatchesList.innerHTML = `<div class="loading-spinner">Searching nearest historical days...</div>`;
  const resDtw = await fetch(`${API_BASE}/api/dtw/${dateStr}`);
  const dataDtw = await resDtw.json();
  currentDtwMatches = dataDtw.matches || [];

  renderDtwList();
  renderLoadCurve();
}

function renderHteChart(dateStr) {
  if (!hteChart) return;
  const targetDate = dateStr || (dateSelect ? dateSelect.value : "");
  if (hteDateBadge && targetDate) hteDateBadge.textContent = targetDate;
  if (hteDateDisplay && targetDate) hteDateDisplay.textContent = targetDate;

  if (!currentDayHteData || currentDayHteData.length === 0) {
    hteChart.data.datasets = [];
    hteChart.update();
    return;
  }

  const hours = currentDayHteData.map((d) => `${d.hour}:00`);
  hteChart.data.labels = hours;

  if (hteViewMode === "temp") {
    hteChart.data.datasets = [
      {
        label: "Temperature Effect (MW/°C)",
        data: currentDayHteData.map((d) => d.temp_hte),
        borderColor: "#f59e0b",
        backgroundColor: "rgba(245, 158, 11, 0.15)",
        fill: true,
        tension: 0.35,
        borderWidth: 2.5,
        pointStyle: "circle",
        pointRadius: 4,
        pointHoverRadius: 6
      }
    ];
  } else {
    // All 6 treatment drivers mirroring sociowinter_v2.ipynb Cell 13
    hteChart.data.datasets = [
      {
        label: "Temperature",
        data: currentDayHteData.map((d) => d.temp_hte),
        borderColor: "#f59e0b",
        backgroundColor: "#f59e0b",
        fill: false,
        tension: 0.25,
        borderWidth: 2,
        pointStyle: "circle",
        pointRadius: 3.5
      },
      {
        label: "Relative Humidity",
        data: currentDayHteData.map((d) => d.rh_hte),
        borderColor: "#06b6d4",
        backgroundColor: "#06b6d4",
        fill: false,
        tension: 0.25,
        borderWidth: 2,
        pointStyle: "rect",
        pointRadius: 3.5
      },
      {
        label: "Weekend",
        data: currentDayHteData.map((d) => d.weekend_hte),
        borderColor: "#8b5cf6",
        backgroundColor: "#8b5cf6",
        fill: false,
        tension: 0.25,
        borderWidth: 2,
        pointStyle: "triangle",
        pointRadius: 4
      },
      {
        label: "Holiday",
        data: currentDayHteData.map((d) => d.holiday_hte),
        borderColor: "#ec4899",
        backgroundColor: "#ec4899",
        fill: false,
        tension: 0.25,
        borderWidth: 2,
        pointStyle: "rectRot",
        pointRadius: 4
      },
      {
        label: "Festival",
        data: currentDayHteData.map((d) => d.festival_hte),
        borderColor: "#10b981",
        backgroundColor: "#10b981",
        fill: false,
        tension: 0.25,
        borderWidth: 2,
        pointStyle: "crossRot",
        pointRadius: 4
      },
      {
        label: "Office Hours",
        data: currentDayHteData.map((d) => d.office_hte),
        borderColor: "#3b82f6",
        backgroundColor: "#3b82f6",
        fill: false,
        tension: 0.25,
        borderWidth: 2,
        pointStyle: "star",
        pointRadius: 4
      }
    ];
  }

  hteChart.update();
}

function renderDtwList() {
  dtwMatchesList.innerHTML = "";
  if (!currentDtwMatches || currentDtwMatches.length === 0) {
    dtwMatchesList.innerHTML = `<p class="disclaimer-text">No prior dates match temporal mask filter.</p>`;
    return;
  }

  currentDtwMatches.forEach((m) => {
    const item = document.createElement("div");
    item.className = "match-item";
    item.innerHTML = `
      <div class="match-item-top">
        <span class="match-rank">#${m.rank} ${m.historical_date}</span>
        <span class="match-dist">dist: ${m.distance}</span>
      </div>
      <div class="match-metrics">
        <span>Mean: ${m.historical_mean_load.toFixed(1)} MW</span>
        <span>Peak: ${m.historical_peak_load.toFixed(1)} MW</span>
      </div>
    `;
    dtwMatchesList.appendChild(item);
  });
}

function renderLoadCurve() {
  if (!currentDayData) return;

  const isDark = document.body.classList.contains("dark-theme");
  const datasets = [
    {
      label: `Observed Load (${currentDayData.date})`,
      data: currentDayData.raw_load,
      borderColor: isDark ? "#10b981" : "#059669",
      backgroundColor: isDark ? "rgba(16, 185, 129, 0.2)" : "rgba(16, 185, 129, 0.12)",
      fill: true,
      borderWidth: 2.5,
      tension: 0.35,
      pointRadius: 0
    }
  ];

  if (showDtwOverlay && currentDtwMatches) {
    const colors = ["#2563eb", "#d97706", "#7c3aed"];
    currentDtwMatches.forEach((m, idx) => {
      datasets.push({
        label: `DTW #${m.rank}: ${m.historical_date}`,
        data: m.historical_curve,
        borderColor: colors[idx % colors.length],
        borderWidth: 1.5,
        borderDash: [5, 5],
        fill: false,
        tension: 0.35,
        pointRadius: 0
      });
    });
  }

  loadCurveChart.data.datasets = datasets;
  loadCurveChart.update();
}

async function executeNlQuery() {
  const q = nlQueryInput.value.trim();
  if (!q) return;

  runQueryBtn.disabled = true;
  runQueryBtn.textContent = "Running...";

  try {
    const res = await fetch(`${API_BASE}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q })
    });
    const data = await res.json();

    sqlPreviewCode.textContent = data.sql || "N/A";
    queryAnswerVal.textContent = data.value !== null ? `${data.value} ${data.unit}` : "No match";
    querySampleVal.textContent = `${data.sample_count} intervals`;
  } catch (err) {
    sqlPreviewCode.textContent = `Error: ${err.message}`;
  } finally {
    runQueryBtn.disabled = false;
    runQueryBtn.textContent = "Execute";
  }
}

// =============================================================================
// Causal AI Chatbot: Multi-turn State, SQLite Persistence, and UI Rendering
// =============================================================================

function scrollToBottom() {
  if (chatMessagesThread) {
    chatMessagesThread.scrollTop = chatMessagesThread.scrollHeight;
  }
}

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function formatTime(isoStr) {
  try {
    if (!isoStr) {
      isoStr = new Date().toISOString();
    }
    let normalized = typeof isoStr === "string" ? isoStr.trim() : "";
    // If SQLite stored UTC datetime "YYYY-MM-DD HH:MM:SS" without Z, append Z for UTC parsing
    if (/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(normalized)) {
      normalized = normalized.replace(" ", "T") + "Z";
    }
    const dateObj = new Date(normalized || isoStr);
    const validDate = isNaN(dateObj.getTime()) ? new Date() : dateObj;

    const timeStr = new Intl.DateTimeFormat("en-IN", {
      timeZone: "Asia/Kolkata",
      hour: "2-digit",
      minute: "2-digit",
      hour12: true
    }).format(validDate);

    return timeStr.toUpperCase();
  } catch (e) {
    return "";
  }
}

function evidenceKeysSummary(ev) {
  if (!ev) return "";
  const parts = [];
  if (ev.season_causal_ate || ev.causal_ate) parts.push("EconML ATE");
  if (ev.hourly_hte) parts.push("Diurnal HTE");
  if (ev.dtw_matches && ev.dtw_matches.length > 0) parts.push("DTW Matches");
  if (ev.sql_executed) parts.push("SQL Execution");
  return parts.length > 0 ? parts.join(" • ") : "Grounded Evidence";
}

function renderWelcomeCard() {
  if (!chatMessagesThread) return;
  chatMessagesThread.innerHTML = `
    <div class="chat-welcome-card" id="chatWelcomeCard">
      <div class="welcome-icon">⚡</div>
      <h4>Interactive Causal AI Reasoning Console</h4>
      <p>Ask any analytical or causal question regarding grid load behavior or anomalous spike root causes.</p>
    </div>
  `;
}

function renderChatMessage(msg, scroll = true) {
  if (!chatMessagesThread) return;

  // Remove welcome card if it exists
  const welcomeCard = document.getElementById("chatWelcomeCard");
  if (welcomeCard) welcomeCard.remove();

  const isUser = msg.role === "user";
  const msgEl = document.createElement("div");
  msgEl.className = `chat-message ${isUser ? "user-message" : "assistant-message"}`;
  if (msg.id) msgEl.setAttribute("data-id", msg.id);

  const timeStr = formatTime(msg.created_at);

  if (isUser) {
    msgEl.innerHTML = `
      <div class="message-meta">
        <span class="sender-name">You</span>
        <span class="message-time">${timeStr}</span>
      </div>
      <div class="message-bubble">
        <div class="message-text">${escapeHtml(msg.content)}</div>
      </div>
      <div class="message-avatar">👤</div>
    `;
  } else {
    let evidenceHtml = "";
    if (msg.evidence && Object.keys(msg.evidence).length > 0) {
      const summaryLabel = evidenceKeysSummary(msg.evidence);
      evidenceHtml = `
        <details class="evidence-accordion">
          <summary class="evidence-summary">
            <span>Evidence Packet (${escapeHtml(summaryLabel)})</span>
            <span style="font-size: 0.72rem; color: #818cf8;">Inspect JSON ▾</span>
          </summary>
          <div class="evidence-body">
            <pre>${escapeHtml(JSON.stringify(msg.evidence, null, 2))}</pre>
          </div>
        </details>
      `;
    }

    msgEl.innerHTML = `
      <div class="message-avatar">⚡</div>
      <div class="message-bubble">
        <div class="message-meta">
          <span class="sender-name">Causal AI Agent</span>
          <span class="message-time">${timeStr}</span>
        </div>
        <div class="message-text">
          ${renderMarkdown(msg.content)}
        </div>
        ${evidenceHtml}
      </div>
    `;
  }

  chatMessagesThread.appendChild(msgEl);
  if (scroll) scrollToBottom();
}

let typingTimerInterval = null;

function showTypingIndicator(statusText = "Reasoning with gemma-4-e2b...") {
  hideTypingIndicator();
  if (!chatMessagesThread) return;

  const ind = document.createElement("div");
  ind.id = "typingIndicatorEl";
  ind.className = "chat-message assistant-message";
  const startTime = Date.now();

  ind.innerHTML = `
    <div class="message-avatar">⚡</div>
    <div class="typing-bubble">
      <div class="typing-dots">
        <span class="typing-dot"></span>
        <span class="typing-dot"></span>
        <span class="typing-dot"></span>
      </div>
      <span id="typingStatusText">${escapeHtml(statusText)} (1s)</span>
    </div>
  `;
  chatMessagesThread.appendChild(ind);
  scrollToBottom();

  if (typingTimerInterval) clearInterval(typingTimerInterval);
  typingTimerInterval = setInterval(() => {
    const statusEl = document.getElementById("typingStatusText");
    if (statusEl) {
      const elapsed = Math.round((Date.now() - startTime) / 1000);
      statusEl.textContent = `${statusText} (${elapsed}s)`;
    }
  }, 1000);
}

function hideTypingIndicator() {
  if (typingTimerInterval) {
    clearInterval(typingTimerInterval);
    typingTimerInterval = null;
  }
  const el = document.getElementById("typingIndicatorEl");
  if (el) el.remove();
}

async function loadChatHistory() {
  if (!chatMessagesThread) return;
  chatMessagesThread.innerHTML = `<div class="chat-loading" style="padding: 2rem; text-align: center; color: var(--text-dim);"><p>Loading conversation history...</p></div>`;

  try {
    const res = await fetch(`${API_BASE}/api/chat/history?session_id=${encodeURIComponent(currentSessionId)}`);
    const data = await res.json();
    chatMessagesThread.innerHTML = "";

    if (data.messages && data.messages.length > 0) {
      data.messages.forEach((msg) => {
        renderChatMessage(msg, false);
      });
      scrollToBottom();
    } else {
      renderWelcomeCard();
    }
  } catch (err) {
    console.error("Failed to load chat history from SQLite:", err);
    chatMessagesThread.innerHTML = "";
    renderWelcomeCard();
  }
}

function handleNewChat() {
  currentSessionId = "session_" + Date.now();
  localStorage.setItem(CHAT_SESSION_KEY, currentSessionId);
  if (chatMessagesThread) {
    chatMessagesThread.innerHTML = "";
    renderWelcomeCard();
  }
  if (llmPromptInput) {
    llmPromptInput.value = "";
    llmPromptInput.style.height = "auto";
    llmPromptInput.focus();
  }
}

async function handleClearChat() {
  if (!confirm("Are you sure you want to clear this conversation history?")) return;
  try {
    await fetch(`${API_BASE}/api/chat/clear`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: currentSessionId })
    });
    chatMessagesThread.innerHTML = "";
    renderWelcomeCard();
  } catch (err) {
    console.error("Failed to clear chat:", err);
  }
}

async function handleGenerateExplanation() {
  const dateStr = dateSelect ? dateSelect.value : "";
  if (!dateStr) return;

  switchTab("chat");

  const promptText = `Explain load drivers, diurnal HTE sensitivities, and causal impacts for ${dateStr}`;

  // 1. Render User Message immediately
  renderChatMessage({
    role: "user",
    content: promptText,
    date_context: dateStr,
    created_at: new Date().toISOString()
  });

  generateExplanationBtn.disabled = true;
  generateExplanationBtn.innerHTML = `<span>⏳ Synthesizing...</span>`;
  showTypingIndicator(`Synthesizing causal profile for ${dateStr} with gemma-4-e2b...`);

  try {
    const res = await fetch(`${API_BASE}/api/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ date: dateStr, session_id: currentSessionId })
    });
    const data = await res.json();
    hideTypingIndicator();

    if (data.error) {
      renderChatMessage({
        role: "assistant",
        content: `**Error**: ${data.error}`,
        created_at: new Date().toISOString()
      });
    } else {
      renderChatMessage({
        role: "assistant",
        content: data.answer,
        evidence: data.evidence,
        model_name: data.model || "gemma-4-e2b",
        date_context: dateStr,
        created_at: new Date().toISOString()
      });
    }
  } catch (err) {
    hideTypingIndicator();
    // Safety check: if network timeout occurred but SQLite saved the message, retrieve it
    try {
      const histRes = await fetch(`${API_BASE}/api/chat/history?session_id=${encodeURIComponent(currentSessionId)}`);
      const histData = await histRes.json();
      const lastMsg = histData.messages && histData.messages[histData.messages.length - 1];
      if (lastMsg && lastMsg.role === "assistant") {
        renderChatMessage(lastMsg, true);
        return;
      }
    } catch (_) {}

    renderChatMessage({
      role: "assistant",
      content: `**Network Error**: ${err.message}`,
      created_at: new Date().toISOString()
    });
  } finally {
    generateExplanationBtn.disabled = false;
    generateExplanationBtn.innerHTML = `<span>📅 Explain Selected Day</span>`;
  }
}

async function handleUserPrompt() {
  if (!llmPromptInput) return;
  const prompt = llmPromptInput.value.trim();
  if (!prompt) return;

  // Clear input field and reset height
  llmPromptInput.value = "";
  llmPromptInput.style.height = "auto";

  // 1. Render User Message immediately
  renderChatMessage({
    role: "user",
    content: prompt,
    date_context: dateSelect ? dateSelect.value : null,
    season_context: seasonSelect ? seasonSelect.value : null,
    created_at: new Date().toISOString()
  });

  if (askLlmBtn) {
    askLlmBtn.disabled = true;
    askLlmBtn.innerHTML = `<span>⏳ Reasoning...</span>`;
  }
  showTypingIndicator("Thinking");

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: prompt,
        date: dateSelect ? dateSelect.value : undefined,
        season: seasonSelect ? seasonSelect.value : undefined,
        session_id: currentSessionId
      })
    });
    const data = await res.json();
    hideTypingIndicator();

    if (data.error) {
      renderChatMessage({
        role: "assistant",
        content: `**Error**: ${data.error}`,
        created_at: new Date().toISOString()
      });
    } else {
      renderChatMessage({
        role: "assistant",
        content: data.answer,
        evidence: data.evidence,
        model_name: data.model || "gemma-4-e2b",
        date_context: dateSelect ? dateSelect.value : undefined,
        season_context: seasonSelect ? seasonSelect.value : undefined,
        created_at: new Date().toISOString()
      });

      // Synchronize SQL Console preview if SQL was executed
      if (data.sql_executed && sqlPreviewCode) {
        sqlPreviewCode.textContent = data.sql_executed;
        if (queryAnswerVal) {
          queryAnswerVal.textContent =
            data.calculated_value !== null && data.calculated_value !== undefined
              ? `${data.calculated_value} ${data.unit || "MW"}`
              : "Multiple records";
        }
        if (querySampleVal) {
          querySampleVal.textContent = `${data.sample_count || 0} intervals`;
        }
      }
    }
  } catch (err) {
    hideTypingIndicator();
    // Safety check: if network timeout occurred but SQLite saved the message, retrieve it
    try {
      const histRes = await fetch(`${API_BASE}/api/chat/history?session_id=${encodeURIComponent(currentSessionId)}`);
      const histData = await histRes.json();
      const lastMsg = histData.messages && histData.messages[histData.messages.length - 1];
      if (lastMsg && lastMsg.role === "assistant") {
        renderChatMessage(lastMsg, true);
        return;
      }
    } catch (_) {}

    renderChatMessage({
      role: "assistant",
      content: `**Network Error**: ${err.message}`,
      created_at: new Date().toISOString()
    });
  } finally {
    if (askLlmBtn) {
      askLlmBtn.disabled = false;
      askLlmBtn.innerHTML = `<span>⚡ Ask</span>`;
    }
  }
}

function renderMarkdown(md) {
  if (!md) return "";

  // Split into paragraphs / blocks
  const rawParagraphs = md.split(/\n\s*\n/);
  return rawParagraphs
    .map((p) => {
      let trimmed = p.trim();
      if (!trimmed) return "";

      // Headers
      if (trimmed.startsWith("### ")) {
        return `<h4 class="md-h4">${escapeHtml(trimmed.slice(4))}</h4>`;
      }
      if (trimmed.startsWith("## ")) {
        return `<h3 class="md-h3">${escapeHtml(trimmed.slice(3))}</h3>`;
      }
      if (trimmed.startsWith("# ")) {
        return `<h2 class="md-h2">${escapeHtml(trimmed.slice(2))}</h2>`;
      }

      // Check if block consists of list items
      const lines = trimmed.split("\n");
      const isList = lines.every((line) => line.trim().match(/^[-*•]\s+/) || line.trim().match(/^\d+\.\s+/));

      if (isList) {
        const listItemsHtml = lines
          .map((line) => {
            const cleanLine = line.trim().replace(/^[-*•]\s+/, "").replace(/^\d+\.\s+/, "");
            return `<li>${formatInlineMarkdown(cleanLine)}</li>`;
          })
          .join("");
        return `<ul style="margin: 0.4rem 0 0.6rem 1.25rem; padding: 0;">${listItemsHtml}</ul>`;
      }

      // Standard paragraph with inline formatting
      return `<p style="margin-bottom: 0.65rem; line-height: 1.6;">${formatInlineMarkdown(trimmed)}</p>`;
    })
    .join("");
}

function formatInlineMarkdown(text) {
  if (!text) return "";
  let safe = escapeHtml(text);

  // Bold **text**
  safe = safe.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");

  // Italic *text*
  safe = safe.replace(/\*(.*?)\*/g, "<em>$1</em>");

  // Inline `code`
  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");

  // Newlines inside paragraphs
  safe = safe.replace(/\n/g, "<br>");

  return safe;
}

