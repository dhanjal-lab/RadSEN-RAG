// Charts.js v10.0 - Interactive Boxplots & Multi-Metric Stream
const API_BASE_ROOT = `http://${window.location.hostname || 'localhost'}:8000`;
let MASTER_METRICS_DATA = [];
let CURRENT_BENCHMARK_FILTER = 'all';

async function loadBenchmarkCharts() {
    console.log("[Charts] Initializing Interactive Multi-Metric Stream...");

    try {
        // 1. STATIC PLOTS GALLERY
        const assetsRes = await fetch(`${API_BASE_ROOT}/api/assets`, { headers: { 'Authorization': 'Bearer test-token' } });
        const assets = await assetsRes.json();
        const gallery = document.getElementById('static-plots-gallery');
        if (gallery && assets.plots) {
            // Filter out mean comparison, improvement, and specific retrieval plots as requested
            const filteredPlots = assets.plots.filter(p => 
                !p.name.includes('mean_comparison') && 
                !p.name.includes('shot_improvement') &&
                !p.name.includes('03_retrieval') &&
                !p.name.includes('04_retrieval')
            );

            gallery.innerHTML = filteredPlots.map(p => `
                <div class="plot-item">
                    <h4 style="margin-bottom: 1.5rem; font-family: 'Inter', sans-serif; font-size: 0.8rem; font-weight: 800; color: #64748b; text-transform: uppercase; letter-spacing:1px;">${p.name.replace(/_/g, ' ').replace('.png', '')}</h4>
                    <img src="${API_BASE_ROOT}${p.url}?token=test-token" alt="${p.name}" onclick="window.open(this.src)" style="cursor: zoom-in; max-width: 100%;">
                </div>
            `).join('');
        }

        // 2. PARSE MASTER CSV
        const metricsRes = await fetch(`${API_BASE_ROOT}/api/raw_sheet/master_scores_summary.csv`, { headers: { 'Authorization': 'Bearer test-token' } });
        const csvText = await metricsRes.text();
        Papa.parse(csvText, {
            header: true,
            dynamicTyping: true,
            skipEmptyLines: true,
            complete: function(results) {
                MASTER_METRICS_DATA = results.data;
                updateBenchmarkChart(); // Now renders BOXPLOT
                renderBenchmarkTable();
            }
        });

        // 3. RETRIEVAL CURVE
        const recallRes = await fetch(`${API_BASE_ROOT}/api/raw_sheet/final_combined_strategy.csv`, { headers: { 'Authorization': 'Bearer test-token' } });
        if (recallRes.ok) {
            const rText = await recallRes.text();
            Papa.parse(rText, {
                header: true, dynamicTyping: true, skipEmptyLines: true,
                complete: function(rResults) {
                    const rData = rResults.data;
                    const rChartDiv = document.getElementById('recall-chart');
                    if (rChartDiv && rData.length > 0) {
                        rChartDiv.innerHTML = '';
                        Plotly.newPlot(rChartDiv, [{
                            x: rData.map(d => `K=${d.k}`), y: rData.map(d => d.Recall),
                            mode: 'lines+markers', line: { color: '#5A946D', width: 4, shape: 'spline' },
                            marker: { size: 10, color: '#353B48', border: {width:2, color:'white'} },
                            fill: 'tozeroy', fillcolor: 'rgba(90, 148, 109, 0.1)'
                        }], {
                            title: { text: 'Production Retrieval Recall Curve', font: { family: 'Libre Baskerville', size: 20 } },
                            yaxis: { title: 'Recall %', range: [0, 1], gridcolor: '#f1f5f9' },
                            xaxis: { gridcolor: '#f1f5f9' },
                            plot_bgcolor: 'rgba(0,0,0,0)', paper_bgcolor: 'rgba(0,0,0,0)',
                            margin: { t: 80, b: 50, l: 60, r: 20 }
                        }, {responsive: true, displayModeBar: false});
                    }
                }
            });
        }
    } catch (err) { console.error("[Charts] Error:", err); }
}

async function updateBenchmarkChart() {
    const metricKey = document.getElementById('metric-selector').value;
    const chartDiv = document.getElementById('bert-chart');
    if (!chartDiv || MASTER_METRICS_DATA.length === 0) return;

    // Convert metric internal name to lowercase for individual file lookup
    const metricFileMap = {
        'bertscore': 'bert_score',
        'rouge-l': 'rouge_l',
        'bleu': 'bleu',
        'meteor': 'meteor',
        'faithfulness': 'Faithfulness',
        'relevance': 'Relevance'
    };
    const lookupKey = metricFileMap[metricKey] || metricKey;

    console.log(`[Charts] Fetching distribution data for ${metricKey}...`);

    // Group models by name to prepare traces
    const traces = [];
    
    // To make it efficient, we iterate through the Master Summary and fetch corresponding individual CSVs
    const targetModels = MASTER_METRICS_DATA.filter(d => d.Model && d[metricKey] > 0);

    for (const modelRow of targetModels) {
        const modelLabel = modelRow.Model;
        let baseName = "";
        let shotType = "";

        if (modelLabel.includes('_fewshot')) {
            baseName = modelLabel.replace('_fewshot', '');
            shotType = 'fewshot';
        } else if (modelLabel.includes('_zeroshot')) {
            baseName = modelLabel.replace('_zeroshot', '');
            shotType = 'zeroshot';
        } else if (modelLabel.includes('_baseline')) {
            baseName = modelLabel.replace('_baseline', '');
            shotType = 'baseline';
        } else {
            // Fallback for names without clear suffix
            const parts = modelLabel.split('_');
            shotType = parts.pop();
            baseName = parts.join('_');
        }
        
        const individualFile = `individual_metrics/${baseName}_${shotType}_individual_metrics.csv`;
        
        try {
            const res = await fetch(`${API_BASE_ROOT}/api/raw_sheet/${individualFile}`, { headers: { 'Authorization': 'Bearer test-token' } });
            if (!res.ok) continue;
            const csv = await res.text();
            const points = Papa.parse(csv, {header:true, dynamicTyping:true}).data;
            const values = points.map(p => p[lookupKey]).filter(v => typeof v === 'number');

            if (values.length === 0) continue;

            let color = '#7F8C8D';
            if (shotType === 'fewshot') color = '#5A946D';
            if (shotType === 'zeroshot') color = '#353B48';

            traces.push({
                y: values,
                type: 'box',
                name: modelLabel.replace(/_/g, ' '),
                boxpoints: 'all',
                jitter: 0.3,
                pointpos: -1.8,
                marker: { size: 2, color: 'rgba(0,0,0,0.3)' },
                line: { width: 1 },
                fillcolor: color,
                opacity: 0.7
            });
        } catch (e) { console.warn(`[Charts] Could not load individual data for ${modelLabel}`); }
    }

    const isZeroOne = ['bertscore', 'rouge-l', 'faithfulness', 'relevance', 'bleu', 'meteor'].includes(metricKey);
    const layout = {
        title: { text: `Statistical Distribution: ${metricKey}`, font: { family: 'Libre Baskerville', size: 20 } },
        yaxis: { title: 'Score', range: isZeroOne ? [0, 1] : [0, 10], gridcolor: '#f1f5f9' },
        xaxis: { tickangle: 45, automargin: true },
        plot_bgcolor: 'rgba(0,0,0,0)', paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 80, b: 150, l: 60, r: 20 },
        showlegend: false
    };

    Plotly.newPlot(chartDiv, traces, layout, {responsive: true, displayModeBar: false});
}

function renderBenchmarkTable() {
    const tbody = document.getElementById('benchmark-table-body');
    if (!tbody) return;
    if (!MASTER_METRICS_DATA || MASTER_METRICS_DATA.length === 0) return;

    const uniqueMap = new Map();
    MASTER_METRICS_DATA.forEach(row => {
        if (!row.Model) return;
        const name = String(row.Model).toLowerCase();
        if (CURRENT_BENCHMARK_FILTER !== 'all' && !name.includes(CURRENT_BENCHMARK_FILTER)) return;
        uniqueMap.set(row.Model, row);
    });

    const displayData = Array.from(uniqueMap.values())
        .sort((a, b) => (b.bertscore || 0) - (a.bertscore || 0));

    tbody.innerHTML = displayData.map(row => {
        const name = String(row.Model).toLowerCase();
        let badgeColor = '#7F8C8D'; let badgeText = 'Baseline';
        if (name.includes('fewshot')) { badgeColor = '#5A946D'; badgeText = 'Fewshot'; }
        else if (name.includes('zeroshot')) { badgeColor = '#353B48'; badgeText = 'Zeroshot'; }

        const format = (val) => (val !== null && val !== undefined && !isNaN(val) && val !== 0) ? parseFloat(val).toFixed(3) : '-';
        const formatJudge = (val) => (val !== null && val !== undefined && !isNaN(val) && val !== 0) ? parseFloat(val).toFixed(2) : '-';

        return `
            <tr style="border-bottom: 1px solid var(--border); transition: background 0.2s;" onmouseover="this.style.background='#fcfcfc'" onmouseout="this.style.background='transparent'">
                <td style="padding: 1.2rem; text-align: left;">
                    <div style="font-weight: 700; color: var(--primary); margin-bottom: 4px; font-size: 0.95rem;">${String(row.Model).replace(/_/g, ' ')}</div>
                    <span style="font-size: 0.6rem; padding: 2px 8px; border-radius: 4px; color: white; background: ${badgeColor}; font-weight: 800; text-transform: uppercase; letter-spacing: 0.5px;">${badgeText}</span>
                </td>
                <td style="padding: 1.2rem; text-align: center; font-weight: 700; background: rgba(90, 148, 109, 0.03);">${format(row.bertscore)}</td>
                <td style="padding: 1.2rem; text-align: center; color: var(--accent); font-weight: 700;">${formatJudge(row.correctness)}</td>
                <td style="padding: 1.2rem; text-align: center;">${format(row.faithfulness)}</td>
                <td style="padding: 1.2rem; text-align: center;">${format(row.relevance)}</td>
                <td style="padding: 1.2rem; text-align: center;">${format(row['rouge-l'])}</td>
                <td style="padding: 1.2rem; text-align: center;">${format(row.bleu)}</td>
                <td style="padding: 1.2rem; text-align: center;">${format(row.meteor)}</td>
            </tr>
        `;
    }).join('');
}

function switchBenchmarkTab(filter, btn) {
    CURRENT_BENCHMARK_FILTER = filter;
    document.querySelectorAll('.benchmark-tab').forEach(b => {
        b.style.background = 'white';
        b.style.boxShadow = 'none';
        b.style.borderColor = 'var(--border)';
    });
    btn.style.background = '#f8fafc';
    btn.style.boxShadow = 'inset 0 2px 4px rgba(0,0,0,0.05)';
    btn.style.borderColor = 'var(--primary)';
    renderBenchmarkTable();
}

document.addEventListener('DOMContentLoaded', loadBenchmarkCharts);
window.updateBenchmarkChart = updateBenchmarkChart;
window.switchBenchmarkTab = switchBenchmarkTab;
