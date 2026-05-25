/* CryptoVision Premium JS Client Application */

document.addEventListener("DOMContentLoaded", () => {
    // --- Application State ---
    const state = {
        activeCoin: "bitcoin",
        historicalData: null,
        forecastData: null,
        marketData: null,
        activeModels: {
            lstm: true,
            random_forest: true,
            linear_regression: true
        },
        overlays: {
            sma: false,
            rsi: false
        },
        isTraining: false,
        pollIntervalId: null
    };

    // --- DOM Elements ---
    const coinSelector = document.getElementById("coin-selector");
    const retrainBtn = document.getElementById("retrain-btn");
    const trainingToast = document.getElementById("training-toast");
    const trainingToastText = document.getElementById("training-toast-text");
    const chartLoading = document.getElementById("chart-loading");
    
    // Coin Info Elements
    const coinLogo = document.getElementById("coin-logo");
    const coinName = document.getElementById("coin-name");
    const coinSymbol = document.getElementById("coin-symbol");
    const livePrice = document.getElementById("live-price");
    const priceChange24h = document.getElementById("price-change-24h");
    const marketCap = document.getElementById("market-cap");
    const volume24h = document.getElementById("volume-24h");

    // AI Insight Elements
    const signalBadge = document.getElementById("signal-badge");
    const rsiVal = document.getElementById("rsi-val");
    const smaCrossVal = document.getElementById("sma-cross-val");
    const signalDescription = document.getElementById("signal-description");

    // Model Toggles
    const forecastToggles = document.getElementById("forecast-toggles");
    const toggleSmaBtn = document.getElementById("toggle-sma");
    const toggleRsiBtn = document.getElementById("toggle-rsi");

    // --- Initialization ---
    init();

    function init() {
        // Event Listeners
        coinSelector.addEventListener("change", handleCoinChange);
        retrainBtn.addEventListener("click", handleRetrainRequest);
        
        // Model Toggles Event Listeners
        forecastToggles.addEventListener("click", handleModelToggle);
        toggleSmaBtn.addEventListener("click", toggleSmaOverlay);
        toggleRsiBtn.addEventListener("click", toggleRsiSubplot);

        // Initial Data Fetch
        fetchDashboardData(state.activeCoin);
    }

    // --- Event Handlers ---
    
    function handleCoinChange(e) {
        state.activeCoin = e.target.value;
        fetchDashboardData(state.activeCoin);
    }

    function handleModelToggle(e) {
        const btn = e.target.closest(".toggle-btn");
        if (!btn) return;
        
        const model = btn.getAttribute("data-model");
        state.activeModels[model] = !state.activeModels[model];
        
        // Toggle Active Class
        if (state.activeModels[model]) {
            btn.classList.add("active");
        } else {
            btn.classList.remove("active");
        }
        
        // Redraw Chart
        renderChart();
    }

    function toggleSmaOverlay() {
        state.overlays.sma = !state.overlays.sma;
        toggleSmaBtn.classList.toggle("active", state.overlays.sma);
        renderChart();
    }

    function toggleRsiSubplot() {
        state.overlays.rsi = !state.overlays.rsi;
        toggleRsiBtn.classList.toggle("active", state.overlays.rsi);
        renderChart();
    }

    // --- Data Fetching ---

    async function fetchDashboardData(coinId) {
        chartLoading.classList.remove("hidden");
        chartLoading.style.opacity = 1;
        
        try {
            // Check background training status for selected coin on load
            checkTrainingStatus(coinId);
            
            // 1. Fetch Market Data & Metadata
            const marketRes = await fetch(`/api/market/${coinId}`);
            state.marketData = await marketRes.json();
            updateMarketUI();

            // 2. Fetch Historical Price Data
            const histRes = await fetch(`/api/historical/${coinId}`);
            state.historicalData = await histRes.json();

            // 3. Fetch Forecast & Evaluation Metrics
            const forecastRes = await fetch(`/api/forecast/${coinId}`);
            if (forecastRes.status === 404) {
                // Models not trained yet
                state.forecastData = null;
                alert(`Models for ${coinId} are not trained yet. Retraining will start automatically!`);
                handleRetrainRequest();
            } else {
                state.forecastData = await forecastRes.json();
                updateMetricsUI();
                generateAISignals();
            }

            // Render combined interactive chart
            renderChart();

        } catch (error) {
            console.error("Error fetching dashboard data:", error);
        } finally {
            chartLoading.style.opacity = 0;
            setTimeout(() => chartLoading.classList.add("hidden"), 300);
        }
    }

    // --- UI Update Helpers ---

    function updateMarketUI() {
        const md = state.marketData;
        if (!md || md.error) return;

        coinLogo.src = md.image || "https://assets.coingecko.com/coins/images/placeholder/large.png";
        coinName.textContent = md.name;
        coinSymbol.textContent = md.symbol;
        
        // Format live price
        livePrice.textContent = formatCurrency(md.live_price_usd);
        
        // Format 24h change
        const change = md.change_24h_percent;
        priceChange24h.textContent = `${change >= 0 ? '+' : ''}${change.toFixed(2)}%`;
        priceChange24h.className = `change ${change >= 0 ? 'pos' : 'neg'}`;
        priceChange24h.innerHTML = `${change >= 0 ? '<i class="fa-solid fa-caret-up"></i>' : '<i class="fa-solid fa-caret-down"></i>'} ${Math.abs(change).toFixed(2)}%`;

        // Format other metrics
        marketCap.textContent = formatCurrencyCompact(md.market_cap_usd);
        volume24h.textContent = formatCurrencyCompact(md.volume_24h_usd);
    }

    function updateMetricsUI() {
        const fd = state.forecastData;
        if (!fd || !fd.metrics) return;

        const metrics = fd.metrics;
        
        const updateRow = (rowId, key) => {
            const m = metrics[key];
            const row = document.getElementById(rowId);
            if (!row || !m) return;
            
            row.querySelector(".metric-rmse").textContent = m.rmse ? m.rmse.toFixed(4) : "--";
            row.querySelector(".metric-mae").textContent = m.mae ? m.mae.toFixed(4) : "--";
            row.querySelector(".metric-mape").textContent = m.mape ? `${m.mape.toFixed(2)}%` : "--";
            row.querySelector(".metric-r2").textContent = m.r2 ? m.r2.toFixed(3) : "--";
        };

        updateRow("row-lstm", "lstm");
        updateRow("row-rf", "random_forest");
        updateRow("row-lr", "linear_regression");
    }

    // --- Technical Analysis & AI Signals Generator ---
    
    function generateAISignals() {
        const hd = state.historicalData;
        if (!hd || !hd.prices) return;

        const prices = hd.prices;
        const rsiList = hd.rsi_14;
        const sma20List = hd.sma_20;
        const sma50List = hd.sma_50;
        
        if (!rsiList || rsiList.length === 0) return;

        // Extract latest values
        const lastRsi = rsiList[rsiList.length - 1];
        const lastSma20 = sma20List[sma20List.length - 1];
        const lastSma50 = sma50List[sma50List.length - 1];
        const lastPrice = prices[prices.length - 1];

        // 1. RSI Indicator Mapping
        rsiVal.textContent = lastRsi.toFixed(1);
        let rsiText = "Neutral";
        if (lastRsi < 30) rsiText = "Oversold";
        else if (lastRsi > 70) rsiText = "Overbought";

        // 2. SMA Golden/Death Cross Mapping
        let smaText = "Neutral";
        if (lastSma20 > lastSma50) {
            smaText = "Bullish Cross";
            smaCrossVal.textContent = "Golden Cross";
            smaCrossVal.style.color = "var(--color-green)";
        } else {
            smaText = "Bearish Cross";
            smaCrossVal.textContent = "Death Cross";
            smaCrossVal.style.color = "var(--color-red)";
        }

        // 3. Combined AI Signal Heuristics
        let finalSignal = "HOLD";
        let signalClass = "signal-hold";
        let description = "";

        if (lastRsi < 30) {
            finalSignal = "STRONG BUY";
            signalClass = "signal-buy";
            description = `RSI is heavily oversold at ${lastRsi.toFixed(1)}, flagging a strong technical discount. The asset is ripe for a high-probability bullish trend reversal.`;
        } else if (lastRsi > 70) {
            finalSignal = "STRONG SELL";
            signalClass = "signal-sell";
            description = `RSI is overbought at ${lastRsi.toFixed(1)}, indicating extreme market saturation. Consider harvesting profits as minor corrective consolidation is expected.`;
        } else {
            // Rely on Moving Average Crossover Trend
            if (lastSma20 > lastSma50) {
                finalSignal = "BUY";
                signalClass = "signal-buy";
                description = `Moving averages are showing a Golden Cross (SMA 20 > SMA 50). Momentum is upwardly biased. Technical indicators suggest entering dynamic long positions.`;
            } else {
                finalSignal = "SELL";
                signalClass = "signal-sell";
                description = `The technical layout displays a Death Cross structure (SMA 20 < SMA 50). Short-term market structure remains bearish. Technical guidelines suggest caution or shorting.`;
            }
        }

        // Update UI Insights
        signalBadge.textContent = finalSignal;
        signalBadge.className = `signal-text ${signalClass}`;
        signalDescription.textContent = description;

        // Draw matching gauge pointer in conic gradient
        const gaugeWrapper = document.querySelector(".gauge-wrapper");
        if (gaugeWrapper) {
            let degree = 180; // default Hold
            if (finalSignal.includes("BUY")) {
                degree = finalSignal.includes("STRONG") ? 300 : 240;
            } else if (finalSignal.includes("SELL")) {
                degree = finalSignal.includes("STRONG") ? 60 : 120;
            }
            // Rotate circular backdrop pointer
            gaugeWrapper.style.transform = `rotate(${degree - 180}deg)`;
            signalBadge.parentElement.style.transform = `rotate(${180 - degree}deg)`; // counter-rotate label text to keep it straight!
        }
    }

    // --- Advanced Multi-Model Chart Rendering via Plotly.js ---

    function renderChart() {
        const hd = state.historicalData;
        const fd = state.forecastData;

        if (!hd || !hd.prices) return;

        const dataTraces = [];

        // 1. Historical Close Prices Trace
        const histDates = hd.dates;
        const histPrices = hd.prices;

        dataTraces.push({
            x: histDates,
            y: histPrices,
            name: `${state.marketData.symbol} Price`,
            type: 'scatter',
            mode: 'lines',
            line: {
                color: 'rgba(255, 255, 255, 0.75)',
                width: 2.2
            },
            yaxis: 'y1'
        });

        // 2. SMA Indicators Traces (If active)
        if (state.overlays.sma && hd.sma_20 && hd.sma_50) {
            dataTraces.push({
                x: histDates,
                y: hd.sma_20,
                name: 'SMA 20',
                type: 'scatter',
                mode: 'lines',
                line: {
                    color: 'rgba(0, 242, 254, 0.5)',
                    width: 1.5,
                    dash: 'dot'
                },
                yaxis: 'y1'
            });
            dataTraces.push({
                x: histDates,
                y: hd.sma_50,
                name: 'SMA 50',
                type: 'scatter',
                mode: 'lines',
                line: {
                    color: 'rgba(255, 61, 0, 0.5)',
                    width: 1.5,
                    dash: 'dot'
                },
                yaxis: 'y1'
            });
        }

        // 3. Forecast Traces (Overlaying from last price)
        if (fd && fd.forecast) {
            const f = fd.forecast;
            const forecastDates = f.dates;
            
            // Anchor forecasts precisely to the last historical price point
            const anchorDate = histDates[histDates.length - 1];
            const anchorPrice = histPrices[histPrices.length - 1];
            
            const alignDates = [anchorDate, ...forecastDates];

            // A. LSTM Trace
            if (state.activeModels.lstm && f.lstm) {
                dataTraces.push({
                    x: alignDates,
                    y: [anchorPrice, ...f.lstm.30_day],
                    name: 'LSTM Forecast',
                    type: 'scatter',
                    mode: 'lines',
                    line: {
                        color: 'var(--color-purple)',
                        width: 3.5,
                        shadowColor: 'var(--color-purple)',
                        shadowBlur: 10
                    },
                    yaxis: 'y1'
                });
            }

            // B. Random Forest Trace
            if (state.activeModels.random_forest && f.random_forest) {
                dataTraces.push({
                    x: alignDates,
                    y: [anchorPrice, ...f.random_forest.30_day],
                    name: 'Random Forest',
                    type: 'scatter',
                    mode: 'lines',
                    line: {
                        color: 'var(--color-yellow)',
                        width: 2,
                        dash: 'dash'
                    },
                    yaxis: 'y1'
                });
            }

            // C. Linear Regression Trace
            if (state.activeModels.linear_regression && f.linear_regression) {
                dataTraces.push({
                    x: alignDates,
                    y: [anchorPrice, ...f.linear_regression.30_day],
                    name: 'Linear Regression',
                    type: 'scatter',
                    mode: 'lines',
                    line: {
                        color: 'var(--color-blue)',
                        width: 2,
                        dash: 'dashdot'
                    },
                    yaxis: 'y1'
                });
            }
        }

        // 4. RSI Indicator Subplot (If active)
        if (state.overlays.rsi && hd.rsi_14) {
            dataTraces.push({
                x: histDates,
                y: hd.rsi_14,
                name: 'RSI 14',
                type: 'scatter',
                mode: 'lines',
                line: {
                    color: 'var(--color-green)',
                    width: 1.5
                },
                yaxis: 'y2'
            });
        }

        // Layout Configuration
        const hasRsi = state.overlays.rsi;
        
        const layout = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: {
                family: 'Inter, sans-serif',
                color: 'var(--text-muted)'
            },
            margin: { t: 20, r: 20, b: 40, l: 60 },
            showlegend: true,
            legend: {
                orientation: 'h',
                x: 0,
                y: 1.1,
                font: { color: 'var(--text-primary)', size: 10 }
            },
            hovermode: 'x unified',
            hoverlabel: {
                bgcolor: 'rgba(15, 12, 27, 0.95)',
                bordercolor: 'rgba(255,255,255,0.08)',
                font: { color: 'var(--text-primary)' }
            },
            xaxis: {
                gridcolor: 'rgba(255,255,255,0.03)',
                linecolor: 'rgba(255,255,255,0.05)',
                zeroline: false,
                rangeslider: { visible: false },
                type: 'date'
            },
            yaxis: {
                title: { text: 'Price (USD)', font: { size: 11, color: 'var(--text-muted)' } },
                gridcolor: 'rgba(255,255,255,0.03)',
                linecolor: 'rgba(255,255,255,0.05)',
                zeroline: false,
                domain: hasRsi ? [0.3, 1] : [0, 1]
            }
        };

        if (hasRsi) {
            // Configure dual y-axis for RSI subplots
            layout.yaxis2 = {
                title: { text: 'RSI', font: { size: 11, color: 'var(--text-muted)' } },
                gridcolor: 'rgba(255,255,255,0.03)',
                linecolor: 'rgba(255,255,255,0.05)',
                zeroline: false,
                domain: [0, 0.22],
                range: [10, 90],
                // Add indicator limits at 30 and 70
                shapes: [
                    {
                        type: 'line',
                        yref: 'y2',
                        y0: 30, y1: 30,
                        xref: 'paper',
                        x0: 0, x1: 1,
                        line: { color: 'rgba(0, 230, 118, 0.25)', width: 1, dash: 'dash' }
                    },
                    {
                        type: 'line',
                        yref: 'y2',
                        y0: 70, y1: 70,
                        xref: 'paper',
                        x0: 0, x1: 1,
                        line: { color: 'rgba(255, 61, 0, 0.25)', width: 1, dash: 'dash' }
                    }
                ]
            };
        }

        const config = {
            responsive: true,
            displayModeBar: false
        };

        Plotly.newPlot('price-chart', dataTraces, layout, config);
    }

    // --- Asynchronous Model Retraining Manager ---

    async function handleRetrainRequest() {
        if (state.isTraining) return;
        
        const coinId = state.activeCoin;
        
        // Disable retrain button to prevent overlapping requests
        retrainBtn.disabled = true;
        retrainBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Triggering...`;

        try {
            const res = await fetch(`/api/train/${coinId}`, { method: "POST" });
            const data = await res.json();
            
            if (data.status === "training_started" || data.status === "already_training") {
                state.isTraining = true;
                
                // Show Glassmorphic Banner
                trainingToastText.textContent = `Retraining ML models for ${coinId.toUpperCase()} in the background...`;
                trainingToast.className = "training-toast";
                trainingToast.classList.remove("hidden");
                
                // Start status polling
                startStatusPolling(coinId);
            }
        } catch (error) {
            console.error("Error triggering training:", error);
            resetRetrainUI();
        }
    }

    function startStatusPolling(coinId) {
        if (state.pollIntervalId) clearInterval(state.pollIntervalId);
        
        state.pollIntervalId = setInterval(async () => {
            try {
                const res = await fetch(`/api/train/status/${coinId}`);
                const data = await res.json();
                
                if (data.status === "success") {
                    clearInterval(state.pollIntervalId);
                    
                    // Show success banner state
                    trainingToast.classList.add("success");
                    trainingToastText.innerHTML = `<i class="fa-solid fa-circle-check text-green"></i> Training complete! Refreshing predictions...`;
                    
                    // Reset training state
                    state.isTraining = false;
                    resetRetrainUI();
                    
                    // Reload UI data with newly trained models
                    setTimeout(() => {
                        trainingToast.style.opacity = 0;
                        setTimeout(() => {
                            trainingToast.classList.add("hidden");
                            fetchDashboardData(coinId);
                        }, 300);
                    }, 2000);
                    
                } else if (data.status === "failed") {
                    clearInterval(state.pollIntervalId);
                    
                    // Show failure banner state
                    trainingToast.classList.add("failed");
                    trainingToastText.innerHTML = `<i class="fa-solid fa-circle-xmark text-red"></i> Training failed: ${data.error || "System Error"}`;
                    
                    state.isTraining = false;
                    resetRetrainUI();
                    
                    setTimeout(() => {
                        trainingToast.style.opacity = 0;
                        setTimeout(() => trainingToast.classList.add("hidden"), 300);
                    }, 4000);
                }
            } catch (error) {
                console.error("Error polling training status:", error);
            }
        }, 2000); // Poll every 2 seconds
    }

    async function checkTrainingStatus(coinId) {
        try {
            const res = await fetch(`/api/train/status/${coinId}`);
            const data = await res.json();
            
            if (data.status === "training") {
                state.isTraining = true;
                retrainBtn.disabled = true;
                retrainBtn.innerHTML = `<i class="fa-solid fa-arrows-rotate fa-spin"></i> Training...`;
                
                trainingToastText.textContent = `Retraining ML models for ${coinId.toUpperCase()} in the background...`;
                trainingToast.className = "training-toast";
                trainingToast.classList.remove("hidden");
                
                startStatusPolling(coinId);
            } else {
                resetRetrainUI();
            }
        } catch (error) {
            console.error("Error checking training status:", error);
        }
    }

    function resetRetrainUI() {
        retrainBtn.disabled = false;
        retrainBtn.innerHTML = `<i class="fa-solid fa-arrows-rotate"></i> Retrain Models`;
    }

    // --- Formatting Helper Utilities ---

    function formatCurrency(val) {
        if (val === undefined || val === null) return "--";
        const formatOptions = {
            style: 'currency',
            currency: 'USD',
            minimumFractionDigits: val < 1 ? 4 : 2,
            maximumFractionDigits: val < 1 ? 4 : 2
        };
        return new Intl.NumberFormat('en-US', formatOptions).format(val);
    }

    function formatCurrencyCompact(val) {
        if (val === undefined || val === null) return "--";
        const formatOptions = {
            style: 'currency',
            currency: 'USD',
            notation: 'compact',
            compactDisplay: 'short'
        };
        return new Intl.NumberFormat('en-US', formatOptions).format(val);
    }
});
