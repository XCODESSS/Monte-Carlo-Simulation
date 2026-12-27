/* ═══════════════════════════════════════════════════════════════════
   MC TERMINAL — Monte Carlo Simulation Engine & UI
   Pure JavaScript — No dependencies
   ═══════════════════════════════════════════════════════════════════ */

// ── Utility: Normal random via Box-Muller ─────────────────────────
function randNormal() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// ── Utility: Student-t random via ratio of uniforms ───────────────
function randStudentT(df) {
    const normal = randNormal();
    let chiSq = 0;
    for (let i = 0; i < df; i++) {
        const n = randNormal();
        chiSq += n * n;
    }
    return normal / Math.sqrt(chiSq / df);
}

// ── Monte Carlo GBM Simulation (Normal) ──────────────────────────
function runMonteCarlo(startPrice, mu, sigma, numDays, numSims) {
    const dt = 1;
    const drift = mu * dt; // mu is the mean LOG return, so no -sigma^2/2 term
    const diffCoeff = sigma * Math.sqrt(dt);
    const paths = new Array(numSims);

    for (let i = 0; i < numSims; i++) {
        paths[i] = new Float64Array(numDays + 1);
        paths[i][0] = startPrice;
        let cumLog = 0;
        for (let d = 1; d <= numDays; d++) {
            cumLog += drift + diffCoeff * randNormal();
            paths[i][d] = startPrice * Math.exp(cumLog);
        }
    }
    return paths;
}

// ── Monte Carlo GBM Simulation (Student-t) ────────────────────────
function runMonteCarloStudentT(startPrice, mu, sigma, numDays, numSims, df) {
    const dt = 1;
    const drift = mu * dt; // mu is the mean LOG return, so no -sigma^2/2 term
    const diffCoeff = sigma * Math.sqrt(dt);
    const scaleFactor = Math.sqrt(df / (df - 2));
    const paths = new Array(numSims);

    for (let i = 0; i < numSims; i++) {
        paths[i] = new Float64Array(numDays + 1);
        paths[i][0] = startPrice;
        let cumLog = 0;
        for (let d = 1; d <= numDays; d++) {
            const shock = randStudentT(df) / scaleFactor;
            cumLog += drift + diffCoeff * shock;
            paths[i][d] = startPrice * Math.exp(cumLog);
        }
    }
    return paths;
}

// ── Calculate Risk Metrics ────────────────────────────────────────
function calculateMetrics(paths, startPrice, mu, sigma, numDays) {
    const numSims = paths.length;
    const finals = new Float64Array(numSims);
    for (let i = 0; i < numSims; i++) {
        finals[i] = paths[i][numDays];
    }

    const sorted = Array.from(finals).sort((a, b) => a - b);
    const p = (pct) => sorted[Math.floor(pct / 100 * sorted.length)];

    const mean = finals.reduce((s, v) => s + v, 0) / numSims;
    const lb = p(5);
    const ub = p(95);

    const var95 = startPrice - lb;
    const var99 = startPrice - p(1);

    const logReturn = Math.log(mean / startPrice);
    const annReturn = logReturn * (252 / numDays);
    const annVol = sigma * Math.sqrt(252);
    const riskFree = 0.05;
    const sharpePost = annVol !== 0 ? (annReturn - riskFree) / annVol : 0;
    const dailyRf = riskFree / 252;
    const sharpeAnte = sigma !== 0 ? (mu - dailyRf) / sigma * Math.sqrt(252) : 0;

    let profitCount = 0, lossCount = 0, sumGain = 0, sumLoss = 0, gainCount = 0, lossRealCount = 0;
    for (let i = 0; i < numSims; i++) {
        const ret = (finals[i] - startPrice) / startPrice;
        if (finals[i] > startPrice) { profitCount++; sumGain += ret; gainCount++; }
        else if (finals[i] < startPrice) { lossCount++; sumLoss += ret; lossRealCount++; }
    }

    return {
        meanFinalPrice: mean,
        lowerBound: lb,
        upperBound: ub,
        var95: var95,
        var99: var99,
        sharpePost: sharpePost,
        sharpeAnte: sharpeAnte,
        probProfit: (profitCount / numSims) * 100,
        probLoss: (lossCount / numSims) * 100,
        avgGain: gainCount > 0 ? sumGain / gainCount : 0,
        avgLoss: lossRealCount > 0 ? sumLoss / lossRealCount : 0,
        finals: sorted
    };
}

// ── Canvas: Draw Price Paths ──────────────────────────────────────
function drawPricePaths(canvas, paths, startPrice, numDays, color, label) {
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    const ml = 70, mr = 20, mt = 20, mb = 35;
    const cw = W - ml - mr;
    const ch = H - mt - mb;

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, W, H);

    const numSims = paths.length;
    const p5 = new Float64Array(numDays + 1);
    const p50 = new Float64Array(numDays + 1);
    const p95 = new Float64Array(numDays + 1);
    let minP = Infinity, maxP = -Infinity;

    for (let d = 0; d <= numDays; d++) {
        const dayPrices = [];
        for (let i = 0; i < numSims; i++) dayPrices.push(paths[i][d]);
        dayPrices.sort((a, b) => a - b);
        p5[d] = dayPrices[Math.floor(0.05 * dayPrices.length)];
        p50[d] = dayPrices[Math.floor(0.50 * dayPrices.length)];
        p95[d] = dayPrices[Math.floor(0.95 * dayPrices.length)];
        if (p5[d] < minP) minP = p5[d];
        if (p95[d] > maxP) maxP = p95[d];
    }

    const padding = (maxP - minP) * 0.1;
    minP -= padding;
    maxP += padding;

    const xScale = (d) => ml + (d / numDays) * cw;
    const yScale = (p) => mt + ch - ((p - minP) / (maxP - minP)) * ch;

    // Grid
    ctx.strokeStyle = '#1a1a2e';
    ctx.lineWidth = 0.5;
    const numGridY = 6;
    for (let i = 0; i <= numGridY; i++) {
        const y = mt + (i / numGridY) * ch;
        ctx.beginPath(); ctx.moveTo(ml, y); ctx.lineTo(ml + cw, y); ctx.stroke();
        const price = maxP - (i / numGridY) * (maxP - minP);
        ctx.fillStyle = '#555';
        ctx.font = '10px "IBM Plex Mono"';
        ctx.textAlign = 'right';
        ctx.fillText('$' + price.toFixed(2), ml - 8, y + 4);
    }
    const numGridX = Math.min(numDays, 8);
    for (let i = 0; i <= numGridX; i++) {
        const d = Math.round((i / numGridX) * numDays);
        const x = xScale(d);
        ctx.beginPath(); ctx.moveTo(x, mt); ctx.lineTo(x, mt + ch); ctx.stroke();
        ctx.fillStyle = '#555';
        ctx.font = '10px "IBM Plex Mono"';
        ctx.textAlign = 'center';
        ctx.fillText('D' + d, x, mt + ch + 15);
    }

    // Draw individual paths — MUCH MORE VISIBLE
    const pathsToDraw = Math.min(200, numSims);
    ctx.globalAlpha = 0.18;
    ctx.strokeStyle = hexToRGBA(color, 0.7);
    ctx.lineWidth = 0.9;
    for (let i = 0; i < pathsToDraw; i++) {
        ctx.beginPath();
        ctx.moveTo(xScale(0), yScale(paths[i][0]));
        const step = Math.max(1, Math.floor(numDays / 200));
        for (let d = step; d <= numDays; d += step) {
            ctx.lineTo(xScale(d), yScale(paths[i][d]));
        }
        if (numDays % step !== 0) ctx.lineTo(xScale(numDays), yScale(paths[i][numDays]));
        ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Confidence band
    ctx.fillStyle = hexToRGBA(color, 0.15);
    ctx.beginPath();
    ctx.moveTo(xScale(0), yScale(p5[0]));
    for (let d = 1; d <= numDays; d++) ctx.lineTo(xScale(d), yScale(p5[d]));
    for (let d = numDays; d >= 0; d--) ctx.lineTo(xScale(d), yScale(p95[d]));
    ctx.closePath();
    ctx.fill();

    // Bound lines
    ctx.strokeStyle = hexToRGBA(color, 0.5);
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(xScale(0), yScale(p5[0]));
    for (let d = 1; d <= numDays; d++) ctx.lineTo(xScale(d), yScale(p5[d]));
    ctx.stroke();
    ctx.beginPath(); ctx.moveTo(xScale(0), yScale(p95[0]));
    for (let d = 1; d <= numDays; d++) ctx.lineTo(xScale(d), yScale(p95[d]));
    ctx.stroke();
    ctx.setLineDash([]);

    // Median line
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.shadowColor = color;
    ctx.shadowBlur = 8;
    ctx.beginPath(); ctx.moveTo(xScale(0), yScale(p50[0]));
    for (let d = 1; d <= numDays; d++) ctx.lineTo(xScale(d), yScale(p50[d]));
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Start price line
    ctx.strokeStyle = 'rgba(255,255,255,0.25)';
    ctx.lineWidth = 1;
    ctx.setLineDash([6, 4]);
    ctx.beginPath(); ctx.moveTo(ml, yScale(startPrice)); ctx.lineTo(ml + cw, yScale(startPrice)); ctx.stroke();
    ctx.setLineDash([]);

    // Label
    if (label) {
        ctx.fillStyle = color;
        ctx.font = 'bold 11px "IBM Plex Mono"';
        ctx.textAlign = 'left';
        ctx.fillText(label, ml + 8, mt + 16);
    }

    // Final marker
    const finalMedian = p50[numDays];
    ctx.beginPath(); ctx.arc(xScale(numDays), yScale(finalMedian), 4, 0, Math.PI * 2);
    ctx.fillStyle = color; ctx.fill();
    ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5; ctx.stroke();
}

// ── Canvas: Draw Distribution Histogram ───────────────────────────
function drawDistribution(canvas, metrics, startPrice, color1, color2, isCompare, metricsCompare) {
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    const ml = 70, mr = 20, mt = 15, mb = 30;
    const cw = W - ml - mr;
    const ch = H - mt - mb;

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, W, H);

    const numBins = 50;
    const finals1 = metrics.finals;

    let allMin = finals1[0];
    let allMax = finals1[finals1.length - 1];
    let finals2 = null;

    if (isCompare && metricsCompare) {
        finals2 = metricsCompare.finals;
        allMin = Math.min(allMin, finals2[0]);
        allMax = Math.max(allMax, finals2[finals2.length - 1]);
    }

    const binWidth = (allMax - allMin) / numBins;
    if (binWidth <= 0) return;

    function buildHist(finals) {
        const bins = new Array(numBins).fill(0);
        for (let i = 0; i < finals.length; i++) {
            let b = Math.floor((finals[i] - allMin) / binWidth);
            if (b >= numBins) b = numBins - 1;
            if (b < 0) b = 0;
            bins[b]++;
        }
        return bins;
    }

    const bins1 = buildHist(finals1);
    let bins2 = null;
    let maxCount = Math.max(...bins1);

    if (finals2) {
        bins2 = buildHist(finals2);
        maxCount = Math.max(maxCount, Math.max(...bins2));
    }

    const hScale = (c) => (c / maxCount) * ch;

    // Grid
    ctx.strokeStyle = '#1a1a2e'; ctx.lineWidth = 0.5;
    for (let i = 0; i <= 4; i++) {
        const y = mt + ch - (i / 4) * ch;
        ctx.beginPath(); ctx.moveTo(ml, y); ctx.lineTo(ml + cw, y); ctx.stroke();
    }
    for (let i = 0; i <= 5; i++) {
        const price = allMin + (i / 5) * (allMax - allMin);
        const x = ml + (i / 5) * cw;
        ctx.fillStyle = '#555';
        ctx.font = '9px "IBM Plex Mono"';
        ctx.textAlign = 'center';
        ctx.fillText('$' + price.toFixed(0), x, mt + ch + 15);
    }

    function drawBars(bins, color, offsetFrac) {
        const barW = (cw / numBins) * 0.85;
        const offset = isCompare ? barW * offsetFrac * 0.5 : 0;
        for (let i = 0; i < numBins; i++) {
            const x = ml + (i / numBins) * cw + offset;
            const h = hScale(bins[i]);
            const binStart = allMin + i * binWidth;
            const isBelowStart = binStart + binWidth / 2 < startPrice;
            ctx.fillStyle = isBelowStart ? hexToRGBA('#FF3D3D', 0.5) : hexToRGBA(color, 0.6);
            ctx.fillRect(x, mt + ch - h, barW, h);
            ctx.strokeStyle = hexToRGBA(color, 0.3);
            ctx.lineWidth = 0.5;
            ctx.strokeRect(x, mt + ch - h, barW, h);
        }
    }

    drawBars(bins1, color1, -0.5);
    if (bins2) drawBars(bins2, color2, 0.5);

    // Start price line
    const spX = ml + ((startPrice - allMin) / (allMax - allMin)) * cw;
    ctx.strokeStyle = 'rgba(255,255,255,0.5)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(spX, mt); ctx.lineTo(spX, mt + ch); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#fff';
    ctx.font = '9px "IBM Plex Mono"';
    ctx.textAlign = 'center';
    ctx.fillText('START', spX, mt + 10);

    // Mean line
    const mX = ml + ((metrics.meanFinalPrice - allMin) / (allMax - allMin)) * cw;
    ctx.strokeStyle = hexToRGBA(color1, 0.8);
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(mX, mt); ctx.lineTo(mX, mt + ch); ctx.stroke();
}

// ── Canvas: Draw Validation Chart ─────────────────────────────────
function drawValidationChart(canvas, results, ticker) {
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    const ml = 70, mr = 30, mt = 25, mb = 40;
    const cw = W - ml - mr;
    const ch = H - mt - mb;

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, W, H);

    if (!results.length) return;

    // Determine price range
    let minP = Infinity, maxP = -Infinity;
    results.forEach(r => {
        minP = Math.min(minP, r.lower, r.actual || Infinity);
        maxP = Math.max(maxP, r.upper, r.actual || -Infinity);
    });
    const pad = (maxP - minP) * 0.15;
    minP -= pad;
    maxP += pad;

    const n = results.length;
    const xScale = (i) => ml + ((i + 0.5) / n) * cw;
    const yScale = (p) => mt + ch - ((p - minP) / (maxP - minP)) * ch;

    // Grid
    ctx.strokeStyle = '#1a1a2e'; ctx.lineWidth = 0.5;
    for (let i = 0; i <= 6; i++) {
        const y = mt + (i / 6) * ch;
        ctx.beginPath(); ctx.moveTo(ml, y); ctx.lineTo(ml + cw, y); ctx.stroke();
        const price = maxP - (i / 6) * (maxP - minP);
        ctx.fillStyle = '#555';
        ctx.font = '10px "IBM Plex Mono"';
        ctx.textAlign = 'right';
        ctx.fillText('$' + price.toFixed(0), ml - 8, y + 4);
    }

    // Draw confidence bands
    const barW = cw / n * 0.4;
    results.forEach((r, i) => {
        const x = xScale(i);
        const yLo = yScale(r.lower);
        const yHi = yScale(r.upper);

        // Band fill
        ctx.fillStyle = hexToRGBA('#FF9900', 0.08);
        ctx.fillRect(x - barW, yHi, barW * 2, yLo - yHi);

        // Band borders
        ctx.strokeStyle = hexToRGBA('#FF9900', 0.5);
        ctx.lineWidth = 1;
        ctx.strokeRect(x - barW, yHi, barW * 2, yLo - yHi);

        // Actual price dot
        if (r.actual !== null) {
            const yA = yScale(r.actual);
            const isHit = r.actual >= r.lower && r.actual <= r.upper;
            ctx.beginPath();
            ctx.arc(x, yA, 5, 0, Math.PI * 2);
            ctx.fillStyle = isHit ? '#00E676' : '#FF3D3D';
            ctx.fill();
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 1.5;
            ctx.stroke();
        }
    });

    // X-axis labels (show a few)
    const labelStep = Math.max(1, Math.floor(n / 8));
    ctx.fillStyle = '#555';
    ctx.font = '9px "IBM Plex Mono"';
    ctx.textAlign = 'center';
    for (let i = 0; i < n; i += labelStep) {
        ctx.fillText(`T${i + 1}`, xScale(i), mt + ch + 18);
    }

    // Title
    ctx.fillStyle = '#FF9900';
    ctx.font = 'bold 11px "IBM Plex Mono"';
    ctx.textAlign = 'left';
    ctx.fillText(`${ticker} BACKTEST VALIDATION`, ml + 8, mt + 14);
}

// ── Utility: Hex to RGBA ──────────────────────────────────────────
function hexToRGBA(hex, alpha) {
    if (hex.startsWith('rgba')) return hex;
    hex = hex.replace('#', '');
    const r = parseInt(hex.substring(0, 2), 16);
    const g = parseInt(hex.substring(2, 4), 16);
    const b = parseInt(hex.substring(4, 6), 16);
    return `rgba(${r},${g},${b},${alpha})`;
}

// ═══════════════════════════════════════════════════════════════════
//  STOCK PRICE FETCHING
// ═══════════════════════════════════════════════════════════════════

let currentStockPrice = null;

async function fetchStockPrice(ticker) {
    const priceEl = document.getElementById('livePrice');
    const statusEl = document.getElementById('priceStatus');
    const fetchBtn = document.getElementById('fetchBtn');

    fetchBtn.classList.add('fetching');
    priceEl.className = 'price-main';
    priceEl.textContent = '...';
    statusEl.textContent = 'FETCHING LIVE DATA + HISTORICAL PARAMS...';

    try {
        // Fetch 1Y daily data — gives us current price + historical closes for μ/σ
        const proxyUrl = `https://corsproxy.io/?url=${encodeURIComponent(`https://query1.finance.yahoo.com/v8/finance/chart/${ticker}?range=1y&interval=1d`)}`;
        const response = await fetch(proxyUrl);
        if (!response.ok) throw new Error('Network error');

        const data = await response.json();
        const result = data.chart?.result?.[0];
        if (!result) throw new Error('Invalid ticker');

        const meta = result.meta;
        const price = meta.regularMarketPrice;
        const prevClose = meta.previousClose || meta.chartPreviousClose;
        const closes = result.indicators?.quote?.[0]?.close;

        currentStockPrice = price;
        priceEl.textContent = '$' + price.toFixed(2);
        priceEl.classList.add('loaded');

        // ── Compute annualized drift (μ) and volatility (σ) from historical closes ──
        let annualDrift = null;
        let annualVol = null;

        if (closes && closes.length > 30) {
            // Filter out null values and compute daily log returns
            const validCloses = closes.filter(c => c !== null && c > 0);
            if (validCloses.length > 30) {
                const logReturns = [];
                for (let i = 1; i < validCloses.length; i++) {
                    logReturns.push(Math.log(validCloses[i] / validCloses[i - 1]));
                }

                // Daily mean and std of log returns
                const dailyMu = logReturns.reduce((s, v) => s + v, 0) / logReturns.length;
                const dailySigma = Math.sqrt(
                    logReturns.reduce((s, v) => s + (v - dailyMu) * (v - dailyMu), 0) / (logReturns.length - 1)
                );

                // Annualize: μ_annual = dailyMu * 252, σ_annual = dailySigma * √252
                annualDrift = dailyMu * 252 * 100;   // as percentage
                annualVol = dailySigma * Math.sqrt(252) * 100; // as percentage

                // Clamp to slider range
                annualDrift = Math.max(-20, Math.min(50, annualDrift));
                annualVol = Math.max(5, Math.min(80, annualVol));

                // Auto-fill sliders
                const muSlider = document.getElementById('muSlider');
                const sigmaSlider = document.getElementById('sigmaSlider');
                muSlider.value = annualDrift.toFixed(1);
                sigmaSlider.value = annualVol.toFixed(1);
                document.getElementById('muValue').textContent = annualDrift.toFixed(1) + '%';
                document.getElementById('sigmaValue').textContent = annualVol.toFixed(1) + '%';
            }
        }

        // Status line with price change + computed params
        let statusParts = [];
        if (prevClose) {
            const chg = price - prevClose;
            const pct = (chg / prevClose) * 100;
            statusParts.push(`${chg >= 0 ? '+' : ''}${chg.toFixed(2)} (${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%)`);
            statusEl.style.color = chg >= 0 ? '#00E676' : '#FF3D3D';
        }
        if (annualDrift !== null) {
            statusParts.push(`μ=${annualDrift.toFixed(1)}%  σ=${annualVol.toFixed(1)}%`);
        }
        if (meta.exchangeName) statusParts.push(meta.exchangeName);
        statusEl.textContent = statusParts.join(' · ') || 'LIVE';
        if (!prevClose) statusEl.style.color = '#00E676';

    } catch (err) {
        console.error('Price fetch error:', err);
        // Fallback: generate a realistic simulated price + reasonable params
        currentStockPrice = generateFallbackPrice(ticker);
        priceEl.textContent = '$' + currentStockPrice.toFixed(2);
        priceEl.classList.add('loaded');

        // Set fallback μ/σ based on typical equity behavior
        const fallbackMu = (5 + Math.random() * 15).toFixed(1);
        const fallbackSigma = (20 + Math.random() * 15).toFixed(1);
        const muSlider = document.getElementById('muSlider');
        const sigmaSlider = document.getElementById('sigmaSlider');
        muSlider.value = fallbackMu;
        sigmaSlider.value = fallbackSigma;
        document.getElementById('muValue').textContent = fallbackMu + '%';
        document.getElementById('sigmaValue').textContent = fallbackSigma + '%';

        statusEl.textContent = `SIMULATED · μ=${fallbackMu}%  σ=${fallbackSigma}%`;
        statusEl.style.color = '#FF9900';
    }

    fetchBtn.classList.remove('fetching');
    return currentStockPrice;
}

function generateFallbackPrice(ticker) {
    // Deterministic-ish prices for common tickers so the demo feels real
    const knownPrices = {
        'AAPL': 195 + Math.random() * 5,
        'MSFT': 420 + Math.random() * 8,
        'GOOGL': 175 + Math.random() * 4,
        'AMZN': 205 + Math.random() * 6,
        'NVDA': 875 + Math.random() * 20,
        'TSLA': 248 + Math.random() * 10,
        'META': 595 + Math.random() * 12,
        'JPM': 198 + Math.random() * 5,
        'NFLX': 680 + Math.random() * 15,
        'DIS': 110 + Math.random() * 4,
    };
    return knownPrices[ticker.toUpperCase()] || (50 + Math.random() * 200);
}


// ═══════════════════════════════════════════════════════════════════
//  VALIDATION / BACKTESTING ENGINE
// ═══════════════════════════════════════════════════════════════════

function generateSyntheticHistory(startPrice, mu, sigma, totalDays) {
    // Fallback: Generate a realistic-looking historical price series with dates
    const dt = 1;
    const drift = mu * dt; // mu is the mean LOG return, so no -sigma^2/2 term
    const diff = sigma * Math.sqrt(dt);
    const prices = [];
    const startDate = new Date();
    startDate.setDate(startDate.getDate() - totalDays);

    let price = startPrice;
    for (let d = 0; d < totalDays; d++) {
        const date = new Date(startDate);
        date.setDate(date.getDate() + d);
        // Skip weekends
        const dow = date.getDay();
        if (dow === 0 || dow === 6) continue;

        prices.push({ date: date.toISOString().slice(0, 10), close: price });
        const shock = drift + diff * randNormal();
        price = price * Math.exp(shock);
    }
    return prices;
}


// ── Fetch Real Historical Data from Yahoo Finance ──────────────────
async function fetchHistoricalData(ticker, yearsBack = 5) {
    try {
        const endDate = Math.floor(Date.now() / 1000);
        const startDate = endDate - (yearsBack * 365.25 * 24 * 60 * 60);
        const proxyUrl = `https://corsproxy.io/?url=${encodeURIComponent(
            `https://query1.finance.yahoo.com/v8/finance/chart/${ticker}?period1=${Math.floor(startDate)}&period2=${endDate}&interval=1d`
        )}`;

        const response = await fetch(proxyUrl);
        if (!response.ok) throw new Error('Network error');

        const data = await response.json();
        const result = data.chart?.result?.[0];
        if (!result) throw new Error('Invalid ticker');

        const timestamps = result.timestamp;
        const closes = result.indicators?.quote?.[0]?.close;

        if (!timestamps || !closes) throw new Error('No price data');

        const prices = [];
        for (let i = 0; i < timestamps.length; i++) {
            if (closes[i] !== null && closes[i] > 0) {
                const d = new Date(timestamps[i] * 1000);
                prices.push({
                    date: d.toISOString().slice(0, 10),
                    close: closes[i]
                });
            }
        }

        return prices;
    } catch (err) {
        console.error('Historical data fetch error:', err);
        return null;
    }
}


function runBacktest(historicalPrices, forecastDays, numSims, distribution, df, numBacktests, backtestEndDate) {
    const results = [];
    const lookback = 252; // 1 year lookback for parameter estimation

    // Filter to only prices up to backtestEndDate if provided
    let prices = historicalPrices;
    if (backtestEndDate) {
        prices = historicalPrices.filter(p => p.date <= backtestEndDate);
    }

    const totalDays = prices.length;
    if (totalDays < lookback + forecastDays + 10) return results;

    // Generate test windows evenly spaced
    const availableRange = totalDays - forecastDays - lookback;
    if (availableRange <= 0) return results;

    // Windows must not overlap, or hits and misses are correlated and the tests mislead
    const step = Math.max(forecastDays, Math.floor(availableRange / numBacktests));

    for (let startIdx = lookback; startIdx < totalDays - forecastDays; startIdx += step) {
        if (results.length >= numBacktests) break;

        // Calculate statistics from lookback window
        const windowPrices = prices.slice(startIdx - lookback, startIdx);
        const returns = [];
        for (let i = 1; i < windowPrices.length; i++) {
            returns.push(Math.log(windowPrices[i].close / windowPrices[i - 1].close));
        }

        const mu = returns.reduce((s, v) => s + v, 0) / returns.length;
        const sigma = Math.sqrt(returns.reduce((s, v) => s + (v - mu) * (v - mu), 0) / (returns.length - 1));
        const startPrice = prices[startIdx].close;
        const testDate = prices[startIdx].date;
        const actualPrice = prices[startIdx + forecastDays]?.close;
        const forecastDate = prices[startIdx + forecastDays]?.date;

        if (!actualPrice) continue;

        // Run simulation
        let paths;
        if (distribution === 'student-t') {
            paths = runMonteCarloStudentT(startPrice, mu, sigma, forecastDays, numSims, df);
        } else {
            paths = runMonteCarlo(startPrice, mu, sigma, forecastDays, numSims);
        }

        const metrics = calculateMetrics(paths, startPrice, mu, sigma, forecastDays);

        results.push({
            testIdx: startIdx,
            testDate: testDate,
            forecastDate: forecastDate,
            startPrice: startPrice,
            actual: actualPrice,
            lower: metrics.lowerBound,
            upper: metrics.upperBound,
            mean: metrics.meanFinalPrice,
            hit: actualPrice >= metrics.lowerBound && actualPrice <= metrics.upperBound,
            mu: mu,
            sigma: sigma,
        });
    }

    return results;
}

function analyzeRegimes(results) {
    // Classify by volatility regime using fixed thresholds matching Calibration.py
    const regimes = { Low: [], Medium: [], High: [] };
    results.forEach(r => {
        const annualSigma = r.sigma * Math.sqrt(252) * 100;
        if (annualSigma < 15) regimes.Low.push(r);
        else if (annualSigma < 30) regimes.Medium.push(r);
        else regimes.High.push(r);
    });

    return Object.entries(regimes).map(([name, items]) => {
        const hits = items.filter(r => r.hit).length;
        const rate = items.length > 0 ? (hits / items.length * 100) : 0;
        // Calculate average miss magnitude
        const misses = items.filter(r => !r.hit);
        let avgMissMagnitude = 0;
        if (misses.length > 0) {
            const missMags = misses.map(r => {
                if (r.actual < r.lower) return ((r.lower - r.actual) / r.startPrice * 100);
                if (r.actual > r.upper) return ((r.actual - r.upper) / r.startPrice * 100);
                return 0;
            });
            avgMissMagnitude = missMags.reduce((s, v) => s + v, 0) / missMags.length;
        }
        return { name, count: items.length, hits, rate, avgMissMagnitude };
    });
}


// ── Calibration: Directional Accuracy ──────────────────────────────
function calculateDirectionalAccuracy(results, forecastDays) {
    let correct = 0, total = 0;
    let upCorrect = 0, upTotal = 0;
    let downCorrect = 0, downTotal = 0;

    results.forEach(r => {
        // Predicted direction: use drift (mu) to estimate median
        const predictedPrice = r.startPrice * Math.exp(r.mu * forecastDays);
        const predictedDir = Math.sign(predictedPrice - r.startPrice);
        const actualDir = Math.sign(r.actual - r.startPrice);

        total++;
        if (predictedDir === actualDir) correct++;

        if (actualDir > 0) {
            upTotal++;
            if (predictedDir > 0) upCorrect++;
        } else if (actualDir < 0) {
            downTotal++;
            if (predictedDir < 0) downCorrect++;
        }
    });

    return {
        overall: total > 0 ? (correct / total) : 0,
        upward: upTotal > 0 ? (upCorrect / upTotal) : 0,
        downward: downTotal > 0 ? (downCorrect / downTotal) : 0,
        totalTests: total
    };
}


// ── Calibration: Failure Pattern Analysis ──────────────────────────
function identifyFailurePatterns(results, threshold = 0.15) {
    const misses = results.filter(r => !r.hit);
    if (misses.length === 0) {
        return { majorFailures: 0, totalMisses: 0, patterns: [], failureRate: 0, avgMissMagnitude: 0 };
    }

    // Calculate miss magnitude for each miss
    const missMagnitudes = misses.map(r => {
        if (r.actual < r.lower) return (r.lower - r.actual) / r.startPrice;
        if (r.actual > r.upper) return (r.actual - r.upper) / r.startPrice;
        return 0;
    });

    const majorFailures = missMagnitudes.filter(m => m > threshold);
    const avgMissMag = missMagnitudes.reduce((s, v) => s + v, 0) / missMagnitudes.length;

    // Detect patterns
    const patterns = [];
    if (majorFailures.length > 0) {
        // Check volatility correlation
        const majorMisses = misses.filter((r, i) => missMagnitudes[i] > threshold);
        const avgVol = majorMisses.reduce((s, r) => s + r.sigma * Math.sqrt(252) * 100, 0) / majorMisses.length;
        patterns.push(`Major failures occur at ${avgVol.toFixed(1)}% avg volatility`);

        // Check directional skew
        const downsideCount = majorMisses.filter(r => r.actual < r.lower).length;
        if (downsideCount > majorMisses.length / 2) {
            patterns.push('Failures skewed toward downside (crashes)');
        } else if (downsideCount < majorMisses.length / 2) {
            patterns.push('Failures skewed toward upside (unexpected rallies)');
        }
    }

    return {
        majorFailures: majorFailures.length,
        totalMisses: misses.length,
        patterns,
        failureRate: majorFailures.length / results.length * 100,
        avgMissMagnitude: avgMissMag
    };
}


// ── Calibration: Worst Prediction Misses ───────────────────────────
function getWorstMisses(results, topN = 5) {
    const withMagnitude = results.map(r => {
        let missMag = 0;
        if (!r.hit) {
            if (r.actual < r.lower) missMag = (r.lower - r.actual) / r.startPrice * 100;
            else if (r.actual > r.upper) missMag = (r.actual - r.upper) / r.startPrice * 100;
        }
        return { ...r, missMagnitude: missMag, annualVol: r.sigma * Math.sqrt(252) * 100 };
    });

    return withMagnitude
        .filter(r => r.missMagnitude > 0)
        .sort((a, b) => b.missMagnitude - a.missMagnitude)
        .slice(0, topN);
}


// ── Calibration: Approximate Binomial P-Value ──────────────────────
function approxBinomialPValue(k, n, p) {
    // Normal approximation to binomial test (two-sided)
    if (n === 0) return 1.0;
    const mean = n * p;
    const std = Math.sqrt(n * p * (1 - p));
    if (std === 0) return 1.0;
    const z = Math.abs((k - mean) / std);
    // Approximation of 2 * (1 - Phi(z)) using rational approximation
    const t = 1 / (1 + 0.2316419 * z);
    const d = 0.3989422804014327; // 1/sqrt(2*pi)
    const phi = d * Math.exp(-z * z / 2);
    const tailProb = phi * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return Math.min(1.0, 2 * tailProb);
}


// ── Calibration: Rolling Coverage Stability ────────────────────────
function calculateRollingCoverage(results, windowFraction = 0.3, minWindowSize = 5) {
    const n = results.length;
    const windowSize = Math.max(minWindowSize, Math.floor(n * windowFraction));

    if (n < windowSize) {
        return { sufficientData: false, meanCoverage: 0, stdCoverage: 0, minCoverage: 0, maxCoverage: 0, windowSize };
    }

    const coverages = [];
    for (let i = windowSize - 1; i < n; i++) {
        const window = results.slice(i - windowSize + 1, i + 1);
        const hitRate = window.filter(r => r.hit).length / window.length * 100;
        coverages.push(hitRate);
    }

    if (coverages.length === 0) {
        return { sufficientData: false, meanCoverage: 0, stdCoverage: 0, minCoverage: 0, maxCoverage: 0, windowSize };
    }

    const mean = coverages.reduce((s, v) => s + v, 0) / coverages.length;
    const std = Math.sqrt(coverages.reduce((s, v) => s + (v - mean) * (v - mean), 0) / (coverages.length - 1 || 1));
    const min = Math.min(...coverages);
    const max = Math.max(...coverages);

    // Find worst period index
    const worstIdx = coverages.indexOf(min);
    const worstStartIdx = worstIdx; // relative start in result array
    const worstEndIdx = worstIdx + windowSize - 1;

    return {
        sufficientData: true,
        meanCoverage: mean,
        stdCoverage: std,
        minCoverage: min,
        maxCoverage: max,
        windowSize,
        worstPeriod: { startIdx: worstStartIdx, endIdx: Math.min(worstEndIdx, n - 1) }
    };
}


// ── Calibration: Christoffersen's Conditional Coverage Test ────────
function christoffersenTest(results) {
    const v = results.map(r => r.hit ? 0 : 1); // 1 = miss (violation)
    const n = v.length;

    let n00 = 0, n01 = 0, n10 = 0, n11 = 0;
    for (let i = 0; i < n - 1; i++) {
        if (v[i] === 0 && v[i + 1] === 0) n00++;
        else if (v[i] === 0 && v[i + 1] === 1) n01++;
        else if (v[i] === 1 && v[i + 1] === 0) n10++;
        else n11++;
    }

    const p01 = (n00 + n01) > 0 ? n01 / (n00 + n01) : 0;
    const p11 = (n10 + n11) > 0 ? n11 / (n10 + n11) : 0;
    const p = (n > 1) ? (n01 + n11) / (n - 1) : 0;

    if (p01 === 0 || p11 === 0 || p === 0 || p01 === 1 || p11 === 1 || p === 1) {
        return { statistic: 0, pValue: 1.0, independent: true };
    }

    const lrInd = -2 * (
        (n00 + n10) * Math.log(1 - p) + (n01 + n11) * Math.log(p)
        - n00 * Math.log(1 - p01) - n01 * Math.log(p01)
        - n10 * Math.log(1 - p11) - n11 * Math.log(p11)
    );

    // Chi-squared CDF approximation with 1 df
    const z = Math.sqrt(Math.max(0, lrInd));
    const t = 1 / (1 + 0.2316419 * z);
    const d = 0.3989422804014327;
    const phi = d * Math.exp(-z * z / 2);
    const tailProb = phi * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    const pValueChi2 = 2 * tailProb; // two-tailed

    return {
        statistic: lrInd,
        pValue: pValueChi2,
        independent: pValueChi2 > 0.05
    };
}


// ═══════════════════════════════════════════════════════════════════
//  UI CONTROLLER
// ═══════════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {

    // ── Clock ─────────────────────────────────────────────────────
    function updateClock() {
        const now = new Date();
        const h = String(now.getHours()).padStart(2, '0');
        const m = String(now.getMinutes()).padStart(2, '0');
        const s = String(now.getSeconds()).padStart(2, '0');
        document.getElementById('navClock').textContent = `${h}:${m}:${s}`;
    }
    updateClock();
    setInterval(updateClock, 1000);

    // ── Ticker Tape ───────────────────────────────────────────────
    const tickers = [
        { sym: 'AAPL', p: 195.42, c: +1.23 },
        { sym: 'MSFT', p: 420.15, c: +0.87 },
        { sym: 'GOOGL', p: 175.80, c: -0.42 },
        { sym: 'AMZN', p: 205.30, c: +2.15 },
        { sym: 'NVDA', p: 875.50, c: +4.32 },
        { sym: 'TSLA', p: 248.90, c: -1.78 },
        { sym: 'META', p: 595.20, c: +3.14 },
        { sym: 'JPM', p: 198.70, c: +0.55 },
        { sym: 'V', p: 280.45, c: -0.33 },
        { sym: 'WMT', p: 175.60, c: +0.91 },
        { sym: 'JNJ', p: 155.80, c: -0.67 },
        { sym: 'PG', p: 165.30, c: +0.45 },
    ];

    function buildTickerHTML() {
        return tickers.map(t => {
            const cls = t.c >= 0 ? 'up' : 'down';
            const sign = t.c >= 0 ? '+' : '';
            return `<span class="ticker-item">
                <span class="ticker-symbol">${t.sym}</span>
                <span class="ticker-price">$${t.p.toFixed(2)}</span>
                <span class="ticker-change ${cls}">${sign}${t.c.toFixed(2)}%</span>
            </span>`;
        }).join('');
    }

    const tickerEl = document.getElementById('tickerContent');
    tickerEl.innerHTML = buildTickerHTML() + buildTickerHTML();

    setInterval(() => {
        tickers.forEach(t => {
            t.c += (Math.random() - 0.5) * 0.3;
            t.p *= (1 + t.c / 10000);
        });
        tickerEl.innerHTML = buildTickerHTML() + buildTickerHTML();
    }, 3000);

    // ── Navbar scroll ─────────────────────────────────────────────
    const navbar = document.getElementById('navbar');
    window.addEventListener('scroll', () => {
        navbar.classList.toggle('scrolled', window.scrollY > 50);
    });

    // ── Active nav link on scroll ─────────────────────────────────
    const sections = document.querySelectorAll('section[id]');
    const navLinks = document.querySelectorAll('.nav-link');
    window.addEventListener('scroll', () => {
        let current = '';
        sections.forEach(section => {
            const top = section.offsetTop - 100;
            if (window.scrollY >= top) current = section.id;
        });
        navLinks.forEach(link => {
            link.classList.toggle('active', link.getAttribute('data-section') === current);
        });
    });

    // ── Scroll animations ─────────────────────────────────────────
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const delay = entry.target.dataset.delay || 0;
                setTimeout(() => entry.target.classList.add('visible'), parseInt(delay));
            }
        });
    }, { threshold: 0.1, rootMargin: '0px 0px -50px 0px' });

    document.querySelectorAll('.animate-on-scroll').forEach(el => observer.observe(el));

    // ── Hero Particles ────────────────────────────────────────────
    const particlesContainer = document.getElementById('heroParticles');
    for (let i = 0; i < 30; i++) {
        const p = document.createElement('div');
        p.className = 'particle';
        p.style.left = Math.random() * 100 + '%';
        p.style.animationDuration = (8 + Math.random() * 12) + 's';
        p.style.animationDelay = Math.random() * 10 + 's';
        p.style.width = (1 + Math.random() * 2) + 'px';
        p.style.height = p.style.width;
        particlesContainer.appendChild(p);
    }

    // ── Hero Counters ─────────────────────────────────────────────
    const counters = document.querySelectorAll('.counter');
    const counterObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const el = entry.target;
                animateCounter(el, 0, parseInt(el.dataset.target), 2000);
                counterObserver.unobserve(el);
            }
        });
    }, { threshold: 0.5 });
    counters.forEach(c => counterObserver.observe(c));

    function animateCounter(el, start, end, duration) {
        const startTime = performance.now();
        function tick(now) {
            const elapsed = now - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            el.textContent = Math.floor(start + (end - start) * eased).toLocaleString();
            if (progress < 1) requestAnimationFrame(tick);
        }
        requestAnimationFrame(tick);
    }

    // ── Performance Ring Charts ───────────────────────────────────
    const ringObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const ring = entry.target;
                const value = parseInt(ring.dataset.value);
                const circumference = 2 * Math.PI * 52;
                const fillEl = ring.querySelector('.ring-fill');
                const dashLen = (value / 100) * circumference;
                setTimeout(() => {
                    fillEl.style.strokeDasharray = `${dashLen} ${circumference}`;
                }, 200);
                ringObserver.unobserve(ring);
            }
        });
    }, { threshold: 0.5 });
    document.querySelectorAll('.perf-ring').forEach(r => ringObserver.observe(r));

    // ═══════════════════════════════════════════════════════════════
    //  SIMULATOR CONTROLS
    // ═══════════════════════════════════════════════════════════════

    let currentDays = 20;
    let currentDist = 'normal';

    // Fetch button
    document.getElementById('fetchBtn').addEventListener('click', () => {
        const ticker = document.getElementById('tickerInput').value.trim().toUpperCase() || 'AAPL';
        fetchStockPrice(ticker);
    });

    // Auto-fetch on ticker input blur
    document.getElementById('tickerInput').addEventListener('blur', () => {
        const ticker = document.getElementById('tickerInput').value.trim().toUpperCase();
        if (ticker) fetchStockPrice(ticker);
    });

    // Timeframe buttons
    document.querySelectorAll('.tf-btn:not(.val-tf)').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tf-btn:not(.val-tf)').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentDays = parseInt(btn.dataset.days);
        });
    });

    // Distribution buttons
    document.querySelectorAll('.dist-btn:not(.val-dist)').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.dist-btn:not(.val-dist)').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentDist = btn.dataset.dist;
            document.getElementById('dfGroup').style.display =
                (currentDist === 'student-t' || currentDist === 'compare') ? 'flex' : 'none';
        });
    });

    // Sliders
    const dfSlider = document.getElementById('dfSlider');
    const simSlider = document.getElementById('simSlider');
    const muSlider = document.getElementById('muSlider');
    const sigmaSlider = document.getElementById('sigmaSlider');

    dfSlider.addEventListener('input', () => {
        document.getElementById('dfValue').textContent = dfSlider.value;
    });
    simSlider.addEventListener('input', () => {
        document.getElementById('simValue').textContent = parseInt(simSlider.value).toLocaleString();
    });
    muSlider.addEventListener('input', () => {
        document.getElementById('muValue').textContent = parseFloat(muSlider.value).toFixed(1) + '%';
    });
    sigmaSlider.addEventListener('input', () => {
        document.getElementById('sigmaValue').textContent = parseFloat(sigmaSlider.value).toFixed(1) + '%';
    });

    // ── Run Simulation ────────────────────────────────────────────
    document.getElementById('runBtn').addEventListener('click', runSimulation);

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && document.activeElement.tagName !== 'INPUT') runSimulation();
    });

    async function runSimulation() {
        const btn = document.getElementById('runBtn');
        btn.classList.add('loading');

        const ticker = document.getElementById('tickerInput').value.toUpperCase() || 'AAPL';
        const numDays = currentDays;
        const numSims = parseInt(simSlider.value);
        const annualMu = parseFloat(muSlider.value) / 100;
        const annualSigma = parseFloat(sigmaSlider.value) / 100;
        const df = parseInt(dfSlider.value);

        // If no price fetched yet, fetch it first
        if (currentStockPrice === null) {
            await fetchStockPrice(ticker);
        }

        const startPrice = currentStockPrice || 150;

        const dailyMu = annualMu / 252;
        const dailySigma = annualSigma / Math.sqrt(252);

        requestAnimationFrame(() => {
            setTimeout(() => {
                try {
                    let paths, metrics, paths2, metrics2;

                    if (currentDist === 'normal') {
                        paths = runMonteCarlo(startPrice, dailyMu, dailySigma, numDays, numSims);
                        metrics = calculateMetrics(paths, startPrice, dailyMu, dailySigma, numDays);
                    } else if (currentDist === 'student-t') {
                        paths = runMonteCarloStudentT(startPrice, dailyMu, dailySigma, numDays, numSims, df);
                        metrics = calculateMetrics(paths, startPrice, dailyMu, dailySigma, numDays);
                    } else {
                        paths = runMonteCarlo(startPrice, dailyMu, dailySigma, numDays, numSims);
                        metrics = calculateMetrics(paths, startPrice, dailyMu, dailySigma, numDays);
                        paths2 = runMonteCarloStudentT(startPrice, dailyMu, dailySigma, numDays, numSims, df);
                        metrics2 = calculateMetrics(paths2, startPrice, dailyMu, dailySigma, numDays);
                    }

                    displayResults(ticker, metrics, startPrice, numDays, paths, annualMu, annualSigma,
                        currentDist === 'compare' ? metrics2 : null,
                        currentDist === 'compare' ? paths2 : null,
                        df);
                } catch (error) {
                    console.error('Simulation error:', error);
                }

                btn.classList.remove('loading');
            }, 50);
        });
    }

    function displayResults(ticker, metrics, startPrice, numDays, paths, annualMu, annualSigma, metrics2, paths2, df) {
        document.getElementById('resultsPlaceholder').style.display = 'none';
        document.getElementById('resultsContent').style.display = 'flex';

        // ── Top Metrics ───────────────────────────────────────────
        const chg = metrics.meanFinalPrice - startPrice;
        const pct = (chg / startPrice) * 100;

        document.getElementById('mExpectedPrice').textContent = '$' + metrics.meanFinalPrice.toFixed(2);
        const changeEl = document.getElementById('mPriceChange');
        changeEl.textContent = `${chg >= 0 ? '+' : ''}${chg.toFixed(2)} (${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%)`;
        changeEl.className = 'metric-change ' + (chg >= 0 ? 'up' : 'down');

        document.getElementById('mVaR95').textContent = '$' + metrics.var95.toFixed(2);
        document.getElementById('mVaR99Label').textContent = 'VaR 99%: $' + metrics.var99.toFixed(2);
        document.getElementById('mSharpe').textContent = metrics.sharpePost.toFixed(2);
        document.getElementById('mSharpe').style.color = metrics.sharpePost > 1 ? '#00E676' :
            metrics.sharpePost > 0 ? '#e0e0e0' : '#FF3D3D';
        document.getElementById('mProbProfit').textContent = metrics.probProfit.toFixed(1) + '%';
        document.getElementById('mProbLoss').textContent = 'Loss: ' + metrics.probLoss.toFixed(1) + '%';

        // ── Risk Panel ────────────────────────────────────────────
        document.getElementById('rCI').textContent = `$${metrics.lowerBound.toFixed(2)} — $${metrics.upperBound.toFixed(2)}`;
        document.getElementById('rVaR95').textContent = '$' + metrics.var95.toFixed(2);
        document.getElementById('rVaR99').textContent = '$' + metrics.var99.toFixed(2);
        document.getElementById('rSharpeAnte').textContent = metrics.sharpeAnte.toFixed(2);
        document.getElementById('rSharpePost').textContent = metrics.sharpePost.toFixed(2);
        document.getElementById('rProbProfit').textContent = metrics.probProfit.toFixed(1) + '%';
        document.getElementById('rProbLoss').textContent = metrics.probLoss.toFixed(1) + '%';
        document.getElementById('rAvgGain').textContent = (metrics.avgGain * 100).toFixed(2) + '%';
        document.getElementById('rAvgLoss').textContent = (metrics.avgLoss * 100).toFixed(2) + '%';
        document.getElementById('rMu').textContent = (annualMu * 100).toFixed(1) + '%';
        document.getElementById('rSigma').textContent = (annualSigma * 100).toFixed(1) + '%';

        const distLabel = metrics2 ? 'COMPARE' :
            (currentDist === 'student-t' ? `STUDENT-T (df=${df})` : 'NORMAL');
        document.getElementById('rDist').textContent = distLabel;

        // ── Charts ────────────────────────────────────────────────
        document.getElementById('chartTitle').textContent =
            `${ticker} // MONTE CARLO GBM — ${numDays}D FORECAST`;

        const mainCanvas = document.getElementById('mainChart');
        const isCompare = !!paths2;

        if (isCompare) {
            drawPricePaths(mainCanvas, paths, startPrice, numDays, '#FF9900', 'NORMAL DISTRIBUTION');
            document.getElementById('compareChartWrap').style.display = 'block';
            drawPricePaths(document.getElementById('compareChart'), paths2, startPrice, numDays, '#448AFF', `STUDENT-T (df=${df})`);
        } else {
            drawPricePaths(mainCanvas, paths, startPrice, numDays, '#FF9900', distLabel);
            document.getElementById('compareChartWrap').style.display = 'none';
        }

        drawDistribution(document.getElementById('distChart'), metrics, startPrice, '#FF9900', '#448AFF', isCompare, metrics2);

        // ── Animate risk rows ─────────────────────────────────────
        document.querySelectorAll('.risk-row').forEach((row, i) => {
            row.style.animation = 'none';
            row.offsetHeight;
            row.style.animation = `risk-fade 0.5s ease-out ${i * 0.05}s both`;
        });

        // Scroll metrics into view (not the whole page)
        document.getElementById('metricsBar').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // ═══════════════════════════════════════════════════════════════
    //  VALIDATION CONTROLS
    // ═══════════════════════════════════════════════════════════════

    let valDays = 5;
    let valDist = 'normal';

    // Validation timeframe buttons
    document.querySelectorAll('.tf-btn.val-tf').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tf-btn.val-tf').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            valDays = parseInt(btn.dataset.days);
        });
    });

    // Validation distribution buttons
    document.querySelectorAll('.dist-btn.val-dist').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.dist-btn.val-dist').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            valDist = btn.dataset.dist;
        });
    });

    // Validation backtest count slider
    const valBtSlider = document.getElementById('valBtSlider');
    valBtSlider.addEventListener('input', () => {
        document.getElementById('valBtValue').textContent = valBtSlider.value;
    });

    // Run backtest
    document.getElementById('valRunBtn').addEventListener('click', runValidation);

async function runValidation() {
    const btn = document.getElementById('valRunBtn');
    btn.classList.add('loading');

    const ticker = document.getElementById('valTicker').value.trim().toUpperCase() || 'AAPL';
    const numBacktests = parseInt(valBtSlider.value);
    const forecastDays = valDays;
    const numSims = 500;
    const df = 7;

    // Show progress status
    const statusEl = document.getElementById('valStatus');
    if (statusEl) statusEl.textContent = 'FETCHING HISTORICAL DATA...';

    try {
        // Try to fetch real historical data first
        let history = await fetchHistoricalData(ticker, 8);

        const usedRealData = !!history && history.length >= 300;
        if (!usedRealData) {
            // Fallback to synthetic data
            if (statusEl) statusEl.textContent = 'API UNAVAILABLE — USING SYNTHETIC DATA...';
            const basePrice = currentStockPrice || generateFallbackPrice(ticker);
            const totalDays = 252 * 6;
            const dailyMu = 0.08 / 252;
            const dailySigma = 0.25 / Math.sqrt(252);
            history = generateSyntheticHistory(basePrice, dailyMu, dailySigma, totalDays);
        }

        if (statusEl) statusEl.textContent = `RUNNING ${numBacktests} BACKTESTS...`;

        // Use requestAnimationFrame to avoid blocking
        requestAnimationFrame(() => {
            setTimeout(() => {
                try {
                    const results = runBacktest(history, forecastDays, numSims, valDist, df, numBacktests);
                    const trimmed = results.slice(-numBacktests);
                    displayValidationResults(ticker, trimmed, forecastDays, usedRealData);
                } catch (err) {
                    console.error('Validation error:', err);
                }
                btn.classList.remove('loading');
                if (statusEl) statusEl.textContent = '';
            }, 50);
        });
    } catch (err) {
        console.error('Validation error:', err);
        btn.classList.remove('loading');
    }
}

function displayValidationResults(ticker, results, forecastDays, usedRealData) {
    const container = document.getElementById('valResults');
    container.style.display = 'block';

    const total = results.length;
    const hits = results.filter(r => r.hit).length;
    const misses = total - hits;
    const hitRate = (hits / total * 100);
    const aboveUpper = results.filter(r => !r.hit && r.actual > r.upper).length;
    const belowLower = results.filter(r => !r.hit && r.actual < r.lower).length;

    // == 1. SUMMARY CARDS ==
    const hitRateEl = document.getElementById('valHitRate');
    hitRateEl.textContent = hitRate.toFixed(1) + '%';
    hitRateEl.className = 'val-card-value ' + (hitRate >= 85 ? 'pass' : 'fail');

    document.getElementById('valHitSub').textContent =
        hitRate >= 85 ? '\u2713 PASSES 90% CI COVERAGE TEST' : '\u2717 BELOW EXPECTED 90% COVERAGE';
    document.getElementById('valTotal').textContent = total;
    document.getElementById('valHitsMisses').textContent = `${hits} / ${misses}`;

    // Average interval width
    const avgWidth = results.reduce((s, r) => s + ((r.upper - r.lower) / r.startPrice * 100), 0) / total;
    document.getElementById('valAvgWidth').textContent = avgWidth.toFixed(1) + '%';

    // Data source indicator
    const srcEl = document.getElementById('valDataSource');
    if (srcEl) {
        if (usedRealData) {
            srcEl.textContent = `REAL HISTORICAL DATA \u00B7 ${results[0]?.testDate || ''} to ${results[results.length - 1]?.testDate || ''}`;
            srcEl.style.color = '#00E676';
        } else {
            srcEl.textContent = 'SYNTHETIC DATA (API UNAVAILABLE)';
            srcEl.style.color = '#FF9900';
        }
    }

    // == 2. DIAGNOSTIC INFO ==
    const marginOfError = total > 0 ? (1.96 * Math.sqrt(0.9 * 0.1 / total) * 100) : 0;
    const diagEl = document.getElementById('valDiagnostics');
    if (diagEl) {
        diagEl.innerHTML = `
                <div class="val-diag-cards">
                    <div class="val-diag-card">
                        <div class="val-diag-label">ABOVE UPPER BOUND</div>
                        <div class="val-diag-value" style="color:#FF3D3D">${aboveUpper}</div>
                        <div class="val-diag-sub">Price exceeded 95th percentile</div>
                    </div>
                    <div class="val-diag-card">
                        <div class="val-diag-label">BELOW LOWER BOUND</div>
                        <div class="val-diag-value" style="color:#FF3D3D">${belowLower}</div>
                        <div class="val-diag-sub">Price fell below 5th percentile</div>
                    </div>
                    <div class="val-diag-card">
                        <div class="val-diag-label">AVG INTERVAL WIDTH</div>
                        <div class="val-diag-value">${avgWidth.toFixed(1)}%</div>
                        <div class="val-diag-sub">As % of starting price</div>
                    </div>
                    <div class="val-diag-card">
                        <div class="val-diag-label">EXPECTED RANGE</div>
                        <div class="val-diag-value">90.0% \u00B1 ${marginOfError.toFixed(1)}%</div>
                        <div class="val-diag-sub">For ${total} samples (95% CI)</div>
                    </div>
                </div>
            `;
        diagEl.style.display = 'block';
    }

    // == 3. STATISTICAL ANALYSIS ==
    const pValue = approxBinomialPValue(hits, total, 0.9);
    const christoffersen = christoffersenTest(results);

    let perfRating, perfColor, perfIcon;
    if (hitRate >= 85) { perfRating = 'EXCELLENT'; perfColor = '#00E676'; perfIcon = '\u2705'; }
    else if (hitRate >= 75) { perfRating = 'GOOD'; perfColor = '#FF9900'; perfIcon = '\u2713'; }
    else { perfRating = 'NEEDS ADJUSTMENT'; perfColor = '#FF3D3D'; perfIcon = '\u26A0\uFE0F'; }

    const statsEl = document.getElementById('valStatistics');
    if (statsEl) {
        statsEl.innerHTML = `
                <div class="val-stats-grid">
                    <div class="val-stats-col">
                        <div class="val-stats-title">STATISTICAL SIGNIFICANCE</div>
                        <div class="val-stats-row">
                            <span class="val-stats-label">P-value (binomial test):</span>
                            <span class="val-stats-val">${pValue.toFixed(4)}</span>
                        </div>
                        <div class="val-stats-row">
                            <span class="val-stats-label">Verdict:</span>
                            <span class="val-stats-val" style="color:${pValue < 0.05 ? '#FF3D3D' : '#00E676'}">
                                ${pValue < 0.05 ? '\u26A0\uFE0F Significant deviation from 90%' : '\u2705 Within expected range'}
                            </span>
                        </div>
                        <div class="val-stats-row">
                            <span class="val-stats-label">Margin of error (95% CI):</span>
                            <span class="val-stats-val">\u00B1${marginOfError.toFixed(1)}%</span>
                        </div>
                        <div class="val-stats-row">
                            <span class="val-stats-label">Christoffersen independence:</span>
                            <span class="val-stats-val" style="color:${christoffersen.independent ? '#00E676' : '#FF3D3D'}">
                                ${christoffersen.independent ? '\u2705 Violations are independent' : '\u26A0\uFE0F Violations are clustered'} (p=${christoffersen.pValue.toFixed(4)})
                            </span>
                        </div>
                    </div>
                    <div class="val-stats-col">
                        <div class="val-stats-title">MODEL PERFORMANCE</div>
                        <div class="val-perf-badge" style="border-color:${perfColor};color:${perfColor}">
                            ${perfIcon} ${perfRating}
                        </div>
                        <div class="val-stats-row">
                            <span class="val-stats-label">Your result:</span>
                            <span class="val-stats-val" style="color:${perfColor}">${hitRate.toFixed(1)}%</span>
                        </div>
                        <div class="val-stats-row">
                            <span class="val-stats-label">Expected:</span>
                            <span class="val-stats-val">90.0%</span>
                        </div>
                        <div class="val-stats-row">
                            <span class="val-stats-label">Data source:</span>
                            <span class="val-stats-val" style="color:${usedRealData ? '#00E676' : '#FF9900'}">
                                ${usedRealData ? 'REAL YAHOO FINANCE' : 'SYNTHETIC'}
                            </span>
                        </div>
                    </div>
                </div>
            `;
        statsEl.style.display = 'block';
    }

    // == 4. DIRECTIONAL ACCURACY ==
    const dirAccuracy = calculateDirectionalAccuracy(results, forecastDays);
    const dirEl = document.getElementById('valDirectional');
    if (dirEl) {
        const dirColor = v => v >= 0.6 ? '#00E676' : v >= 0.5 ? '#FF9900' : '#FF3D3D';
        dirEl.innerHTML = `
                <div class="val-dir-cards">
                    <div class="val-dir-card">
                        <div class="val-dir-label">OVERALL DIRECTION</div>
                        <div class="val-dir-value" style="color:${dirColor(dirAccuracy.overall)}">${(dirAccuracy.overall * 100).toFixed(1)}%</div>
                        <div class="val-dir-sub">Correctly predicted up vs down</div>
                    </div>
                    <div class="val-dir-card">
                        <div class="val-dir-label">UPWARD MOVES</div>
                        <div class="val-dir-value" style="color:${dirColor(dirAccuracy.upward)}">${(dirAccuracy.upward * 100).toFixed(1)}%</div>
                        <div class="val-dir-sub">Accuracy when stock went up</div>
                    </div>
                    <div class="val-dir-card">
                        <div class="val-dir-label">DOWNWARD MOVES</div>
                        <div class="val-dir-value" style="color:${dirColor(dirAccuracy.downward)}">${(dirAccuracy.downward * 100).toFixed(1)}%</div>
                        <div class="val-dir-sub">Accuracy when stock went down</div>
                    </div>
                </div>
                ${dirAccuracy.overall < 0.5 ? '<div class="val-warning">\u26A0\uFE0F Directional accuracy below 50% suggests drift parameter may need adjustment</div>' : ''}
            `;
        dirEl.style.display = 'block';
    }

    // == 5. FAILURE PATTERN ANALYSIS ==
    const failures = identifyFailurePatterns(results);
    const failEl = document.getElementById('valFailures');
    if (failEl) {
        failEl.innerHTML = `
                <div class="val-fail-grid">
                    <div class="val-fail-card">
                        <div class="val-fail-label">MAJOR FAILURES (>15% miss)</div>
                        <div class="val-fail-value" style="color:#FF3D3D">${failures.majorFailures}</div>
                        <div class="val-fail-sub">${failures.failureRate.toFixed(1)}% of all tests</div>
                    </div>
                    <div class="val-fail-card">
                        <div class="val-fail-label">TOTAL MISSES</div>
                        <div class="val-fail-value" style="color:#FF3D3D">${failures.totalMisses}</div>
                        <div class="val-fail-sub">${(failures.totalMisses / total * 100).toFixed(1)}% of tests</div>
                    </div>
                    <div class="val-fail-card">
                        <div class="val-fail-label">AVG MISS MAGNITUDE</div>
                        <div class="val-fail-value">${(failures.avgMissMagnitude * 100).toFixed(1)}%</div>
                        <div class="val-fail-sub">Average distance from bounds</div>
                    </div>
                </div>
                ${failures.patterns.length > 0 ? `
                    <div class="val-patterns">
                        <div class="val-patterns-title">DETECTED PATTERNS</div>
                        ${failures.patterns.map(p => `<div class="val-pattern-item">\u25B8 ${p}</div>`).join('')}
                    </div>
                ` : ''}
            `;
        failEl.style.display = 'block';
    }

    // == 6. WORST PREDICTION MISSES TABLE ==
    const worstMisses = getWorstMisses(results);
    const worstEl = document.getElementById('valWorstMisses');
    if (worstEl && worstMisses.length > 0) {
        let worstHTML = `
                <table class="perf-table val-table">
                    <thead>
                        <tr>
                            <th>TEST DATE</th>
                            <th>ACTUAL PRICE</th>
                            <th>LOWER BOUND</th>
                            <th>UPPER BOUND</th>
                            <th>MISS MAGNITUDE</th>
                            <th>VOLATILITY</th>
                        </tr>
                    </thead>
                    <tbody>
            `;
        worstMisses.forEach(m => {
            worstHTML += `
                    <tr>
                        <td>${m.testDate || 'T' + m.testIdx}</td>
                        <td style="color:#FF3D3D">$${m.actual.toFixed(2)}</td>
                        <td>$${m.lower.toFixed(2)}</td>
                        <td>$${m.upper.toFixed(2)}</td>
                        <td style="color:#FF9900">${m.missMagnitude.toFixed(1)}%</td>
                        <td>${m.annualVol.toFixed(1)}%</td>
                    </tr>
                `;
        });
        worstHTML += '</tbody></table><div class="val-caption">Top 5 most significant prediction errors</div>';
        worstEl.innerHTML = worstHTML;
        worstEl.style.display = 'block';
    }

    // == 7. CALIBRATION STABILITY ==
    const rolling = calculateRollingCoverage(results);
    const stabEl = document.getElementById('valStability');
    if (stabEl) {
        if (rolling.sufficientData) {
            stabEl.innerHTML = `
                    <div class="val-stab-cards">
                        <div class="val-stab-card">
                            <div class="val-stab-label">MEAN COVERAGE</div>
                            <div class="val-stab-value">${rolling.meanCoverage.toFixed(1)}%</div>
                        </div>
                        <div class="val-stab-card">
                            <div class="val-stab-label">WORST PERIOD</div>
                            <div class="val-stab-value" style="color:${rolling.minCoverage < 75 ? '#FF3D3D' : '#FF9900'}">${rolling.minCoverage.toFixed(1)}%</div>
                            <div class="val-stab-sub">${(rolling.minCoverage - 90).toFixed(1)}% vs expected</div>
                        </div>
                        <div class="val-stab-card">
                            <div class="val-stab-label">BEST PERIOD</div>
                            <div class="val-stab-value" style="color:#00E676">${rolling.maxCoverage.toFixed(1)}%</div>
                        </div>
                        <div class="val-stab-card">
                            <div class="val-stab-label">STABILITY (\u00B1\u03C3)</div>
                            <div class="val-stab-value">${rolling.stdCoverage.toFixed(1)}%</div>
                            <div class="val-stab-sub">${rolling.stdCoverage < 10 ? 'Stable' : 'Variable'} \u00B7 Window: ${rolling.windowSize} tests</div>
                        </div>
                    </div>
                    ${rolling.minCoverage < 75 ? `<div class="val-warning">\u26A0\uFE0F Coverage dropped to ${rolling.minCoverage.toFixed(1)}% during worst period</div>` : ''}
                `;
        } else {
            stabEl.innerHTML = '<div class="val-info">Not enough data for rolling coverage analysis (need at least 5 backtests)</div>';
        }
        stabEl.style.display = 'block';
    }

    // == 8. VALIDATION CHART ==
    document.getElementById('valChartTitle').textContent =
        `${ticker} BACKTEST \u2014 ${forecastDays}D FORECAST \u2014 ${total} TESTS`;
    drawValidationChart(document.getElementById('valChart'), results, ticker);

    // == 9. DETAILED RESULTS TABLE ==
    const tbody = document.getElementById('valTableBody');
    tbody.innerHTML = '';
    results.forEach((r, i) => {
        const row = document.createElement('tr');
        const vol = (r.sigma * Math.sqrt(252) * 100).toFixed(1);
        row.innerHTML = `
                <td>${i + 1}</td>
                <td>${r.testDate || 'T' + r.testIdx}</td>
                <td>$${r.startPrice.toFixed(2)}</td>
                <td>$${r.lower.toFixed(2)}</td>
                <td>$${r.upper.toFixed(2)}</td>
                <td>$${r.actual.toFixed(2)}</td>
                <td><span class="${r.hit ? 'result-hit' : 'result-miss'}">${r.hit ? '\u2713 HIT' : '\u2717 MISS'}</span></td>
                <td>${vol}%</td>
            `;
        tbody.appendChild(row);
    });

    // == 10. REGIME ANALYSIS (enhanced) ==
    const regimes = analyzeRegimes(results);
    const regimeCards = document.getElementById('regimeCards');
    regimeCards.innerHTML = '';
    regimes.forEach(regime => {
        const card = document.createElement('div');
        card.className = 'regime-card';
        const rateColor = regime.rate >= 85 ? '#00E676' : regime.rate >= 70 ? '#FF9900' : '#FF3D3D';
        card.innerHTML = `
                <div class="regime-card-label">${regime.name.toUpperCase()} VOLATILITY</div>
                <div class="regime-card-value" style="color: ${rateColor}">${regime.rate.toFixed(1)}%</div>
                <div class="regime-card-sub">${regime.hits}/${regime.count} tests passed</div>
                <div class="regime-card-miss">Avg miss: ${regime.avgMissMagnitude.toFixed(1)}%</div>
            `;
        regimeCards.appendChild(card);
    });

    // Key finding
    const lowRegime = regimes.find(r => r.name === 'Low');
    const highRegime = regimes.find(r => r.name === 'High');
    if (lowRegime && highRegime && lowRegime.count > 0 && highRegime.count > 0) {
        const drop = lowRegime.rate - highRegime.rate;
        const findingEl = document.getElementById('regimeFinding');
        if (findingEl) {
            findingEl.textContent = '\uD83D\uDCA1 Key Finding: Model accuracy drops ' + drop.toFixed(1) + '% in high volatility regimes (' + lowRegime.rate.toFixed(1) + '% \u2192 ' + highRegime.rate.toFixed(1) + '%)';
            findingEl.style.display = 'block';
        }
    }

    // Scroll validation results into view
    container.scrollIntoView({ behavior: 'smooth', block: 'start' });
}


    // ── Smooth scroll for nav links ───────────────────────────────
    document.querySelectorAll('a[href^="#"]').forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            const target = document.querySelector(link.getAttribute('href'));
            if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
    });

});
