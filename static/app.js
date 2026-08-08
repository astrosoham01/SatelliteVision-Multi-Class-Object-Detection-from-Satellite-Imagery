/**
 * DefenseVisionAI — Frontend Application
 * =======================================
 * Handles image upload, detection API calls, result rendering,
 * rocket launch schedule fetching, and live countdown timers.
 */

// ════════════════════════════════════════════════════════════
// DOM ELEMENTS
// ════════════════════════════════════════════════════════════

const $ = (sel) => document.querySelector(sel);
const uploadZone   = $('#uploadZone');
const fileInput     = $('#fileInput');
const modelSelect   = $('#modelSelect');
const confSlider    = $('#confSlider');
const confValue     = $('#confValue');
const btnDetect     = $('#btnDetect');
const resultContainer = $('#resultContainer');
const resultImage   = $('#resultImage');
const imageBadge    = $('#imageBadge');
const statsRow      = $('#statsRow');
const detectionBody = $('#detectionTableBody');
const emptyState    = $('#emptyState');
const launchPanel   = $('#launchPanel');
const launchLoading = $('#launchLoading');

// State
let selectedFile = null;
let countdownInterval = null;

// ════════════════════════════════════════════════════════════
// CONFIDENCE SLIDER
// ════════════════════════════════════════════════════════════

confSlider.addEventListener('input', () => {
    confValue.textContent = (confSlider.value / 100).toFixed(2);
});

// ════════════════════════════════════════════════════════════
// FILE UPLOAD — Drag & Drop + Click
// ════════════════════════════════════════════════════════════

uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFile(file);
    }
});

fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) {
        handleFile(fileInput.files[0]);
    }
});

function handleFile(file) {
    selectedFile = file;
    btnDetect.disabled = false;

    // Show preview in upload zone
    const reader = new FileReader();
    reader.onload = (e) => {
        uploadZone.innerHTML = `
            <img src="${e.target.result}" style="max-height:120px; border-radius:8px; opacity:0.85;">
            <div class="upload-text" style="margin-top:10px;">${file.name}</div>
            <div class="upload-hint">${(file.size / 1024 / 1024).toFixed(2)} MB — Click analyze or drop another image</div>
            <input type="file" id="fileInput" accept="image/*">
        `;
        // Re-bind the new file input
        const newInput = uploadZone.querySelector('input[type="file"]');
        newInput.addEventListener('change', () => {
            if (newInput.files[0]) handleFile(newInput.files[0]);
        });
    };
    reader.readAsDataURL(file);
}

// ════════════════════════════════════════════════════════════
// DETECTION API
// ════════════════════════════════════════════════════════════

btnDetect.addEventListener('click', async () => {
    if (!selectedFile) return;

    btnDetect.disabled = true;
    btnDetect.textContent = '⏳ ANALYZING…';
    emptyState.style.display = 'none';

    // Show loading overlay on result area
    resultContainer.classList.add('visible');
    resultContainer.querySelector('.result-image-wrap').innerHTML = `
        <div class="spinner-overlay">
            <div class="spinner"></div>
            <div class="spinner-text">Running inference…</div>
        </div>
    `;

    const formData = new FormData();
    formData.append('file', selectedFile);

    const model = modelSelect.value;
    const conf = confSlider.value / 100;

    try {
        const resp = await fetch(
            `/api/detect?model=${model}&confidence=${conf}`,
            { method: 'POST', body: formData }
        );

        if (!resp.ok) throw new Error(`Server error: ${resp.status}`);

        const data = await resp.json();
        renderDetectionResults(data);
    } catch (err) {
        console.error('Detection failed:', err);
        resultContainer.querySelector('.result-image-wrap').innerHTML = `
            <div class="empty-state">
                <div class="empty-icon">⚠️</div>
                <p>Detection failed: ${err.message}</p>
            </div>
        `;
    } finally {
        btnDetect.disabled = false;
        btnDetect.textContent = '▶ ANALYZE';
    }
});

// ════════════════════════════════════════════════════════════
// RENDER DETECTION RESULTS
// ════════════════════════════════════════════════════════════

const THREAT_COLORS = {
    CRITICAL: '#ff3d3d',
    HIGH:     '#ffab00',
    MEDIUM:   '#38bdf8',
    LOW:      '#00e676',
    UNKNOWN:  '#94a3b8',
};

function renderDetectionResults(data) {
    // Image
    const imgWrap = resultContainer.querySelector('.result-image-wrap');
    imgWrap.innerHTML = `
        <img src="data:image/jpeg;base64,${data.image}" alt="Detection result" style="width:100%; display:block; object-fit:contain; max-height:550px;">
        <span class="image-badge">${data.model_used} · ${data.image_size.width}×${data.image_size.height}</span>
    `;

    // Stats
    let critical = 0, high = 0, medium = 0;
    data.detections.forEach(d => {
        if (d.threat_level === 'CRITICAL') critical++;
        else if (d.threat_level === 'HIGH') high++;
        else if (d.threat_level === 'MEDIUM') medium++;
    });

    animateCounter('statTotal', data.total);
    animateCounter('statCritical', critical);
    animateCounter('statHigh', high);
    animateCounter('statMedium', medium);

    // Detection table
    detectionBody.innerHTML = '';
    data.detections
        .sort((a, b) => b.confidence - a.confidence)
        .forEach((det, i) => {
            const color = THREAT_COLORS[det.threat_level] || THREAT_COLORS.UNKNOWN;
            const confPct = (det.confidence * 100).toFixed(1);
            const tr = document.createElement('tr');
            tr.className = 'animate-in';
            tr.style.animationDelay = `${i * 0.03}s`;
            tr.innerHTML = `
                <td>${i + 1}</td>
                <td class="class-name">${det.class_name}</td>
                <td>
                    <span class="conf-bar"><span class="conf-bar-fill" style="width:${confPct}%; background:${color};"></span></span>
                    ${confPct}%
                </td>
                <td><span class="threat-badge ${det.threat_level.toLowerCase()}">${det.threat_level}</span></td>
                <td style="color:var(--text-muted); font-size:0.72rem;">${det.model}</td>
            `;
            detectionBody.appendChild(tr);
        });
}

function animateCounter(id, target) {
    const el = document.getElementById(id);
    const start = parseInt(el.textContent) || 0;
    const duration = 500;
    const startTime = performance.now();

    function update(now) {
        const elapsed = now - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
        el.textContent = Math.round(start + (target - start) * eased);
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}

// ════════════════════════════════════════════════════════════
// LAUNCH SCHEDULE
// ════════════════════════════════════════════════════════════

function countryFlag(code) {
    if (!code) return '🌍';
    try {
        const codePoints = [...code.toUpperCase()].map(
            c => 0x1F1E6 - 65 + c.charCodeAt(0)
        );
        return String.fromCodePoint(...codePoints);
    } catch {
        return '🌍';
    }
}

function formatCountdown(net) {
    if (!net) return { text: 'TBD', isPast: false };
    const diff = new Date(net) - new Date();
    if (diff <= 0) return { text: 'LAUNCHED', isPast: true };

    const days  = Math.floor(diff / 86400000);
    const hours = Math.floor((diff % 86400000) / 3600000);
    const mins  = Math.floor((diff % 3600000) / 60000);
    const secs  = Math.floor((diff % 60000) / 1000);

    if (days > 0) return { text: `T- ${days}d ${hours}h ${mins}m`, isPast: false };
    return { text: `T- ${String(hours).padStart(2,'0')}:${String(mins).padStart(2,'0')}:${String(secs).padStart(2,'0')}`, isPast: false };
}

function isToday(dateStr) {
    if (!dateStr) return false;
    const d = new Date(dateStr);
    const now = new Date();
    return d.getFullYear() === now.getFullYear() &&
           d.getMonth() === now.getMonth() &&
           d.getDate() === now.getDate();
}

function getStatusClass(abbrev) {
    if (!abbrev) return 'other';
    const a = abbrev.toLowerCase();
    if (a === 'go') return 'go';
    if (a === 'tbd') return 'tbd';
    if (a === 'tbc') return 'tbc';
    return 'other';
}

function formatLaunchDate(net) {
    if (!net) return 'Date TBD';
    const d = new Date(net);
    return d.toLocaleDateString('en-US', {
        weekday: 'short',
        month: 'short',
        day: 'numeric',
        year: 'numeric',
    }) + ' · ' + d.toLocaleTimeString('en-US', {
        hour: '2-digit',
        minute: '2-digit',
        timeZoneName: 'short',
    });
}

let launchData = [];

async function fetchLaunches() {
    try {
        const resp = await fetch('/api/launches');
        if (!resp.ok) throw new Error(`API error ${resp.status}`);
        const data = await resp.json();
        launchData = data.launches || [];
        renderLaunches();
    } catch (err) {
        console.error('Launch fetch failed:', err);
        launchPanel.innerHTML = `
            <div class="empty-state">
                <div class="empty-icon">📡</div>
                <p>Could not load launch data</p>
                <p style="font-size:0.72rem; margin-top:6px; color:var(--text-muted);">${err.message}</p>
            </div>
        `;
    }
}

function renderLaunches() {
    if (!launchData.length) {
        launchPanel.innerHTML = `
            <div class="empty-state">
                <div class="empty-icon">🚀</div>
                <p>No upcoming launches found</p>
            </div>
        `;
        return;
    }

    launchPanel.innerHTML = '';

    launchData.forEach(launch => {
        const statusCls = getStatusClass(launch.status_abbrev);
        const today = isToday(launch.net);
        const cd = formatCountdown(launch.net);
        const flag = countryFlag(launch.provider_country);

        // Determine payload display
        const missionName = launch.mission_name;
        let payloadHTML;
        if (!missionName) {
            payloadHTML = `<div class="launch-payload unknown">⚠ Unknown Payload</div>`;
        } else {
            payloadHTML = `<div class="launch-payload known">${missionName}</div>`;
        }

        const card = document.createElement('div');
        card.className = `launch-card status-${statusCls}${today ? ' launching-today' : ''}`;
        card.innerHTML = `
            ${launch.image
                ? `<img class="launch-thumb" src="${launch.image}" alt="${launch.rocket}" loading="lazy" onerror="this.style.display='none'">`
                : `<div class="launch-thumb" style="display:flex;align-items:center;justify-content:center;font-size:1.8rem;color:var(--text-muted);">🚀</div>`
            }
            <div class="launch-info">
                <div class="launch-provider">${flag} ${launch.provider}</div>
                <div class="launch-mission">${launch.name}</div>
                <div class="launch-rocket">${launch.rocket}</div>
                ${payloadHTML}
                <div class="launch-meta">
                    <span class="launch-status ${statusCls}">${launch.status}</span>
                    <span class="launch-countdown ${cd.isPast ? 'past' : ''}" data-net="${launch.net || ''}">${cd.text}</span>
                </div>
                <div class="launch-location">
                    📍 ${launch.pad_location || launch.pad_name || 'Location TBD'}
                </div>
                <div style="font-size:0.68rem; color:var(--text-muted); margin-top:2px;">
                    ${formatLaunchDate(launch.net)}
                </div>
            </div>
        `;
        launchPanel.appendChild(card);
    });
}

// Live countdown update (every second)
function startCountdownTicker() {
    if (countdownInterval) clearInterval(countdownInterval);
    countdownInterval = setInterval(() => {
        document.querySelectorAll('.launch-countdown[data-net]').forEach(el => {
            const net = el.getAttribute('data-net');
            if (!net) return;
            const cd = formatCountdown(net);
            el.textContent = cd.text;
            el.classList.toggle('past', cd.isPast);
        });
    }, 1000);
}

// ════════════════════════════════════════════════════════════
// INIT
// ════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
    fetchLaunches();
    startCountdownTicker();

    // Refresh launches every 5 minutes
    setInterval(fetchLaunches, 5 * 60 * 1000);
});
