
// ======================================================
// SMARTANALYSIS - MAIN JAVASCRIPT
// ======================================================

let chartInstances = [];

const palette = [
    "#55798E",
    "#79A9A3",
    "#A8C5B8",
    "#E6B566",
    "#D98C83",
    "#9B91B8"
];

// DOM ELEMENTS
const uploadTrigger = document.getElementById("uploadTrigger");
const welcomeUpload = document.getElementById("welcomeUpload");
const csvFile = document.getElementById("csvFile");
const statusMessage = document.getElementById("statusMessage");

const chatInput = document.getElementById("chatInput");
const sendQuestionButton = document.getElementById("sendQuestion");
const chatMessages = document.getElementById("chatMessages");
const chatFooter = document.querySelector(".chat-footer");
const aiStatus = document.querySelector(".ai-status");

let chatReady = false;
let chatBusy = false;


// ======================================================
// INITIAL EVENT LISTENERS
// ======================================================

uploadTrigger.addEventListener("click", () => csvFile.click());

welcomeUpload.addEventListener("click", () => csvFile.click());

csvFile.addEventListener("change", uploadDataset);

document.getElementById("downloadButton").addEventListener("click", () => {
    window.location.href = "/download-cleaned";
});

sendQuestionButton.addEventListener("click", () => {
    sendChatQuestion();
});

chatInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendChatQuestion();
    }
});

document.querySelectorAll(".suggestion-button").forEach(button => {
    button.addEventListener("click", () => {
        sendChatQuestion(button.textContent.trim());
    });
});


// ======================================================
// STATUS MESSAGE
// ======================================================

function showStatus(message, type = "success") {
    statusMessage.textContent = message;
    statusMessage.className = `status-message ${type}`;
    statusMessage.classList.remove("hidden");
}


// ======================================================
// CSV UPLOAD
// ======================================================

async function uploadDataset() {

    const file = csvFile.files[0];

    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".csv")) {
        showStatus("Please select a CSV file.", "error");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    showStatus(
        "Uploading and analyzing your dataset. Please wait...",
        "success"
    );

    uploadTrigger.disabled = true;
    welcomeUpload.disabled = true;

    try {

        const response = await fetch("/upload", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (!response.ok || !result.success) {
            throw new Error(result.message || "Dataset upload failed.");
        }

        document.getElementById("welcomeScreen").classList.add("hidden");

        document.getElementById("dashboard").classList.remove("hidden");

        document.getElementById("datasetName").textContent =
            result.filename || "";

        displayDashboard(result.dashboard);

        // IMPORTANT: Activate chatbot after successful upload.
        resetChat(result.rag || {});

        showStatus(
            result.message || "Dataset uploaded successfully.",
            "success"
        );

        window.scrollTo({
            top: 0,
            behavior: "smooth"
        });

    } catch (error) {

        showStatus(error.message, "error");

        console.error("Upload error:", error);

    } finally {

        uploadTrigger.disabled = false;
        welcomeUpload.disabled = false;
        csvFile.value = "";

    }
}


// ======================================================
// CHART MANAGEMENT
// ======================================================

function destroyCharts() {

    chartInstances.forEach(chart => chart.destroy());

    chartInstances = [];

}


function createChart(canvasId, configuration) {

    const canvas = document.getElementById(canvasId);

    if (!canvas) return null;

    const chart = new Chart(canvas, configuration);

    chartInstances.push(chart);

    return chart;

}


// ======================================================
// DISPLAY DASHBOARD
// ======================================================

function displayDashboard(data) {

    destroyCharts();

    displaySummary(data);

    displayNumericCharts(data.numeric || []);

    displayCategoricalCharts(data.categorical || []);

    displaySentiment(
        data.sentiment_summary,
        data.sentiment_group || []
    );

    displayReviewTable(data.review_records || []);

    displayPreview(data.preview || []);

}


// ======================================================
// SUMMARY CARDS
// ======================================================

function displaySummary(data) {

    const container = document.getElementById("summaryCards");

    const cards = [
        {
            label: "Total Records",
            value: data.preview.length
        },
        {
            label: "Total Columns",
            value: data.columns.length
        },
        {
            label: "Numerical Fields",
            value: data.numeric.length
        },
        {
            label: "Categorical Fields",
            value: data.categorical.length
        }
    ];

    container.innerHTML = cards.map(card => `
        <div class="summary-card">
            <span>${escapeHTML(card.label)}</span>
            <h3>${escapeHTML(String(card.value))}</h3>
        </div>
    `).join("");

}


// ======================================================
// NUMERICAL ANALYSIS
// ======================================================

function displayNumericCharts(numericData) {

    const container = document.getElementById("numericCharts");

    container.innerHTML = "";

    if (!numericData.length) {

        container.innerHTML = `
            <div class="empty-message">
                No numerical columns were detected.
            </div>
        `;

        return;
    }

    numericData.forEach((item, index) => {

        const canvasId = `numericChart${index}`;

        const card = document.createElement("div");

        card.className = "chart-card";

        card.innerHTML = `
            <h3>${escapeHTML(item.name)} — Value Distribution</h3>

            <div class="chart-container">
                <canvas id="${canvasId}"></canvas>
            </div>

            <p class="chart-statistics">
                Mean: ${item.mean}
                &nbsp; | &nbsp;
                Median: ${item.median}
                &nbsp; | &nbsp;
                Min: ${item.minimum}
                &nbsp; | &nbsp;
                Max: ${item.maximum}
            </p>
        `;

        container.appendChild(card);

        createChart(canvasId, {

            type: "bar",

            data: {
                labels: item.values.map(
                    (_, i) => `Record ${i + 1}`
                ),

                datasets: [{
                    label: item.name,
                    data: item.values,
                    backgroundColor: palette[index % palette.length],
                    borderRadius: 5,
                    maxBarThickness: 32
                }]
            },

            options: chartOptions(item.name)

        });

    });

}


// ======================================================
// CATEGORICAL ANALYSIS
// ======================================================

function displayCategoricalCharts(categoricalData) {

    const container = document.getElementById("categoricalCharts");

    container.innerHTML = "";

    if (!categoricalData.length) {

        container.innerHTML = `
            <div class="empty-message">
                No categorical columns were detected.
            </div>
        `;

        return;
    }

    categoricalData.forEach((item, index) => {

        const canvasId = `categoryChart${index}`;

        const card = document.createElement("div");

        card.className = "chart-card";

        card.innerHTML = `
            <h3>${escapeHTML(item.name)} — Category Distribution</h3>

            <div class="chart-container">
                <canvas id="${canvasId}"></canvas>
            </div>
        `;

        container.appendChild(card);

        createChart(canvasId, {

            type: "doughnut",

            data: {
                labels: item.labels,

                datasets: [{
                    data: item.values,

                    backgroundColor: item.labels.map(
                        (_, i) => palette[i % palette.length]
                    ),

                    borderColor: "#20394D",
                    borderWidth: 3
                }]
            },

            options: {
                responsive: true,
                maintainAspectRatio: false,

                plugins: {
                    legend: {
                        position: "bottom",
                        labels: {
                            color: "#EAF1F4",
                            padding: 13,
                            font: { size: 10 }
                        }
                    }
                }
            }

        });

    });

}


// ======================================================
// SENTIMENT ANALYSIS
// ======================================================

function displaySentiment(summary, groups) {

    const content = document.getElementById("sentimentContent");

    const unavailable = document.getElementById(
        "sentimentUnavailable"
    );

    if (!summary || !summary.available) {

        content.classList.add("hidden");

        unavailable.classList.remove("hidden");

        return;
    }

    content.classList.remove("hidden");

    unavailable.classList.add("hidden");

    document.getElementById("positiveCount").textContent =
        summary.positive;

    document.getElementById("neutralCount").textContent =
        summary.neutral;

    document.getElementById("negativeCount").textContent =
        summary.negative;

    document.getElementById("positivePercent").textContent =
        `${summary.positive_percentage}%`;

    document.getElementById("neutralPercent").textContent =
        `${summary.neutral_percentage}%`;

    document.getElementById("negativePercent").textContent =
        `${summary.negative_percentage}%`;


    // SENTIMENT DOUGHNUT CHART

    createChart("sentimentDoughnut", {

        type: "doughnut",

        data: {

            labels: ["Positive", "Neutral", "Negative"],

            datasets: [{
                data: [
                    summary.positive,
                    summary.neutral,
                    summary.negative
                ],

                backgroundColor: [
                    "#79A9A3",
                    "#E6B566",
                    "#D98C83"
                ],

                borderColor: "#20394D",
                borderWidth: 4
            }]

        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        color: "#EAF1F4"
                    }
                }
            }
        }

    });


    // SENTIMENT BAR CHART

    createChart("sentimentBar", {

        type: "bar",

        data: {

            labels: ["Positive", "Neutral", "Negative"],

            datasets: [{
                label: "Number of Reviews",

                data: [
                    summary.positive,
                    summary.neutral,
                    summary.negative
                ],

                backgroundColor: [
                    "#79A9A3",
                    "#E6B566",
                    "#D98C83"
                ],

                borderRadius: 7
            }]

        },

        options: chartOptions("Number of Reviews")

    });


    displayGroupSentiment(groups || []);

}


// ======================================================
// PRODUCT-WISE SENTIMENT
// ======================================================

function displayGroupSentiment(groups) {

    const card = document.getElementById("groupSentimentCard");

    if (!groups.length) {

        card.classList.add("hidden");

        return;
    }

    card.classList.remove("hidden");

    createChart("groupSentimentChart", {

        type: "bar",

        data: {

            labels: groups.map(group => group.name),

            datasets: [

                {
                    label: "Positive",
                    data: groups.map(group => group.positive),
                    backgroundColor: "#79A9A3"
                },

                {
                    label: "Neutral",
                    data: groups.map(group => group.neutral),
                    backgroundColor: "#E6B566"
                },

                {
                    label: "Negative",
                    data: groups.map(group => group.negative),
                    backgroundColor: "#D98C83"
                }

            ]

        },

        options: {

            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    labels: { color: "#EAF1F4" }
                }
            },

            scales: {

                x: {
                    stacked: true,
                    ticks: { color: "#EAF1F4" },
                    grid: {
                        color: "rgba(255,255,255,0.08)"
                    }
                },

                y: {
                    stacked: true,
                    beginAtZero: true,
                    ticks: { color: "#EAF1F4" },
                    grid: {
                        color: "rgba(255,255,255,0.08)"
                    }
                }

            }

        }

    });

}


// ======================================================
// CUSTOMER REVIEW TABLE
// ======================================================

function displayReviewTable(records) {

    const body = document.getElementById("reviewTableBody");

    if (!records.length) {

        body.innerHTML = `
            <tr>
                <td colspan="3">No review records available.</td>
            </tr>
        `;

        return;
    }

    body.innerHTML = records.map(record => {

        const sentiment = String(record.sentiment || "neutral")
            .toLowerCase();

        return `
            <tr>
                <td>${escapeHTML(record.review)}</td>

                <td>
                    <span class="sentiment-label ${escapeHTML(sentiment)}">
                        ${escapeHTML(record.sentiment)}
                    </span>
                </td>

                <td>${Number(record.compound).toFixed(3)}</td>
            </tr>
        `;

    }).join("");

}


// ======================================================
// CLEANED DATASET PREVIEW
// ======================================================

function displayPreview(rows) {

    const head = document.getElementById("previewHead");

    const body = document.getElementById("previewBody");

    head.innerHTML = "";

    body.innerHTML = "";

    if (!rows || rows.length === 0) return;

    const columns = Object.keys(rows[0]);

    head.innerHTML = `
        <tr>
            ${columns.map(column => `
                <th>${escapeHTML(column)}</th>
            `).join("")}
        </tr>
    `;

    body.innerHTML = rows.slice(0, 30).map(row => `
        <tr>
            ${columns.map(column => `
                <td>${escapeHTML(String(row[column] ?? ""))}</td>
            `).join("")}
        </tr>
    `).join("");

}


// ======================================================
// COMMON CHART OPTIONS
// ======================================================

function chartOptions(axisTitle) {

    return {

        responsive: true,

        maintainAspectRatio: false,

        plugins: {

            legend: {
                labels: {
                    color: "#EAF1F4",
                    font: { size: 11 }
                }
            }

        },

        scales: {

            x: {
                ticks: {
                    color: "#D2E0E8",
                    maxRotation: 45,
                    minRotation: 0
                },

                grid: {
                    color: "rgba(255,255,255,0.07)"
                }
            },

            y: {
                beginAtZero: true,

                title: {
                    display: true,
                    text: axisTitle,
                    color: "#D2E0E8"
                },

                ticks: {
                    color: "#D2E0E8"
                },

                grid: {
                    color: "rgba(255,255,255,0.07)"
                }
            }

        }

    };

}


// ======================================================
// HTML SAFETY
// ======================================================

function escapeHTML(value) {

    return String(value ?? "").replace(/[&<>"']/g, character => {

        const entities = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#039;"
        };

        return entities[character];

    });

}


// ======================================================
// CHATBOT FUNCTIONS
// ======================================================

function addChatMessage(message, role = "assistant", source = "") {

    const wrapper = document.createElement("div");

    wrapper.className = role === "user"
        ? "user-message"
        : "assistant-message";

    const avatar = document.createElement("div");

    avatar.className = "message-avatar";

    avatar.textContent = role === "user" ? "You" : "AI";

    const content = document.createElement("div");

    content.className = "message-content";

    const paragraph = document.createElement("p");

    paragraph.textContent = message;

    content.appendChild(paragraph);

    if (source) {

        const sourceLabel = document.createElement("small");

        sourceLabel.className = "message-source";

        sourceLabel.textContent = `Source: ${source}`;

        content.appendChild(sourceLabel);

    }

    wrapper.appendChild(avatar);

    wrapper.appendChild(content);

    chatMessages.appendChild(wrapper);

    chatMessages.scrollTop = chatMessages.scrollHeight;

    return wrapper;

}


// Activate chatbot only after successful CSV upload.

function resetChat(ragInfo = {}) {

    chatReady = true;

    chatBusy = false;

    chatMessages.innerHTML = "";

    chatInput.disabled = false;

    sendQuestionButton.disabled = false;

    document.querySelectorAll(".suggestion-button").forEach(button => {
        button.disabled = false;
    });

    if (ragInfo.available) {

        aiStatus.textContent = "AI Ready";

        chatFooter.textContent =
            `${ragInfo.indexed_reviews || 0} customer reviews indexed. Ask your questions.`;

        addChatMessage(
            "Your dataset is ready! Ask me about customer complaints, positive feedback, product trends or numerical results.",
            "assistant"
        );

    } else {

        aiStatus.textContent = "Data Q&A";

        chatFooter.textContent =
            ragInfo.message ||
            "Dataset loaded. Numerical questions are available. Review-based Q&A may need Gemini setup.";

        addChatMessage(
            "Your dataset has been uploaded successfully. You can ask numerical questions. Review-based questions require Gemini and the review index to be available.",
            "assistant"
        );

    }

}


// Send question to Flask backend.

async function sendChatQuestion(suggestedQuestion = "") {

    const question = String(
        suggestedQuestion || chatInput.value
    ).trim();

    if (!question || chatBusy) return;

    if (!chatReady) {

        addChatMessage(
            "Please upload your CSV dataset first.",
            "assistant"
        );

        return;
    }

    addChatMessage(question, "user");

    chatInput.value = "";

    chatBusy = true;

    chatInput.disabled = true;

    sendQuestionButton.disabled = true;

    const loadingMessage = addChatMessage(
        "Analyzing your question...",
        "assistant"
    );

    try {

        const response = await fetch("/ask", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                question: question
            })

        });

        const result = await response.json();

        loadingMessage.remove();

        if (!response.ok || !result.success) {

            addChatMessage(
                result.answer ||
                result.message ||
                "I couldn't answer that question. Please try again.",
                "assistant"
            );

        } else {

            addChatMessage(
                result.answer || "No answer was returned.",
                "assistant",
                result.source || "SmartAnalysis"
            );

        }

    } catch (error) {

        loadingMessage.remove();

        addChatMessage(
            "Unable to connect to SmartAnalysis. Please check that Flask is running.",
            "assistant"
        );

        console.error("Chat error:", error);

    } finally {

        chatBusy = false;

        chatInput.disabled = !chatReady;

        sendQuestionButton.disabled = !chatReady;

        chatInput.focus();

    }

}


// Initial chatbot state.

chatInput.disabled = true;

sendQuestionButton.disabled = true;
