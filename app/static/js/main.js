document.addEventListener("DOMContentLoaded", () => {
    const textarea = document.getElementById("news-text");
    const charLimit = document.getElementById("char-limit");
    const clearBtn = document.getElementById("clear-btn");
    const analyzeBtn = document.getElementById("analyze-btn");
    
    // UI Panels
    const resultsPanel = document.getElementById("results-panel");
    const placeholderUi = document.getElementById("placeholder-ui");
    const loadingUi = document.getElementById("loading-ui");
    const resultsUi = document.getElementById("results-ui");
    
    // Results Elements
    const resultBanner = document.getElementById("result-banner");
    const resultIcon = document.getElementById("result-icon");
    const resultText = document.getElementById("result-text");
    const predictionExplanation = document.getElementById("prediction-explanation");
    const confidenceCircle = document.getElementById("confidence-circle");
    const confidenceValue = document.getElementById("confidence-value");
    
    // Stats Elements
    const statWords = document.getElementById("stat-words");
    const statChars = document.getElementById("stat-chars");
    const statTime = document.getElementById("stat-time");
    
    // SVG Circle Calculations
    const radius = confidenceCircle.r.baseVal.value;
    const circumference = 2 * Math.PI * radius;
    
    // Set initial dasharray
    confidenceCircle.style.strokeDasharray = `${circumference} ${circumference}`;
    confidenceCircle.style.strokeDashoffset = circumference;

    // Theme Toggle Handler
    const themeToggleBtn = document.getElementById("theme-toggle");
    const themeIcon = themeToggleBtn ? themeToggleBtn.querySelector("i") : null;
    
    const savedTheme = localStorage.getItem("theme") || "dark";
    if (savedTheme === "light") {
        document.body.classList.add("light-theme");
        if (themeIcon) {
            themeIcon.className = "fa-solid fa-sun theme-icon";
        }
    }

    if (themeToggleBtn && themeIcon) {
        themeToggleBtn.addEventListener("click", () => {
            const isLight = document.body.classList.toggle("light-theme");
            if (isLight) {
                themeIcon.className = "fa-solid fa-sun theme-icon";
                localStorage.setItem("theme", "light");
            } else {
                themeIcon.className = "fa-solid fa-moon theme-icon";
                localStorage.setItem("theme", "dark");
            }
            
            const analyticsView = document.getElementById("analytics-view");
            if (analyticsView && !analyticsView.classList.contains("hidden")) {
                renderAnalyticsDashboard();
            }
        });
    }

    // Global Chart.js Instances
    let pieChartInstance = null;
    let barChartInstance = null;
    let lineChartInstance = null;

    // Header Navigation switcher
    const navPredict = document.getElementById("nav-predict");
    const navAnalytics = document.getElementById("nav-analytics");
    const predictorView = document.getElementById("predictor-view");
    const analyticsView = document.getElementById("analytics-view");

    if (navPredict && navAnalytics) {
        navPredict.addEventListener("click", () => {
            navPredict.classList.add("active");
            navAnalytics.classList.remove("active");
            predictorView.classList.remove("hidden");
            analyticsView.classList.add("hidden");
        });

        navAnalytics.addEventListener("click", () => {
            navAnalytics.classList.add("active");
            navPredict.classList.remove("active");
            predictorView.classList.add("hidden");
            analyticsView.classList.remove("hidden");
            
            // Build analytics charts and lists
            renderAnalyticsDashboard();
        });
    }

    // Tabs Nav elements
    const tabSingle = document.getElementById("tab-single");
    const tabUrl = document.getElementById("tab-url");
    const tabBatch = document.getElementById("tab-batch");
    const singleModeContent = document.getElementById("single-mode-content");
    const urlModeContent = document.getElementById("url-mode-content");
    const batchModeContent = document.getElementById("batch-mode-content");
    const batchResultsUi = document.getElementById("batch-results-ui");

    if (tabSingle && tabUrl && tabBatch) {
        tabSingle.addEventListener("click", () => {
            tabSingle.classList.add("active");
            tabUrl.classList.remove("active");
            tabBatch.classList.remove("active");
            singleModeContent.classList.remove("hidden");
            urlModeContent.classList.add("hidden");
            batchModeContent.classList.add("hidden");
            
            if (batchResultsUi) {
                batchResultsUi.classList.add("hidden");
            }
            resultsPanel.classList.add("empty-results");
            placeholderUi.classList.remove("hidden");
            loadingUi.classList.add("hidden");
            resultsUi.classList.add("hidden");
        });

        tabUrl.addEventListener("click", () => {
            tabUrl.classList.add("active");
            tabSingle.classList.remove("active");
            tabBatch.classList.remove("active");
            urlModeContent.classList.remove("hidden");
            singleModeContent.classList.add("hidden");
            batchModeContent.classList.add("hidden");

            if (batchResultsUi) {
                batchResultsUi.classList.add("hidden");
            }
            resultsPanel.classList.add("empty-results");
            placeholderUi.classList.remove("hidden");
            loadingUi.classList.add("hidden");
            resultsUi.classList.add("hidden");
        });

        tabBatch.addEventListener("click", () => {
            tabBatch.classList.add("active");
            tabSingle.classList.remove("active");
            tabUrl.classList.remove("active");
            batchModeContent.classList.remove("hidden");
            singleModeContent.classList.add("hidden");
            urlModeContent.classList.add("hidden");

            resultsPanel.classList.add("empty-results");
            placeholderUi.classList.remove("hidden");
            loadingUi.classList.add("hidden");
            resultsUi.classList.add("hidden");
            if (batchResultsUi) {
                batchResultsUi.classList.add("hidden");
            }
        });
    }

    // Prediction History State
    let history = JSON.parse(localStorage.getItem("predictionHistory")) || [];
    const historyList = document.getElementById("history-list");
    const clearHistoryBtn = document.getElementById("clear-history-btn");

    async function syncHistoryWithBackend() {
        try {
            const res = await fetch("/api/history");
            if (res.ok) {
                const backendHistory = await res.json();
                if (Array.isArray(backendHistory)) {
                    history = backendHistory;
                    localStorage.setItem("predictionHistory", JSON.stringify(history));
                    renderHistory();
                    const analyticsView = document.getElementById("analytics-view");
                    if (analyticsView && !analyticsView.classList.contains("hidden")) {
                        await renderAnalyticsDashboard();
                    }
                }
            }
        } catch (e) {
            console.error("Failed to sync history with backend:", e);
        }
    }

    function escapeHtml(str) {
        if (!str) return "";
        return str
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    function renderHistory() {
        if (!historyList) return;
        
        if (history.length === 0) {
            historyList.innerHTML = `
                <tr class="no-history-placeholder">
                    <td colspan="4" class="text-center text-muted" style="padding: 2rem;">No prediction history recorded yet.</td>
                </tr>
            `;
            return;
        }
        
        historyList.innerHTML = history.map(item => {
            const badgeClass = item.prediction === "REAL" ? "history-real" : "history-fake";
            return `
                <tr>
                    <td class="col-date">${escapeHtml(item.dateTime)}</td>
                    <td class="col-prediction">
                        <span class="history-badge ${badgeClass}">${escapeHtml(item.prediction)}</span>
                    </td>
                    <td class="col-confidence">${escapeHtml(item.confidence)}</td>
                    <td class="col-snippet">
                        <span class="snippet-text" title="${escapeHtml(item.fullSnippet)}">${escapeHtml(item.snippet)}</span>
                    </td>
                </tr>
            `;
        }).join("");
    }

    // Render initially and sync
    renderHistory();
    syncHistoryWithBackend();

    if (clearHistoryBtn) {
        clearHistoryBtn.addEventListener("click", async () => {
            if (confirm("Are you sure you want to clear your prediction history?")) {
                try {
                    const res = await fetch("/api/history/clear", { method: "POST" });
                    if (res.ok) {
                        history = [];
                        localStorage.removeItem("predictionHistory");
                        renderHistory();
                        const analyticsView = document.getElementById("analytics-view");
                        if (analyticsView && !analyticsView.classList.contains("hidden")) {
                            await renderAnalyticsDashboard();
                        }
                    } else {
                        console.error("Failed to clear history on server.");
                    }
                } catch (e) {
                    console.error("Error clearing history on server:", e);
                }
            }
        });
    }

    // Track text length dynamically
    textarea.addEventListener("input", () => {
        const length = textarea.value.length;
        charLimit.textContent = `${length.toLocaleString()} characters`;
    });

    // Reset results UI
    function resetResults() {
        resultsPanel.classList.add("empty-results");
        placeholderUi.classList.remove("hidden");
        loadingUi.classList.add("hidden");
        resultsUi.classList.add("hidden");
        
        confidenceCircle.style.strokeDashoffset = circumference;
        confidenceValue.textContent = "0%";

        // Hide prediction and confidence card
        const predConfCard = document.getElementById("pred-conf-card");
        if (predConfCard) {
            predConfCard.classList.add("hidden");
        }

        // Hide language metadata card
        const langMetadataCard = document.getElementById("lang-metadata-card");
        if (langMetadataCard) {
            langMetadataCard.classList.add("hidden");
        }

        // Hide batch results card
        const batchResultsUi = document.getElementById("batch-results-ui");
        if (batchResultsUi) {
            batchResultsUi.classList.add("hidden");
        }
    }

    // Clear Textarea
    clearBtn.addEventListener("click", () => {
        textarea.value = "";
        charLimit.textContent = "0 characters";
        resetResults();
    });

    // Run Credibility Analysis
    analyzeBtn.addEventListener("click", async () => {
        const text = textarea.value.trim();
        
        if (text.length === 0) {
            alert("Please paste the text of a news article to check.");
            return;
        }

        // 1. Enter Loading State
        placeholderUi.classList.add("hidden");
        loadingUi.classList.remove("hidden");
        resultsUi.classList.add("hidden");
        resultsPanel.classList.remove("empty-results");

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ text: text })
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.error || "Server responded with an error status.");
            }

            const data = await response.json();

            // 2. Display Results
            loadingUi.classList.add("hidden");
            resultsUi.classList.remove("hidden");
            const batchResultsUi = document.getElementById("batch-results-ui");
            if (batchResultsUi) {
                batchResultsUi.classList.add("hidden");
            }

            // Handle validation failures (short inputs, non-informative content)
            if (!data.is_reliable) {
                resultBanner.className = "result-banner banner-fake";
                resultIcon.className = "fa-solid fa-triangle-exclamation";
                resultText.textContent = data.prediction || "Invalid Input";
                predictionExplanation.textContent = data.warning || "Analysis aborted.";
                confidenceCircle.style.stroke = "#ff4a5a";
                confidenceCircle.style.strokeDashoffset = circumference;
                confidenceValue.textContent = "0%";
                
                statWords.textContent = data.word_count.toLocaleString();
                statChars.textContent = data.char_count.toLocaleString();
                statTime.textContent = `${data.read_time_seconds}s`;

                // Hide prediction/confidence card on failure
                const predConfCard = document.getElementById("pred-conf-card");
                if (predConfCard) {
                    predConfCard.classList.add("hidden");
                }
                return;
            }

            const isReal = data.is_real;
            const confidencePct = Math.round(data.confidence * 100);
            const confidenceFormatted = (data.confidence * 100).toFixed(2) + "%";

            // Update prediction & confidence card values and classes
            const predConfCard = document.getElementById("pred-conf-card");
            const predValText = document.getElementById("pred-val-text");
            const confValText = document.getElementById("conf-val-text");

            if (predConfCard) {
                predConfCard.classList.remove("hidden");
            }

            // Update banner visual cues
            if (isReal) {
                if (predValText) {
                    predValText.textContent = "REAL";
                    predValText.className = "pred-value-text pred-real";
                }
                if (confValText) {
                    confValText.textContent = confidenceFormatted;
                }
                resultBanner.className = "result-banner banner-real";
                resultIcon.className = "fa-solid fa-circle-check";
                resultText.textContent = "Real News";
                predictionExplanation.textContent = "This article exhibits vocabulary patterns, factual datelines, and syntax structures highly characteristic of verified, mainstream journalism.";
                confidenceCircle.style.stroke = "#05d5a1";
            } else {
                if (predValText) {
                    predValText.textContent = "FAKE";
                    predValText.className = "pred-value-text pred-fake";
                }
                if (confValText) {
                    confValText.textContent = confidenceFormatted;
                }
                resultBanner.className = "result-banner banner-fake";
                resultIcon.className = "fa-solid fa-triangle-exclamation";
                resultText.textContent = "Fake News";
                predictionExplanation.textContent = "This article exhibits language distributions, styling markers, and n-gram frequencies highly consistent with clickbait, opinion blogs, or misinformation.";
                confidenceCircle.style.stroke = "#ff4a5a";
            }

            // Update language metadata card
            const langMetadataCard = document.getElementById("lang-metadata-card");
            const detectedLangVal = document.getElementById("detected-lang-val");
            const translationSection = document.getElementById("translation-section");
            const translatedTextVal = document.getElementById("translated-text-val");

            if (langMetadataCard) {
                langMetadataCard.classList.remove("hidden");
                if (detectedLangVal) {
                    detectedLangVal.textContent = data.detected_language || "English";
                }
                if (translationSection && translatedTextVal) {
                    if (data.translated_text) {
                        translationSection.style.display = "flex";
                        translatedTextVal.textContent = data.translated_text;
                    } else {
                        translationSection.style.display = "none";
                        translatedTextVal.textContent = "---";
                    }
                }
            }

            // Animate progress circle
            const offset = circumference - (confidencePct / 100) * circumference;
            confidenceCircle.style.strokeDashoffset = offset;
            
            // Animate percentage count-up
            let currentPct = 0;
            const duration = 600; // ms
            const intervalTime = 15; // ms
            const step = confidencePct / (duration / intervalTime);
            
            const timer = setInterval(() => {
                currentPct += step;
                if (currentPct >= confidencePct) {
                    confidenceValue.textContent = `${confidencePct}%`;
                    clearInterval(timer);
                } else {
                    confidenceValue.textContent = `${Math.round(currentPct)}%`;
                }
            }, intervalTime);

            // Update document stats
            statWords.textContent = data.word_count.toLocaleString();
            statChars.textContent = data.char_count.toLocaleString();
            
            if (data.read_time_seconds < 60) {
                statTime.textContent = `${data.read_time_seconds}s`;
            } else {
                const mins = Math.floor(data.read_time_seconds / 60);
                const secs = data.read_time_seconds % 60;
                statTime.textContent = `${mins}m ${secs}s`;
            }

            // Save prediction to localStorage history
            const rawText = textarea.value.trim();
            const snippetText = rawText.substring(0, 80) + (rawText.length > 80 ? "..." : "");
            
            const now = new Date();
            const year = now.getFullYear();
            const month = String(now.getMonth() + 1).padStart(2, '0');
            const day = String(now.getDate()).padStart(2, '0');
            const hours = String(now.getHours()).padStart(2, '0');
            const minutes = String(now.getMinutes()).padStart(2, '0');
            const seconds = String(now.getSeconds()).padStart(2, '0');
            const dateTimeStr = `${year}-${month}-${day} ${hours}:${minutes}:${seconds}`;

            const historyItem = {
                dateTime: dateTimeStr,
                prediction: isReal ? "REAL" : "FAKE",
                confidence: confidenceFormatted,
                snippet: snippetText,
                fullSnippet: rawText
            };

            // Post to backend history
            fetch("/api/history", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(historyItem)
            }).then(response => {
                if (response.ok) {
                    syncHistoryWithBackend();
                } else {
                    console.error("Failed to save prediction to server history.");
                }
            }).catch(err => {
                console.error("Error saving prediction to server:", err);
            });

            history.unshift(historyItem);
            if (history.length > 50) {
                history.pop();
            }
            localStorage.setItem("predictionHistory", JSON.stringify(history));
            renderHistory();

        } catch (error) {
            console.error("Prediction Error:", error);
            alert(`Analysis failed: ${error.message}`);
            resetResults();
        }
    });

    // Copy Result handler
    const copyBtn = document.getElementById("copy-btn");
    const copyToast = document.getElementById("copy-toast");
    let copyTimeout = null;
    
    if (copyBtn) {
        copyBtn.addEventListener("click", async () => {
            const predValText = document.getElementById("pred-val-text");
            const confValText = document.getElementById("conf-val-text");
            
            const predText = predValText ? predValText.textContent : "---";
            const confText = confValText ? confValText.textContent : "---";
            
            const textToCopy = `Prediction: ${predText}\nConfidence: ${confText}`;
            
            try {
                await navigator.clipboard.writeText(textToCopy);
                if (copyToast) {
                    copyToast.classList.remove("hidden");
                    if (copyTimeout) {
                        clearTimeout(copyTimeout);
                    }
                    copyTimeout = setTimeout(() => {
                        copyToast.classList.add("hidden");
                    }, 2000);
                }
            } catch (err) {
                console.error("Failed to copy text: ", err);
                alert("Could not copy result to clipboard.");
            }
        });
    }

    // Document Upload handler
    const uploadZone = document.getElementById("upload-zone");
    const fileUploader = document.getElementById("file-uploader");
    const uploadProgress = document.getElementById("upload-progress");

    if (uploadZone && fileUploader) {
        uploadZone.addEventListener("click", () => {
            fileUploader.click();
        });

        fileUploader.addEventListener("change", async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const filename = file.name;
            const ext = filename.substring(filename.lastIndexOf(".")).toLowerCase();
            if (![".txt", ".pdf", ".docx"].includes(ext)) {
                alert("Unsupported file format. Please upload a .txt, .pdf, or .docx file.");
                fileUploader.value = "";
                return;
            }

            if (uploadProgress) {
                uploadProgress.classList.remove("hidden");
            }

            const formData = new FormData();
            formData.append("file", file);

            try {
                const response = await fetch("/extract-text", {
                    method: "POST",
                    body: formData
                });

                if (!response.ok) {
                    const errData = await response.json();
                    throw new Error(errData.error || "Failed to extract text from file.");
                }

                const data = await response.json();
                
                // Load extracted text to input box
                textarea.value = data.text;
                textarea.dispatchEvent(new Event("input"));

            } catch (err) {
                console.error("Document Extraction Error:", err);
                alert(err.message || "An error occurred while uploading and extracting text.");
            } finally {
                if (uploadProgress) {
                    uploadProgress.classList.add("hidden");
                }
                fileUploader.value = "";
            }
        });
    }

    // CSV Batch handler
    const csvUploadZone = document.getElementById("csv-upload-zone");
    const csvFileUploader = document.getElementById("csv-file-uploader");
    const csvUploadProgress = document.getElementById("csv-upload-progress");
    const downloadResultsBtn = document.getElementById("download-results-btn");
    let batchResultsData = null; // Store to download later

    if (csvUploadZone && csvFileUploader) {
        csvUploadZone.addEventListener("click", () => {
            csvFileUploader.click();
        });

        csvFileUploader.addEventListener("change", async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const filename = file.name;
            const ext = filename.substring(filename.lastIndexOf(".")).toLowerCase();
            if (ext !== ".csv") {
                alert("Please select a valid CSV file (.csv).");
                csvFileUploader.value = "";
                return;
            }

            // Enter batch loading state
            if (csvUploadProgress) {
                csvUploadProgress.classList.remove("hidden");
            }
            placeholderUi.classList.add("hidden");
            loadingUi.classList.add("hidden");
            resultsUi.classList.add("hidden");
            if (batchResultsUi) {
                batchResultsUi.classList.add("hidden");
            }
            resultsPanel.classList.remove("empty-results");

            const formData = new FormData();
            formData.append("file", file);

            try {
                const response = await fetch("/predict-batch", {
                    method: "POST",
                    body: formData
                });

                if (!response.ok) {
                    const errData = await response.json();
                    throw new Error(errData.error || "Batch prediction failed.");
                }

                const data = await response.json();
                batchResultsData = data.results;

                // Update Batch Stats elements
                document.getElementById("batch-total-val").textContent = data.stats.total.toLocaleString();
                document.getElementById("batch-real-val").textContent = data.stats.real_count.toLocaleString();
                document.getElementById("batch-fake-val").textContent = data.stats.fake_count.toLocaleString();
                document.getElementById("batch-avg-conf-val").textContent = (data.stats.avg_confidence * 100).toFixed(2) + "%";

                // Populate predictions preview list
                const batchList = document.getElementById("batch-results-list");
                if (batchList) {
                    if (data.results.length === 0) {
                        batchList.innerHTML = `<tr><td colspan="3" class="text-center">No rows processed.</td></tr>`;
                    } else {
                        batchList.innerHTML = data.results.map(row => {
                            const badgeClass = row.prediction === "REAL" ? "history-real" : "history-fake";
                            return `
                                <tr>
                                    <td class="col-batch-snippet">
                                        <span class="snippet-text" style="max-width: 100%;" title="${escapeHtml(row.original_text)}">${escapeHtml(row.preview)}</span>
                                    </td>
                                    <td class="col-batch-prediction">
                                        <span class="history-badge ${badgeClass}">${escapeHtml(row.prediction)}</span>
                                    </td>
                                    <td class="col-batch-confidence">${(row.confidence * 100).toFixed(2)}%</td>
                                </tr>
                            `;
                        }).join("");
                    }
                }

                // Show batch results card
                if (batchResultsUi) {
                    batchResultsUi.classList.remove("hidden");
                }

            } catch (err) {
                console.error("Batch CSV Processing Error:", err);
                alert(err.message || "An error occurred while uploading and analyzing the CSV.");
                resetResults();
            } finally {
                if (csvUploadProgress) {
                    csvUploadProgress.classList.add("hidden");
                }
                csvFileUploader.value = "";
            }
        });
    }

    // CSV Download handler
    if (downloadResultsBtn) {
        downloadResultsBtn.addEventListener("click", () => {
            if (!batchResultsData || batchResultsData.length === 0) {
                alert("No results data available to download.");
                return;
            }

            // Build CSV content
            let csvContent = "news,prediction,confidence\n";
            batchResultsData.forEach(r => {
                const escapedText = '"' + r.original_text.replace(/"/g, '""') + '"';
                const pctConfidence = (r.confidence * 100).toFixed(2) + "%";
                csvContent += `${escapedText},${r.prediction},${pctConfidence}\n`;
            });

            // Trigger download via Blob
            try {
                const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
                const url = URL.createObjectURL(blob);
                const link = document.createElement("a");
                link.setAttribute("href", url);
                link.setAttribute("download", "predictions.csv");
                link.style.visibility = "hidden";
                document.body.appendChild(link);
                link.click();
                document.body.removeChild(link);
            } catch (err) {
                console.error("Failed to generate download:", err);
                alert("Could not generate predictions CSV file.");
            }
        });
    }

    // URL Extraction and Analysis handler
    const extractUrlBtn = document.getElementById("extract-url-btn");
    const newsUrlInput = document.getElementById("news-url");
    const urlProgress = document.getElementById("url-progress");

    if (extractUrlBtn && newsUrlInput) {
        extractUrlBtn.addEventListener("click", async () => {
            const url = newsUrlInput.value.trim();
            if (!url) {
                alert("Please enter a valid news article URL.");
                return;
            }

            if (!url.startsWith("http://") && !url.startsWith("https://")) {
                alert("Invalid URL scheme. Must start with http:// or https://");
                return;
            }

            if (urlProgress) {
                urlProgress.classList.remove("hidden");
            }

            try {
                const response = await fetch("/extract-url", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({ url: url })
                });

                if (!response.ok) {
                    const errData = await response.json();
                    throw new Error(errData.error || "Web page fetching and text extraction failed.");
                }

                const data = await response.json();
                
                // Clear URL input field
                newsUrlInput.value = "";

                // Populate extracted text to single article editor
                textarea.value = data.text;
                textarea.dispatchEvent(new Event("input"));

                // Switch programmatically to Single tab
                if (tabSingle) {
                    tabSingle.click();
                }

                // Run Prediction immediately
                if (analyzeBtn) {
                    analyzeBtn.click();
                }

            } catch (err) {
                console.error("URL Extraction Error:", err);
                alert(err.message || "An error occurred while fetching or extracting web article.");
            } finally {
                if (urlProgress) {
                    urlProgress.classList.add("hidden");
                }
            }
        });
    }

    async function renderAnalyticsDashboard() {
        const histData = JSON.parse(localStorage.getItem("predictionHistory")) || [];
        const total = histData.length;
        
        let realCount = 0;
        let fakeCount = 0;
        let totalConfidence = 0.0;
        
        const confBuckets = [0, 0, 0, 0, 0];

        histData.forEach(item => {
            const isReal = item.prediction.toUpperCase() === "REAL";
            if (isReal) realCount++;
            else fakeCount++;
            
            let conf = parseFloat(item.confidence);
            if (isNaN(conf)) conf = 0.0;
            if (conf <= 1.0) conf = conf * 100.0;
            totalConfidence += conf;
            
            if (conf >= 90) confBuckets[4]++;
            else if (conf >= 80) confBuckets[3]++;
            else if (conf >= 70) confBuckets[2]++;
            else if (conf >= 60) confBuckets[1]++;
            else if (conf >= 50) confBuckets[0]++;
        });

        // Fetch daily counts from the backend API for trend aggregation
        let trendMap = {};
        try {
            const response = await fetch("/api/history/analytics");
            if (response.ok) {
                trendMap = await response.json();
            } else {
                console.error("Failed to fetch history analytics from backend.");
            }
        } catch (e) {
            console.error("Error fetching analytics from backend API:", e);
        }
        
        const avgConfidence = total > 0 ? (totalConfidence / total) : 0.0;

        document.getElementById("analytics-total-val").textContent = total.toLocaleString();
        document.getElementById("analytics-real-val").textContent = realCount.toLocaleString();
        document.getElementById("analytics-fake-val").textContent = fakeCount.toLocaleString();
        document.getElementById("analytics-avg-conf-val").textContent = avgConfidence.toFixed(2) + "%";

        const recentList = document.getElementById("analytics-recent-list");
        if (recentList) {
            if (total === 0) {
                recentList.innerHTML = `
                    <tr class="no-history-placeholder">
                        <td colspan="4" class="text-center text-muted" style="padding: 2rem;">No predictions found. Run some article checks to generate reports!</td>
                    </tr>
                `;
            } else {
                const recentItems = histData.slice(0, 10);
                recentList.innerHTML = recentItems.map(item => {
                    const isReal = item.prediction.toUpperCase() === "REAL";
                    const badgeClass = isReal ? "history-real" : "history-fake";
                    return `
                        <tr>
                            <td class="col-date">${escapeHtml(item.dateTime)}</td>
                            <td class="col-prediction">
                                <span class="history-badge ${badgeClass}">${escapeHtml(item.prediction)}</span>
                            </td>
                            <td class="col-confidence">${escapeHtml(item.confidence)}</td>
                            <td class="col-snippet">
                                <span class="snippet-text" title="${escapeHtml(item.snippet)}">${escapeHtml(item.snippet)}</span>
                            </td>
                        </tr>
                    `;
                }).join("");
            }
        }

        if (typeof Chart !== "undefined") {
            if (pieChartInstance) pieChartInstance.destroy();
            if (barChartInstance) barChartInstance.destroy();
            if (lineChartInstance) lineChartInstance.destroy();

            const isLightTheme = document.body.classList.contains("light-theme");
            const textColor = isLightTheme ? "#475569" : "#8a8dbe";
            const gridColor = isLightTheme ? "rgba(0, 0, 0, 0.05)" : "rgba(255, 255, 255, 0.05)";

            const pieCtx = document.getElementById("pieChart").getContext("2d");
            pieChartInstance = new Chart(pieCtx, {
                type: "pie",
                data: {
                    labels: ["REAL", "FAKE"],
                    datasets: [{
                        data: [realCount, fakeCount],
                        backgroundColor: ["rgba(5, 213, 161, 0.6)", "rgba(255, 74, 90, 0.6)"],
                        borderColor: ["#05d5a1", "#ff4a5a"],
                        borderWidth: 1.5
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            position: "bottom",
                            labels: {
                                color: textColor,
                                font: { family: "Plus Jakarta Sans", weight: 600 }
                            }
                        }
                    }
                }
            });

            const barCtx = document.getElementById("barChart").getContext("2d");
            barChartInstance = new Chart(barCtx, {
                type: "bar",
                data: {
                    labels: ["50-60%", "60-70%", "70-80%", "80-90%", "90-100%"],
                    datasets: [{
                        label: "Predictions Count",
                        data: confBuckets,
                        backgroundColor: "rgba(0, 242, 254, 0.5)",
                        borderColor: "#00f2fe",
                        borderWidth: 1.5
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            ticks: { color: textColor, stepSize: 1 },
                            grid: { color: gridColor }
                        },
                        x: {
                            ticks: { color: textColor },
                            grid: { display: false }
                        }
                    },
                    plugins: {
                        legend: { display: false }
                    }
                }
            });

            const trendDays = Object.keys(trendMap).sort();
            const trendCounts = trendDays.map(day => trendMap[day]);

            const lineCanvas = document.getElementById("lineChart");
            const linePlaceholder = document.getElementById("lineChart-placeholder");

            if (trendDays.length === 0) {
                if (lineCanvas) lineCanvas.style.display = "none";
                if (linePlaceholder) linePlaceholder.style.display = "flex";
            } else {
                if (lineCanvas) lineCanvas.style.display = "block";
                if (linePlaceholder) linePlaceholder.style.display = "none";

                const lineCtx = lineCanvas.getContext("2d");
                lineChartInstance = new Chart(lineCtx, {
                    type: "line",
                    data: {
                        labels: trendDays,
                        datasets: [{
                            label: "Predictions Made",
                            data: trendCounts,
                            fill: true,
                            backgroundColor: "rgba(111, 66, 193, 0.2)",
                            borderColor: "#6f42c1",
                            borderWidth: 2,
                            tension: 0.3,
                            pointBackgroundColor: "#00f2fe",
                            pointBorderColor: "#6f42c1",
                            pointRadius: 6,
                            pointHoverRadius: 8
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        scales: {
                            y: {
                                min: 0,
                                ticks: { color: textColor, stepSize: 1 },
                                grid: { color: gridColor }
                            },
                            x: {
                                ticks: { color: textColor },
                                grid: { display: false }
                            }
                        },
                        plugins: {
                            legend: { display: false }
                        }
                    }
                });
            }
        }
    }
});
