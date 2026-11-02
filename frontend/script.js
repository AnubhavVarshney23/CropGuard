const imageInput = document.getElementById("leafImage");
const imagePreview = document.getElementById("imagePreview");
const previewContainer = document.getElementById("preview-container");
const analyzeButton = document.getElementById("analyzeButton");
const uploadMessage = document.getElementById("uploadMessage");
const resultBox = document.getElementById("result");

let selectedImage = null;

// IMAGE SELECTION AND PREVIEW

imageInput.addEventListener("change", function () {

    const file = this.files[0];

    resultBox.style.display = "none";
    selectedImage = null;
    analyzeButton.disabled = true;

    if (!file) {
        return;
    }

    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {
        uploadMessage.textContent =
            "Please select a JPG, PNG or WEBP image.";

        previewContainer.style.display = "none";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        uploadMessage.textContent =
            "Image size must be less than 10 MB.";

        previewContainer.style.display = "none";
        return;
    }

    selectedImage = file;

    const reader = new FileReader();

    reader.onload = function (event) {

        imagePreview.src = event.target.result;
        previewContainer.style.display = "block";

        uploadMessage.textContent =
            "Image selected successfully: " + file.name;

        analyzeButton.disabled = false;
    };

    reader.readAsDataURL(file);

});


// SEND IMAGE TO BACKEND

analyzeButton.addEventListener("click", async function () {

    if (!selectedImage) {
        uploadMessage.textContent =
            "Please select an image first.";

        return;
    }

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyzing...";

    resultBox.style.display = "block";
    resultBox.textContent = "Please wait while we analyze your image...";

    const formData = new FormData();
    formData.append("file", selectedImage);

    try {

        const response = await fetch(
            "http://127.0.0.1:8000/predict",
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Image analysis failed."
            );
        }

        displayResult(data);

    } catch (error) {

        resultBox.textContent =
            "Could not connect to CropGuard backend. " +
            "Please make sure the Python server is running.";

        console.error(error);

    } finally {

        analyzeButton.disabled = false;
        analyzeButton.textContent = "Analyze Leaf →";

    }

});


// DISPLAY PREDICTION AND ADVISORY

function displayResult(data) {

    resultBox.replaceChildren();

    const prediction = data.prediction || {};
    const advisory = data.advisory || {};

    const heading = document.createElement("h3");
    heading.textContent = "Analysis Result";

    const disease = document.createElement("p");
    disease.textContent =
        "Prediction: " +
        (prediction.predicted_class || "Uncertain");

    const confidence = document.createElement("p");

    confidence.textContent =
        "Confidence: " +
        (prediction.confidence != null
            ? (Number(prediction.confidence) * 100).toFixed(2) + "%"
            : "Not available");

    const advisoryHeading = document.createElement("h3");
    advisoryHeading.textContent = "Agricultural Guidance";

    const summary = document.createElement("p");
    summary.textContent =
        advisory.summary || advisory.notice ||
        "Please consult an agricultural expert.";

    resultBox.append(
        heading,
        disease,
        confidence,
        advisoryHeading,
        summary
    );

    if (advisory.recommended_steps) {

        const stepsHeading = document.createElement("h4");
        stepsHeading.textContent = "Recommended Steps";

        const stepsList = document.createElement("ul");

        advisory.recommended_steps.forEach(function (step) {

            const item = document.createElement("li");
            item.textContent = step;
            stepsList.appendChild(item);

        });

        resultBox.append(stepsHeading, stepsList);
    }

    if (advisory.notice) {

        const notice = document.createElement("p");
        notice.textContent = advisory.notice;
        resultBox.appendChild(notice);

    }

    resultBox.style.display = "block";

}