async function analyzeText() {
    const text = document.getElementById("inputText").value;
    const resultDiv = document.getElementById("result");
    const outputText = document.getElementById("outputText");

    if (!text.trim()) {
        alert("Please enter some text first.");
        return;
    }

    outputText.innerText = "⏳ Processing...";
    resultDiv.classList.remove("hidden");

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ comments: [text] })  // wrap text in array
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }

        const data = await response.json();

        // Map numeric sentiment to text
        const sentimentMap = {
            "1": "Positive",
            "0": "Neutral",
            "-1": "Negative"
        };

        const sentimentText = sentimentMap[data[0].sentiment] || "Unknown";
        outputText.innerText = `Sentiment: ${sentimentText}`;

    } catch (error) {
        console.error("Error:", error);
        outputText.innerText = "❌ Error analyzing text. Try again.";
    }
}
