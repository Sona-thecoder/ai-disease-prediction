async function predictDisease() {
  const input = document.getElementById('symptomInput').value.trim();
  if (!input) return alert("Please enter your symptoms.");

  const response = await fetch("http://127.0.0.1:5000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_input: input })
  });

  const result = await response.json();

  // Set main result
  document.getElementById("prediction").textContent = result.prediction || "N/A";
  document.getElementById("severity").textContent = result.severity || "N/A";
  document.getElementById("medicines").textContent = result.medicines?.join(", ") || "N/A";
  document.getElementById("precautions").textContent = result.precautions?.join(", ") || "N/A";
  document.getElementById("message").textContent = result.message || "";

  // Debug panel info
  document.getElementById("debugSymptoms").textContent = result.symptoms?.join(", ") || "None";
  
  // Optional: encode vector display (if you add to backend)
  if (result.encoded_vector) {
    document.getElementById("debugEncoded").textContent = JSON.stringify(result.encoded_vector);
  } else {
    document.getElementById("debugEncoded").textContent = "Not provided";
  }
}
