const form = document.getElementById('predict-form');
const resultBox = document.getElementById('result');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const formData = new FormData(form);
  const payload = {};
  formData.forEach((v, k) => payload[k] = v);

  const res = await fetch('/api/predict/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  resultBox.classList.remove('hidden');
  if (!res.ok) {
    resultBox.textContent = 'Error: ' + await res.text();
    return;
  }
  const data = await res.json();
  resultBox.textContent = 'Predicted (scaled 0–1): ' + data.prediction_scaled.toFixed(3);
});
