const status = document.querySelector("#api-status");
const button = document.querySelector("#check-api");

async function checkApi() {
  button.disabled = true;
  status.textContent = "Checking API availability…";

  try {
    const response = await fetch("/api/health", {
      cache: "no-store",
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const result = await response.json();
    if (result.status !== "ok") {
      throw new Error("Unexpected API response");
    }
    status.textContent = "API is available. Infrastructure is ready for development.";
  } catch (error) {
    status.textContent = `API is unavailable: ${error.message}`;
  } finally {
    button.disabled = false;
  }
}

button.addEventListener("click", checkApi);
checkApi();
