const textBox = document.getElementById("text");
const suggestionBox = document.getElementById("suggestions");
const statusLine = document.getElementById("status");

let timer;
let latestRequest = 0;

function addWord(word) {
  const text = textBox.value;
  const gap = text === "" || /\s$/.test(text) ? "" : " ";
  textBox.value = text + gap + word + " ";
  textBox.focus();
  updateSuggestions();
}

function showSuggestions(suggestions) {
  suggestionBox.replaceChildren(
    ...suggestions.map(({ word, prob }) => {
      const button = document.createElement("button");
      const percent = document.createElement("small");
      percent.textContent = `${(prob * 100).toFixed(1)}%`;
      button.type = "button";
      button.dataset.word = word;
      button.append(word, percent);
      button.addEventListener("click", () => addWord(word));
      return button;
    })
  );
}

async function updateSuggestions() {
  clearTimeout(timer);
  const requestId = ++latestRequest;
  suggestionBox.replaceChildren(); // old suggestions no longer fit the text
  statusLine.textContent = "";
  if (!textBox.value.trim()) return;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: textBox.value }),
    });
    if (!response.ok) throw new Error(`Server returned ${response.status}`);
    const { suggestions } = await response.json();
    if (requestId === latestRequest) showSuggestions(suggestions);
  } catch (error) {
    if (requestId === latestRequest) {
      statusLine.textContent = "Couldn't get suggestions. Is the server still running?";
    }
  }
}

textBox.addEventListener("input", () => {
  clearTimeout(timer);
  latestRequest++; // ignore replies for text that has since changed
  suggestionBox.replaceChildren();
  timer = setTimeout(updateSuggestions, 200);
});

textBox.addEventListener("keydown", (event) => {
  const first = suggestionBox.querySelector("button");
  if (event.key === "Tab" && !event.shiftKey && first) {
    event.preventDefault();
    addWord(first.dataset.word);
  }
});
