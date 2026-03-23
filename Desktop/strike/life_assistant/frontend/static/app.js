const chatEl = document.getElementById("chat");
const formEl = document.getElementById("composer");
const inputEl = document.getElementById("message");
const sendBtn = document.getElementById("sendBtn");

// UI Action Buttons
const themeBtn = document.getElementById("themeToggle");
const clearBtn = document.getElementById("clearChat");
const exportBtn = document.getElementById("exportChat");

// Scroll to bottom helper
function scrollToBottom() {
  chatEl.scrollTo({
    top: chatEl.scrollHeight,
    behavior: "smooth"
  });
}

function addMessage(role, text) {
  const bubble = document.createElement("div");
  bubble.className = `msg ${role}`;
  
  const content = document.createElement("div");
  content.className = "msg-content";
  content.textContent = text;
  
  bubble.appendChild(content);
  chatEl.appendChild(bubble);
  
  // Use a slight delay to ensure the DOM has rendered the new height
  setTimeout(scrollToBottom, 50);
}

async function sendMessage(message) {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message })
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Request failed.");
  return payload.reply || "No response.";
}

// --- Event Handlers ---

formEl.addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = inputEl.value.trim();
  if (!message) return;

  inputEl.value = "";
  addMessage("user", message);

  sendBtn.disabled = true;
  addMessage("assistant", "Thinking...");
  const typingBubble = chatEl.lastElementChild.querySelector(".msg-content");

  try {
    const reply = await sendMessage(message);
    typingBubble.textContent = reply;
  } catch (err) {
    typingBubble.textContent = `Error: ${err.message}`;
  } finally {
    sendBtn.disabled = false;
    scrollToBottom();
  }
});

// 1. Theme Toggle Logic
themeBtn.addEventListener("click", () => {
  document.body.classList.toggle("light-mode");
});

// 2. Clear Chat Logic
clearBtn.addEventListener("click", () => {
  if (confirm("Reset conversation?")) {
    chatEl.innerHTML = "";
    addMessage("assistant", "Conversation reset. How can I help?");
  }
});

// 3. Export Chat Logic (Saves as .txt)
exportBtn.addEventListener("click", () => {
  const messages = Array.from(document.querySelectorAll(".msg")).map(m => {
    const role = m.classList.contains("user") ? "User" : "Assistant";
    const text = m.querySelector(".msg-content").textContent;
    return `${role}: ${text}`;
  }).join("\n\n");

  const blob = new Blob([messages], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "chat-history.txt";
  a.click();
  URL.revokeObjectURL(url);
});

// Initial Welcome Message
window.onload = () => {
  addMessage("assistant", "Life Assistant is ready. How can I assist you today?");
};