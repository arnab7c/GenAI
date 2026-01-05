import asyncio

from typing import List, Dict

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse

# Import existing RAG function
from src.Retriever import Retriever
from src.Utility import setup_logger

app = FastAPI()
retriever = Retriever()
logger = setup_logger("Retriever.log")

# =====================================================
# Business Logic Layer (NO FastAPI decorators here)
# =====================================================
class ChatService:
    def __init__(self):
        self.chat_history: List[Dict] = []
        self.lock = asyncio.Lock()
        logger.info("Starting Chat Session module.")


    async def ask(self, prompt: str, trace_id: str) -> Dict:
        """
             Process a user prompt and return RAG response.
             Handles both async and sync retriever.run safely.
        """
        trace_id = trace_id or "no-trace"

        logger.info("Received user prompt",
                    extra={"trace_id": trace_id, "prompt": prompt})

        # store user message
        self.chat_history.append({
            "role": "user",
            "message": prompt,
            "sources": []
        })

        # logger.info("User prompt - %s",prompt)

        # call RAG
        async with self.lock:
            try:
                # Detect if retriever.run is a coroutine
                if asyncio.iscoroutinefunction(retriever.run):
                    result = await retriever.run(prompt)
                else:
                    # Run sync function in threadpool to avoid blocking event loop
                    loop = asyncio.get_event_loop()
                    result = await loop.run_in_executor(None, retriever.run, prompt)

            except Exception as e:
                logger.exception("Retriever failed", extra={"trace_id": trace_id})
                result = {"answer": "Sorry, I couldn't get an answer right now.", "sources": []}

        answer = result.get("answer", "")
        sources = result.get("sources", [])

        # store bot response
        self.chat_history.append({
            "role": "r2d2",
            "message": answer,
            "sources": sources # getting sources but it is suppressed in front end
        })

        MAX_HISTORY = 100
        if len(self.chat_history) > MAX_HISTORY:
            self.chat_history = self.chat_history[-MAX_HISTORY:]

        logger.info(
            "RAG response generated",
            extra={"trace_id": trace_id or "no-trace", "sources": sources}
        )

        return {
            "answer": answer,
            "sources": sources
        }


    def get_history(self):
        # return self.chat_history[-500:]
        return [
            {
                "role": msg["role"],
                "message": msg["message"],
                "sources": []  # hide sources
            }
            for msg in self.chat_history[-50:]
        ]


# Singleton service instance
chat_service = ChatService()


# =====================================================
# API Layer
# =====================================================
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
<!DOCTYPE html>
<html>
<head>
    <title>GenAI-ChatBot</title>
    <style>
        body { font-family: Arial; padding: 40px; max-width: 700px; margin: auto; }
        textarea { width: 100%; height: 100px; }
        #chatContainer { margin-top: 20px; }
        .message { margin-bottom: 15px; padding: 8px; border-radius: 5px; }
        .user { background-color: #daf1ff; text-align: right; }
        .bot { background-color: #f0f0f0; text-align: left; }
        .sources { font-size: 0.85em; color: #555; margin-top: 5px; }
    </style>
</head>
<body>

<h2>How Can I Help You ??? </h2>

<form id="chatForm">
    <textarea id="prompt" placeholder="Enter your question here"></textarea><br><br>
    <button type="submit">Send</button>
</form>

<div id="chatContainer"></div>

<script>

window.onload = refreshChat;

function escapeHtml(str) {
    if (!str) return "";
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .split("\n").join("<br>");
}


async function refreshChat() {
    const res = await fetch("/history");
    const data = await res.json();
    const container = document.getElementById("chatContainer");
    container.innerHTML = "";
    
    data.history.forEach(msg => {
        const div = document.createElement("div");
        
        const formattedMessage = escapeHtml(msg.message);
        
        // map role for styling
        const roleClass = msg.role === "user" ? "user" : "bot";
        
        // display name
        const displayName = msg.role === "r2d2" ? "R2D2" : "USER";
        
        div.className = "message " + roleClass;
        div.innerHTML = `<strong>${displayName}:</strong> ${formattedMessage}`;
        
        container.appendChild(div);
    });

    container.scrollTop = container.scrollHeight;
}

document.getElementById("chatForm").onsubmit = async function(e) {
    e.preventDefault();

    const prompt = document.getElementById("prompt").value;
    if (!prompt) return;
    
    const container = document.getElementById("chatContainer");

    // show user message immediately
    const userDiv = document.createElement("div");
    userDiv.className = "message user";
    userDiv.innerHTML = `<strong>USER:</strong> ${prompt}`;
    container.appendChild(userDiv);

    // show thinking indicator
    const thinking = document.createElement("div");
    thinking.id = "thinking";
    thinking.className = "message bot";
    thinking.innerHTML = "<em>R2D2 is thinking...</em>";
    container.appendChild(thinking);

    container.scrollTop = container.scrollHeight;
 
    const formData = new FormData();
    formData.append("prompt", prompt);
    
    const res = await fetch("/ask", { method: "POST", body: formData });
    
    if (!res.ok) {
    thinking.remove();
    alert("Backend error. Check logs.");
    return;
    }
    
    const t = document.getElementById("thinking");
    if (t) t.remove();

    const data = await res.json();

    await refreshChat();
    document.getElementById("prompt").value = "";
};

</script>

</body>
</html>
"""

@app.post("/ask")
async def ask(request: Request,prompt: str = Form(...)):
    logger.info(f"prompt: {prompt}")
    trace_id = getattr(request.state, "trace_id", "no-trace")
    try:
        result = await chat_service.ask(prompt,trace_id)
        return JSONResponse(result)

    except Exception as e:
        logger.exception(
            "Chat processing failed",
            extra={"trace_id": trace_id}
        )
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.get("/history")
async def history():
    logger.debug(f"history")
    return JSONResponse({
        "history": chat_service.get_history()
    })
