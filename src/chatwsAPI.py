from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from typing import List, Dict
import asyncio
import json

# Import existing RAG function
from src.Retriever import Retriever


app = FastAPI()

class ChatSession:
    def __init__(self):
        self.history: List[Dict] = []
        self.retriever: Retriever = Retriever()


@app.get("/", response_class=HTMLResponse)
async def chat_page():
    return """
<!DOCTYPE html>
<html>
<head>
  <title>GenAI WebSocket Chat</title>
  <style>
    body { font-family: Arial; max-width: 800px; margin: auto; padding: 30px; }
    textarea { width: 100%; height: 80px; }
    .msg { padding: 10px; margin: 10px 0; border-radius: 5px; }
    .user { background: #daf1ff; text-align: right; }
    .bot { background: #f2f2f2; }
    .sources { font-size: 0.85em; color: #555; margin-top: 5px; }
  </style>
</head>
<body>

<h2>GenAI Chat (Streaming)</h2>

<div id="chat"></div>

<textarea id="prompt" placeholder="Ask something..."></textarea>
<br><br>
<button onclick="send()">Send</button>

<script>
let ws = new WebSocket("ws://localhost:8000/ws/chat");
let chat = document.getElementById("chat");

ws.onmessage = (event) => {
    const data = JSON.parse(event.data);

    if (data.type === "user") {
        addMsg("user", data.content);
    }

    if (data.type === "token") {
        appendToLastBot(data.content);
    }

    if (data.type === "sources") {
        addSources(data.sources);
    }
};

function addMsg(role, text) {
    let div = document.createElement("div");
    div.className = "msg " + role;
    div.innerHTML = `<strong>${role.toUpperCase()}:</strong> <span>${text}</span>`;
    chat.appendChild(div);
}

function appendToLastBot(token) {
    let bots = document.getElementsByClassName("bot");
    if (bots.length === 0) {
        addMsg("bot", "");
        bots = document.getElementsByClassName("bot");
    }
    bots[bots.length - 1].querySelector("span").innerText += token;
}

function addSources(sources) {
    let bots = document.getElementsByClassName("bot");
    let div = document.createElement("div");
    div.className = "sources";
    div.innerText = "Sources: " + sources.join(", ");
    bots[bots.length - 1].appendChild(div);
}

function send() {
    const text = document.getElementById("prompt").value;
    ws.send(text);
    document.getElementById("prompt").value = "";
}
</script>

</body>
</html>
"""

@app.websocket("/ws/chat")
async def chat_ws(self, websocket: WebSocket):
    await websocket.accept()
    session = ChatSession()

    try:
        while True:
            prompt = await websocket.receive_text()

            # Send user message
            session.history.append({"role": "user", "content": prompt})
            await websocket.send_text(json.dumps({
                "type": "user",
                "content": prompt
            }))

            # Call RAG
            # Expected output:
            # {
            #   "answer": "text",
            #   "sources": ["doc1.pdf"]
            # }
            result = self.retriever.chat_bot_api(prompt, session.history)

            answer = result["answer"]
            sources = result.get("sources", [])

            # Stream tokens
            bot_msg = ""
            for token in answer.split():
                bot_msg += token + " "
                await websocket.send_text(json.dumps({
                    "type": "token",
                    "content": token + " "
                }))
                await asyncio.sleep(0.03)  # typing effect

            session.history.append({
                "role": "bot",
                "content": bot_msg,
                "sources": sources
            })

            # Send sources
            await websocket.send_text(json.dumps({
                "type": "sources",
                "sources": sources
            }))

    except WebSocketDisconnect:
        print("Client disconnected")