import { useState } from "react";

// Chat skeleton. TODO (week 1): consume the SSE stream from /api/chat.
export default function App() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<string[]>([]);

  const send = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;
    setMessages((m) => [...m, input]);
    setInput("");
  };

  return (
    <main style={{ maxWidth: 720, margin: "2rem auto", fontFamily: "system-ui" }}>
      <h1>ReportCrew</h1>
      <ul>
        {messages.map((m, i) => (
          <li key={i}>{m}</li>
        ))}
      </ul>
      <form onSubmit={send}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about an annual report…"
          style={{ width: "80%" }}
        />
        <button type="submit">Send</button>
      </form>
    </main>
  );
}
