import { useState } from "react";
import { postSse } from "./sse";

type Message = { role: "user" | "assistant"; text: string; error?: boolean };

export default function App() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [streaming, setStreaming] = useState(false);

  // Update the last (assistant) message in place while tokens arrive.
  const updateLast = (fn: (m: Message) => Message) =>
    setMessages((ms) => [...ms.slice(0, -1), fn(ms[ms.length - 1])]);

  const send = async (e: React.FormEvent) => {
    e.preventDefault();
    const message = input.trim();
    if (!message || streaming) return;

    setInput("");
    setStreaming(true);
    setMessages((ms) => [
      ...ms,
      { role: "user", text: message },
      { role: "assistant", text: "" },
    ]);

    try {
      for await (const ev of postSse("/api/chat", { message })) {
        const data = JSON.parse(ev.data);
        if (ev.event === "token") {
          updateLast((m) => ({ ...m, text: m.text + data.text }));
        } else if (ev.event === "error") {
          updateLast((m) => ({ ...m, text: data.message, error: true }));
        }
      }
    } catch {
      updateLast((m) => ({ ...m, text: "Connection error. Please try again.", error: true }));
    } finally {
      setStreaming(false);
    }
  };

  return (
    <main style={{ maxWidth: 720, margin: "2rem auto", fontFamily: "system-ui" }}>
      <h1>ReportCrew</h1>
      <div>
        {messages.map((m, i) => (
          <p
            key={i}
            style={{
              whiteSpace: "pre-wrap",
              color: m.error ? "crimson" : undefined,
              fontWeight: m.role === "user" ? 600 : undefined,
            }}
          >
            {m.role === "user" ? "You: " : "ReportCrew: "}
            {m.text || (streaming && i === messages.length - 1 ? "…" : "")}
          </p>
        ))}
      </div>
      <form onSubmit={send}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about an annual report…"
          style={{ width: "80%" }}
          disabled={streaming}
        />
        <button type="submit" disabled={streaming || !input.trim()}>
          Send
        </button>
      </form>
    </main>
  );
}
