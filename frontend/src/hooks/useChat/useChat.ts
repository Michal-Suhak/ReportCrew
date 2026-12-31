import { useState } from "react";
import { streamChat } from "@/api/chat";
import type { Message } from "@/types";

/**
 * One conversation: its messages, sending a question (the answer streams into the last
 * message) and starting a new conversation. The backend keeps the context under `threadId`.
 */
export function useChat() {
  const [threadId, setThreadId] = useState(() => crypto.randomUUID());
  const [messages, setMessages] = useState<Message[]>([]);
  const [streaming, setStreaming] = useState(false);

  const updateLast = (fn: (m: Message) => Message) =>
    setMessages((ms) => [...ms.slice(0, -1), fn(ms[ms.length - 1])]);

  const send = async (message: string) => {
    if (!message || streaming) return;
    setStreaming(true);
    setMessages((ms) => [...ms, { role: "user", text: message }, { role: "assistant", text: "" }]);

    try {
      for await (const ev of streamChat(message, threadId)) {
        if (ev.type === "sources") updateLast((m) => ({ ...m, sources: ev.sources }));
        else if (ev.type === "token") updateLast((m) => ({ ...m, text: m.text + ev.text }));
        else if (ev.type === "reset") updateLast((m) => ({ ...m, text: "" }));
        else if (ev.type === "error") updateLast((m) => ({ ...m, text: ev.message, error: true }));
      }
    } catch {
      updateLast((m) => ({ ...m, text: "Connection error. Please try again.", error: true }));
    } finally {
      setStreaming(false);
    }
  };

  const newConversation = () => {
    if (streaming) return;
    setThreadId(crypto.randomUUID());
    setMessages([]);
  };

  return { messages, streaming, send, newConversation };
}
