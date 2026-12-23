import { useState } from "react";
import styles from "./ChatForm.module.css";

export function ChatForm({ disabled, onSend }: { disabled: boolean; onSend: (message: string) => void }) {
  const [input, setInput] = useState("");

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const message = input.trim();
    if (!message || disabled) return;
    setInput("");
    onSend(message);
  };

  return (
    <form onSubmit={submit}>
      <input
        className={styles.input}
        value={input}
        onChange={(e) => setInput(e.target.value)}
        placeholder="Ask about an annual report…"
        disabled={disabled}
      />
      <button type="submit" disabled={disabled || !input.trim()}>
        Send
      </button>
    </form>
  );
}
