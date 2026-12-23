import type { Message } from "@/types";
import { Answer } from "../Answer";
import styles from "./MessageList.module.css";

export function MessageList({ messages, streaming }: { messages: Message[]; streaming: boolean }) {
  return (
    <div>
      {messages.map((m, i) => {
        const pending = streaming && i === messages.length - 1 && !m.text;
        return (
          <div key={i} className={`${styles.message} ${styles[m.role]} ${m.error ? styles.error : ""}`}>
            {m.role === "user" ? "You: " : "ReportCrew: "}
            {pending ? (
              "…"
            ) : m.role === "assistant" && !m.error ? (
              <Answer text={m.text} sources={m.sources ?? []} />
            ) : (
              m.text
            )}
          </div>
        );
      })}
    </div>
  );
}
