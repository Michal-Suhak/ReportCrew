import styles from "./App.module.css";
import { ChatForm } from "@/components/chat/ChatForm";
import { MessageList } from "@/components/chat/MessageList";
import { useChat } from "@/hooks/useChat";

export default function App() {
  const { messages, streaming, send, newConversation } = useChat();

  return (
    <main className={styles.page}>
      <header className={styles.header}>
        <h1>ReportCrew</h1>
        <button type="button" onClick={newConversation} disabled={streaming || messages.length === 0}>
          New conversation
        </button>
      </header>
      <MessageList messages={messages} streaming={streaming} />
      <ChatForm disabled={streaming} onSend={send} />
    </main>
  );
}
