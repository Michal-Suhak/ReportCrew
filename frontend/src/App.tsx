import styles from "./App.module.css";
import { ChatForm } from "@/components/chat/ChatForm";
import { MessageList } from "@/components/chat/MessageList";
import { useChat } from "@/hooks/useChat";

export default function App() {
  const { messages, streaming, send } = useChat();

  return (
    <main className={styles.page}>
      <h1>ReportCrew</h1>
      <MessageList messages={messages} streaming={streaming} />
      <ChatForm disabled={streaming} onSend={send} />
    </main>
  );
}
