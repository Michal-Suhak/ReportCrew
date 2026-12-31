import type { Source } from "@/types";
import { postSse } from "./sse";

/**
 * Events of `/api/chat`: `sources` after each search (all sources of the conversation so far),
 * answer `token`s,
 * then `done` (or `error`). `reset` means the answer restarts: drop the text received so far.
 */
export type ChatEvent =
  | { type: "sources"; sources: Source[] }
  | { type: "token"; text: string }
  | { type: "reset" }
  | { type: "error"; message: string }
  | { type: "done" };

/** Ask `message` in the conversation `threadId`; the backend remembers its earlier turns. */
export async function* streamChat(
  message: string,
  threadId: string,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent> {
  for await (const ev of postSse("/api/chat", { message, thread_id: threadId }, signal)) {
    const data = JSON.parse(ev.data);
    switch (ev.event) {
      case "sources":
        yield { type: "sources", sources: data };
        break;
      case "token":
        yield { type: "token", text: data.text };
        break;
      case "reset":
        yield { type: "reset" };
        break;
      case "error":
        yield { type: "error", message: data.message };
        break;
      case "done":
        yield { type: "done" };
        break;
    }
  }
}
