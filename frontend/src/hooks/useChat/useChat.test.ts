import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { streamChat, type ChatEvent } from "@/api/chat";
import { useChat } from "./useChat";

vi.mock("@/api/chat", () => ({ streamChat: vi.fn() }));

function replyWith(events: ChatEvent[], error?: Error) {
  vi.mocked(streamChat).mockImplementation(async function* () {
    yield* events;
    if (error) throw error;
  });
}

const source = { id: 1, filename: "pko.pdf", page: 36, text: "Net profit…" };

describe("useChat", () => {
  beforeEach(() => vi.mocked(streamChat).mockReset());

  it("adds the question and streams sources and tokens into the answer", async () => {
    replyWith([
      { type: "sources", sources: [source] },
      { type: "token", text: "PLN 9,304 m" },
      { type: "token", text: " [1]" },
      { type: "done" },
    ]);
    const { result } = renderHook(() => useChat());

    await act(() => result.current.send("Net profit?"));

    expect(result.current.messages).toEqual([
      { role: "user", text: "Net profit?" },
      { role: "assistant", text: "PLN 9,304 m [1]", sources: [source] },
    ]);
    expect(result.current.streaming).toBe(false);
  });

  it("drops the started answer on reset", async () => {
    replyWith([
      { type: "token", text: "W 20" },
      { type: "reset" },
      { type: "token", text: "W 2024" },
      { type: "done" },
    ]);
    const { result } = renderHook(() => useChat());

    await act(() => result.current.send("Zysk?"));

    expect(result.current.messages[1]).toEqual({ role: "assistant", text: "W 2024" });
  });

  it("shows the server error message", async () => {
    replyWith([{ type: "error", message: "Could not answer right now." }]);
    const { result } = renderHook(() => useChat());

    await act(() => result.current.send("Net profit?"));

    expect(result.current.messages[1]).toEqual({
      role: "assistant",
      text: "Could not answer right now.",
      error: true,
    });
  });

  it("shows a connection error when the stream breaks", async () => {
    replyWith([{ type: "token", text: "partial" }], new Error("network"));
    const { result } = renderHook(() => useChat());

    await act(() => result.current.send("Net profit?"));

    expect(result.current.messages[1]).toMatchObject({
      text: "Connection error. Please try again.",
      error: true,
    });
    expect(result.current.streaming).toBe(false);
  });

  it("asks follow-ups in the same conversation and starts a new one on request", async () => {
    replyWith([{ type: "done" }]);
    const { result } = renderHook(() => useChat());

    await act(() => result.current.send("KGHM net profit 2024?"));
    await act(() => result.current.send("And PKO?"));
    act(() => result.current.newConversation());
    await act(() => result.current.send("CD Projekt?"));

    const threads = vi.mocked(streamChat).mock.calls.map(([, threadId]) => threadId);
    expect(threads[0]).toBe(threads[1]);
    expect(threads[2]).not.toBe(threads[0]);
    expect(result.current.messages[0]).toEqual({ role: "user", text: "CD Projekt?" });
  });
});
