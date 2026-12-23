import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ChatForm } from "./ChatForm";

describe("ChatForm", () => {
  it("sends the trimmed question on Enter and clears the input", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    render(<ChatForm disabled={false} onSend={onSend} />);
    const input = screen.getByRole("textbox");

    await user.type(input, "  What was the net profit?  {Enter}");

    expect(onSend).toHaveBeenCalledWith("What was the net profit?");
    expect(input).toHaveValue("");
  });

  it("does not send an empty question", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    render(<ChatForm disabled={false} onSend={onSend} />);

    await user.type(screen.getByRole("textbox"), "   {Enter}");

    expect(onSend).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
  });

  it("is locked while an answer is streaming", () => {
    render(<ChatForm disabled={true} onSend={vi.fn()} />);

    expect(screen.getByRole("textbox")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
  });
});
