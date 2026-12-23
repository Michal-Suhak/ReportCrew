import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import type { Source } from "@/types";
import { Answer } from "./Answer";

const sources: Source[] = [
  { id: 1, filename: "pko.pdf", page: 36, text: "Net profit amounted to PLN 9,304 million." },
  { id: 2, filename: "pko.pdf", page: 91, text: "Not cited in the answer." },
];

describe("Answer", () => {
  it("lists only the cited sources, linked to the PDF page", () => {
    render(<Answer text="Net profit was PLN 9,304 m [1]." sources={sources} />);

    const link = screen.getByRole("link", { name: "pko.pdf, p. 36" });
    expect(link).toHaveAttribute("href", "/api/documents/pko.pdf#page=36");
    expect(screen.queryByText(/p\. 91/)).not.toBeInTheDocument();
  });

  it("shows the source fragment after clicking the citation, hides it on second click", async () => {
    const user = userEvent.setup();
    render(<Answer text="Net profit was PLN 9,304 m [1]." sources={sources} />);
    const [citation] = screen.getAllByRole("button", { name: "1" });

    expect(screen.queryByText(sources[0].text)).not.toBeInTheDocument();
    await user.click(citation);
    expect(screen.getByText(sources[0].text)).toBeInTheDocument();
    await user.click(citation);
    expect(screen.queryByText(sources[0].text)).not.toBeInTheDocument();
  });

  it("renumbers citations from 1 in order of use, keeping the right source", async () => {
    const user = userEvent.setup();
    render(<Answer text="Profit [2]. Earlier figures [1]." sources={sources} />);

    const links = screen.getAllByRole("link").map((a) => a.textContent);
    expect(links).toEqual(["pko.pdf, p. 91", "pko.pdf, p. 36"]);

    // "1" is the first citation in the text, i.e. retrieval source 2.
    await user.click(screen.getAllByRole("button", { name: "1" })[0]);
    expect(screen.getByText(sources[1].text)).toBeInTheDocument();
  });

  it("keeps a citation of an unknown source as plain text", () => {
    render(<Answer text="Revenue grew [7]." sources={sources} />);

    expect(screen.getByText("[7]", { exact: false })).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(screen.queryByRole("list")).not.toBeInTheDocument();
  });
});
