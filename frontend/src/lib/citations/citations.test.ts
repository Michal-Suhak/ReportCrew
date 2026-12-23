import { describe, expect, it } from "vitest";
import type { Source } from "@/types";
import { citedSources, sourceUrl, splitCitations } from "./citations";

const source = (id: number, page = id): Source => ({ id, filename: "pko bp.pdf", page, text: "" });

describe("splitCitations", () => {
  it("splits text around citation numbers", () => {
    expect(splitCitations("Profit was PLN 9 bn [2][5].")).toEqual(["Profit was PLN 9 bn ", 2, 5, "."]);
  });

  it("returns plain text unchanged", () => {
    expect(splitCitations("No sources.")).toEqual(["No sources."]);
  });

  it("leaves other brackets as text", () => {
    expect(splitCitations("See [note] and [2, 5].")).toEqual(["See [note] and [2, 5]."]);
  });
});

describe("citedSources", () => {
  it("keeps the order of first citation, without duplicates or unknown numbers", () => {
    const sources = [source(1), source(2), source(3)];
    const cited = citedSources("A [3]. B [1][3]. C [9].", sources);
    expect(cited.map((s) => s.id)).toEqual([3, 1]);
  });

  it("numbers cited sources 1, 2... in order of first citation", () => {
    const sources = [source(1), source(2), source(3)];
    expect(citedSources("A [3]. B [2].", sources).map((s) => [s.id, s.number])).toEqual([
      [3, 1],
      [2, 2],
    ]);
  });
});

describe("sourceUrl", () => {
  it("links to the PDF page and encodes the file name", () => {
    expect(sourceUrl(source(1, 36))).toBe("/api/documents/pko%20bp.pdf#page=36");
  });
});
