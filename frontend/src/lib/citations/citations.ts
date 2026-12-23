import type { Source } from "@/types";

/** Answer text split into plain text and citation numbers, e.g. `"PLN 9 bn [2]."` → `["PLN 9 bn ", 2, "."]`. */
export type AnswerPart = string | number;

const CITATION = /\[(\d+)\]/g;

export function splitCitations(text: string): AnswerPart[] {
  const parts: AnswerPart[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    parts.push(Number(match[1]));
    last = match.index + match[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

/** A cited source with its display number: 1 for the first source cited in the answer, 2 for the next... */
export type CitedSource = Source & { number: number };

/**
 * Sources cited in the text, in order of first citation; unknown ids are skipped.
 *
 * The model cites sources by their retrieval id (e.g. [2], [5]); users see them renumbered 1, 2...
 */
export function citedSources(text: string, sources: Source[]): CitedSource[] {
  const byId = new Map(sources.map((s) => [s.id, s]));
  const ids = new Set(splitCitations(text).filter((p) => typeof p === "number"));
  return [...ids]
    .flatMap((id) => byId.get(id) ?? [])
    .map((source, i) => ({ ...source, number: i + 1 }));
}

/** URL that opens the report PDF at the cited page. */
export function sourceUrl(source: Source): string {
  return `/api/documents/${encodeURIComponent(source.filename)}#page=${source.page}`;
}
