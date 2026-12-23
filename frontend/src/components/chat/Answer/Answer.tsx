import { useState } from "react";
import { citedSources, splitCitations } from "@/lib/citations";
import type { Source } from "@/types";
import { CitationButton } from "../CitationButton";
import { SourceList } from "../SourceList";

/** Assistant answer with clickable citations (renumbered 1, 2... in order of use) and the cited sources. */
export function Answer({ text, sources }: { text: string; sources: Source[] }) {
  const [openId, setOpenId] = useState<number | null>(null);
  const toggle = (id: number) => setOpenId(openId === id ? null : id);
  const cited = citedSources(text, sources);
  const numberById = new Map(cited.map((s) => [s.id, s.number]));

  return (
    <>
      <span>
        {splitCitations(text).map((part, i) =>
          typeof part === "string" ? (
            <span key={i}>{part}</span>
          ) : numberById.has(part) ? (
            <CitationButton
              key={i}
              number={numberById.get(part)!}
              active={openId === part}
              onClick={() => toggle(part)}
            />
          ) : (
            <span key={i}>[{part}]</span>
          ),
        )}
      </span>
      {cited.length > 0 && <SourceList sources={cited} openId={openId} onToggle={toggle} />}
    </>
  );
}
