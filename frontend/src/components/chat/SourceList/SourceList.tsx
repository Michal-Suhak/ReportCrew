import { sourceUrl, type CitedSource } from "@/lib/citations";
import { CitationButton } from "../CitationButton";
import styles from "./SourceList.module.css";

/** Cited sources with a link to the PDF page; the open one shows its text fragment. */
export function SourceList({
  sources,
  openId,
  onToggle,
}: {
  sources: CitedSource[];
  openId: number | null;
  onToggle: (id: number) => void;
}) {
  return (
    <ol className={styles.list}>
      {sources.map((s) => (
        <li key={s.id} className={styles.item}>
          <CitationButton number={s.number} active={openId === s.id} onClick={() => onToggle(s.id)} />{" "}
          <a href={sourceUrl(s)} target="_blank" rel="noreferrer">
            {s.filename}, p. {s.page}
          </a>
          {openId === s.id && <blockquote className={styles.fragment}>{s.text}</blockquote>}
        </li>
      ))}
    </ol>
  );
}
