import styles from "./CitationButton.module.css";

export function CitationButton({
  number,
  active,
  onClick,
}: {
  number: number;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      className={active ? `${styles.citation} ${styles.active}` : styles.citation}
      onClick={onClick}
      title="Show source"
    >
      {number}
    </button>
  );
}
