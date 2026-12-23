/** A report fragment the answer can cite as `[id]`. */
export type Source = { id: number; filename: string; page: number; text: string };

export type Message = {
  role: "user" | "assistant";
  text: string;
  sources?: Source[];
  error?: boolean;
};
