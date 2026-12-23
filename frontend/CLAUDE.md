# Frontend conventions

## Comments

- No header comment at the top of a file.
- Exported functions, types and components get a JSDoc comment (`/** ... */`) when their purpose or a non-obvious decision is not clear from the name and types.
- Inline `//` comments only for non-obvious logic.

## Structure

Grouped by file type; components grouped by area once there are several of them.

- `src/api/` – HTTP/SSE calls; typed results, no React.
- `src/hooks/<useName>/` – state and side effects (`useChat`); components stay presentational.
- `src/components/<area>/<Name>/` – one folder per component: `Name.tsx`, `Name.module.css`, `Name.test.tsx` (if tested), `index.ts` re-exporting it. Areas: `chat/`, later e.g. `agents/`; shared small UI pieces in `components/ui/`.
- `src/lib/<name>/` – pure functions, tested with Vitest.
- Components, hooks and lib modules all follow the same layout: a folder with the code, its test (and CSS Module), and `index.ts` re-exporting the public API.
- `src/types.ts` – types shared across folders.
- Import across folders with the `@/` alias (`@/lib/citations`), not `../../..`.

## Styling and tests

- Styles in a CSS Module next to the component (`Name.module.css`), no inline `style={{...}}`.
- Tests next to the code they test; `npm test` runs them (also in CI).
- Components and hooks: React Testing Library, testing behaviour as the user sees it (roles, text), not implementation. Test components with logic, not every presentational one.
