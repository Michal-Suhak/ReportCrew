# Backend conventions

## Imports

Put all imports at the top of the module (PEP 8), including in tests. No imports inside functions
and no `TYPE_CHECKING` blocks to defer them; dev-only dependencies (e.g. Docling) are imported
only by dev-only modules (ingest, evals), never by the API. The one exception: provider
modules picked by a setting (`app/rerankers/<provider>.py`) are loaded by name with
`importlib`, like LangChain's `init_chat_model`, so unused providers' dependencies stay optional.

## Docstrings

Use the D213 style for multi-line docstrings: the summary starts on the line after the opening `"""`.

```python
def get_queryset(self):
    """
    Return the QuerySet used to look up the object.

    Optional details go here.
    """
```

One-line docstrings stay on a single line: `"""Return the QuerySet."""`.

Test files (`tests/`) have no module docstring at the top.

## Database

- Use SQLAlchemy 2.0 ORM (async sessions from `app/db.py`), no raw SQL strings.
- Change the schema only through Alembic: edit `app/models.py`, then
  `uv run alembic revision --autogenerate -m "<what changed>"`, review the generated file, and
  `uv run alembic upgrade head`. Never edit a migration that is already committed.
