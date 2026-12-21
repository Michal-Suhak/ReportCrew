"""MCP server (FastMCP) with tools for querying the table of report figures.

TODO (week 5): real SQL queries against Postgres.
"""

from fastmcp import FastMCP

mcp = FastMCP("reportcrew")


@mcp.tool
def ping() -> str:
    """Check that the server is alive."""
    return "pong"


if __name__ == "__main__":
    mcp.run()
