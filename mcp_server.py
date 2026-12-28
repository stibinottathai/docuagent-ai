from mcp.server.fastmcp import FastMCP

# Create an MCP server instance
mcp = FastMCP("DocuAgent MCP Server")


@mcp.tool()
def calculate_leave(total: float, used: float) -> float:
    """Calculate remaining leave days by subtracting used days from total days."""
    return total - used


@mcp.tool()
def get_company_name() -> str:
    """Return the fictional company name used in DocuAgent AI."""
    return "NovaTech Solutions"


if __name__ == "__main__":
    # Start the MCP server using stdio transport (stdout is reserved for MCP messages)
    mcp.run(transport="stdio")
