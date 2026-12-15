"""Local read-only MCP tools over the verified Olist evidence snapshot."""
import argparse
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .analysis_tools import AnalysisTools, PERMISSIONS
from .paths import ANALYSIS_OUTPUTS
from .diagnosis import DiagnosisRequest, monthly_coverage, run_reference

# Upstream context and the final audit belong to the orchestrator, not MCP.
ROLES = tuple(PERMISSIONS)
MCP_TOOLS = {role: names - {"upstream", "audit"} for role, names in PERMISSIONS.items()}
MCP_TOOLS["supervisor"].update({"monthly_diagnosis", "monthly_coverage"})
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                            idempotentHint=True, openWorldHint=False)


def build_server(role: str, outputs: Path = ANALYSIS_OUTPUTS) -> FastMCP:
    if role not in ROLES:
        raise ValueError("Invalid MCP role")
    server = FastMCP("olist-evidence", log_level="WARNING")
    snapshot, integrity = None, None

    def snapshot_for_role():
        nonlocal snapshot, integrity
        if snapshot is None:
            checked = AnalysisTools(outputs)
            verified = checked.bind("data", "data").call("validate_sources")
            snapshot, integrity = checked, verified
        task = "plan" if role == "supervisor" else role
        return snapshot.bind(role, task)

    @server.tool(annotations=READ_ONLY, structured_output=True)
    def scope() -> dict[str, Any]:
        """Read the verified observation window and currency of the historical dataset."""
        return snapshot_for_role().call("scope")

    if role == "supervisor":
        @server.tool(annotations=READ_ONLY, structured_output=True)
        def monthly_diagnosis(month: str, states: list[str] | None = None,
                              categories: list[str] | None = None) -> dict[str, Any]:
            """Compute aggregate facts for adjacent months within the exact requested filters."""
            request = DiagnosisRequest(month, tuple(states or ()), tuple(categories or ()))
            return {"fact_id": "diagnosis.monthly", "evidence": run_reference(outputs, request)["evidence"]}

        @server.tool(name="monthly_coverage", annotations=READ_ONLY, structured_output=True)
        def coverage(month: str, states: list[str] | None = None,
                     categories: list[str] | None = None) -> dict[str, Any]:
            """Check observed calendar days and days with qualifying sales in the same scope."""
            return monthly_coverage(outputs, DiagnosisRequest(month, tuple(states or ()), tuple(categories or ())))

    if role == "data":
        @server.tool(annotations=READ_ONLY, structured_output=True)
        def validate_sources() -> dict[str, Any]:
            """Return integrity evidence for the fixed, verified source manifest."""
            snapshot_for_role()
            return integrity

        @server.tool(annotations=READ_ONLY, structured_output=True)
        def calendar() -> dict[str, Any]:
            """Return calendar coverage and data-quality caveats."""
            return snapshot_for_role().call("calendar")

    if role == "sales":
        @server.tool(annotations=READ_ONLY, structured_output=True)
        def anomalies(dimension: Literal["category", "customer_state"] = "category") -> dict[str, Any]:
            """Read the largest historical decline candidates by category or customer state."""
            return snapshot_for_role().call("anomalies", dimension=dimension)

        @server.tool(annotations=READ_ONLY, structured_output=True)
        def forecast() -> dict[str, Any]:
            """Read held-out reference forecast errors, not a current prediction."""
            return snapshot_for_role().call("forecast")

        @server.tool(annotations=READ_ONLY, structured_output=True)
        def intervals() -> dict[str, Any]:
            """Read empirical interval coverage and forecast horizon limits."""
            return snapshot_for_role().call("intervals")

    if role == "customer":
        @server.tool(annotations=READ_ONLY, structured_output=True)
        def cohorts(horizon_days: Literal[30, 60, 90] = 90) -> dict[str, Any]:
            """Read aggregate repeat purchasing using only complete follow-up cohorts."""
            return snapshot_for_role().call("cohorts", horizon_days=horizon_days)

    if role == "satisfaction":
        @server.tool(annotations=READ_ONLY, structured_output=True)
        def satisfaction(dimension: Literal["overall", "category", "customer_state"] = "overall") -> dict[str, Any]:
            """Read aggregate review and delivery evidence, with separate denominators."""
            return snapshot_for_role().call("satisfaction", dimension=dimension)

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--outputs", type=Path, default=ANALYSIS_OUTPUTS,
                        help="Trusted local operator configuration, never a tool argument")
    args = parser.parse_args()
    build_server(args.role, args.outputs).run(transport="stdio")


if __name__ == "__main__":
    main()
