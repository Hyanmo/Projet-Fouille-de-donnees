"""Open a role-bound Olist MCP session and call verified local analysis tools."""
import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
import json
from pathlib import Path
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .analysis_tools import PERMISSIONS
from .paths import ANALYSIS_OUTPUTS
from .diagnosis import DiagnosisRequest, validate_evidence
from .mcp_server import MCP_TOOLS

PROJECT = Path(__file__).resolve().parents[1]


class EvidenceMCPError(RuntimeError):
    """The MCP server rejected a tool request or returned invalid data."""


class EvidenceMCP:
    def __init__(self, session, role, tools, protocol):
        self._session = session
        self.role, self.protocol = role, protocol
        self.tools = {tool.name: tool for tool in tools}
        self.trace = []

    async def call(self, name, **arguments):
        event = {"role": self.role, "tool": name, "parameters": arguments, "transport": "mcp/stdio"}
        started = time.monotonic()
        try:
            if name not in self.tools:
                raise EvidenceMCPError(f"Tool not available to role {self.role}: {name}")
            # FastMCP may ignore unknown arguments; reject those explicitly at this boundary.
            properties = self.tools[name].inputSchema.get("properties", {})
            if set(arguments) - properties.keys():
                raise EvidenceMCPError(f"Unexpected arguments for {name}")
            result = await self._session.call_tool(name, arguments)
            if result.isError:
                detail = "; ".join(c.text for c in result.content if c.type == "text")
                raise EvidenceMCPError(detail or f"MCP tool failed: {name}")
            output = result.structuredContent
            if not isinstance(output, dict):
                raise EvidenceMCPError(f"Missing structured result for {name}")
            event.update(status="success", evidence_ref=output.get("fact_id"))
            return output
        except Exception as exc:
            event.update(status="failed", error=str(exc))
            raise
        finally:
            event["seconds"] = time.monotonic() - started
            self.trace.append(event)


@asynccontextmanager
async def open_evidence_mcp(role: str, outputs: Path = ANALYSIS_OUTPUTS):
    # The application chooses this role. Model tools receive this session, not a way to launch another role.
    if role not in PERMISSIONS:
        raise ValueError("Invalid MCP role")
    params = StdioServerParameters(
        command=sys.executable, cwd=PROJECT,
        args=["-m", "agent_system.mcp_server", "--role", role, "--outputs", str(Path(outputs).resolve())],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30)) as session:
            initialized = await session.initialize()
            response = await session.list_tools()
            permitted = MCP_TOOLS[role]
            if response.nextCursor or {tool.name for tool in response.tools} != permitted:
                raise EvidenceMCPError(f"Unexpected tool list for {role}")
            yield EvidenceMCP(session, role, response.tools, initialized.protocolVersion)


def _followup_reasons(evidence):
    facts = evidence["facts"]
    daily = facts["sales.current_daily_brl"] - facts["sales.previous_daily_brl"]
    daily_direction = "decline" if daily < -.005 else "increase" if daily > .005 else "unchanged"
    reasons = []
    if evidence["warnings"]:
        reasons.append("coverage_or_sparse_orders")
    if daily_direction != evidence["direction"]:
        reasons.append("monthly_daily_direction_mismatch")
    return reasons


def _validate_coverage(coverage, evidence, params):
    if (coverage["fact_id"] != "quality.monthly_coverage" or coverage["request"] != params
            or coverage["sources"] != evidence["sources"]):
        raise ValueError("追加检查的范围或来源不一致")
    rows = coverage["periods"]
    if set(rows) != {"previous", "current"}:
        raise ValueError("追加检查时间不一致")
    for period, row in rows.items():
        days, source, scoped, orders = (row[k] for k in (
            "calendar_days", "source_record_days", "scoped_sales_days", "scoped_orders"))
        if (row["month"] != evidence["periods"][period]
                or days != evidence["periods"][f"{period}_days"]
                or orders != evidence["facts"][f"sales.{period}_orders"]
                or any(type(value) is not int for value in (days, source, scoped, orders))
                or not 0 <= scoped <= min(source, orders)
                or not source <= days):
            raise ValueError("追加检查与原证据不一致")
    return rows


async def monthly_evidence(request: DiagnosisRequest, outputs: Path = ANALYSIS_OUTPUTS, *,
                           supervisor_review=False):
    """Fetch one coherent snapshot; optionally run one targeted supervisor check."""
    params = {"month": request.month, "states": list(request.states),
              "categories": list(request.categories)}
    try:
        async with open_evidence_mcp("supervisor", outputs) as client:
            response = await client.call("monthly_diagnosis", **params)
            evidence = response["evidence"]
            if (response["fact_id"] != "diagnosis.monthly" or evidence["request"] != params
                    or evidence["periods"]["current"] != request.month
                    or evidence["validation"] != validate_evidence(evidence)):
                raise ValueError("返回的范围或校验结果不匹配")
            review = None
            if supervisor_review:
                reasons = _followup_reasons(evidence)
                review = {"source": "supervisor_policy", "reasons": reasons, "status": "not_needed"}
                if reasons:
                    additional = await client.call("monthly_coverage", **params)
                    rows = _validate_coverage(additional, evidence, params)
                    evidence["facts"]["quality.monthly_coverage"] = rows
                    review.update(status="verified", evidence_ref=additional["fact_id"])
            metadata = {"protocol": client.protocol, "calls": list(client.trace)}
            if review is not None:
                metadata["supervisor_review"] = review
    except Exception as exc:
        # stdio's task group can wrap the original protocol error in an ExceptionGroup.
        while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        raise EvidenceMCPError(f"月度诊断 MCP 未取得一致证据：{exc}") from exc
    return evidence, metadata


async def _demo(args):
    async with open_evidence_mcp(args.role) as client:
        value = await client.call(args.tool, **args.arguments) if args.tool else sorted(client.tools)
        print(json.dumps({"protocol": client.protocol, "role": client.role, "result": value,
                          "trace": client.trace}, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=tuple(PERMISSIONS), required=True)
    parser.add_argument("tool", nargs="?", help="Omit to discover this role's tools")
    parser.add_argument("--args", default="{}", help="A JSON object of tool arguments")
    args = parser.parse_args()
    try:
        args.arguments = json.loads(args.args)
    except ValueError:
        parser.error("--args must be a JSON object")
    if not isinstance(args.arguments, dict):
        parser.error("--args must be a JSON object")
    asyncio.run(_demo(args))


if __name__ == "__main__":
    main()
