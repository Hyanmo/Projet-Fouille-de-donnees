"""Exercise the actual MCP protocol and stdio subprocess with deterministic fixtures."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from test_analysis_workflow import write_fixture
from test_diagnosis import write_diagnosis_fixture
from agent_system.diagnosis import DiagnosisRequest, run_reference
from agent_system.analysis_tools import AnalysisTools
from agent_system.mcp_client import EvidenceMCPError, _validate_coverage, monthly_evidence, open_evidence_mcp


class EvidenceMCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.outputs = Path(directory.name)
        write_fixture(self.outputs)

    async def test_real_discovery_and_reference_parity(self):
        reference = AnalysisTools(self.outputs)
        reference.bind("data", "data").call("validate_sources")
        expected = reference.bind("customer", "customer").call("cohorts", horizon_days=30)
        async with open_evidence_mcp("customer", self.outputs) as client:
            self.assertTrue(client.protocol)
            self.assertEqual(set(client.tools), {"scope", "cohorts"})
            self.assertTrue(client.tools["cohorts"].annotations.readOnlyHint)
            self.assertEqual(await client.call("cohorts", horizon_days=30), expected)
            self.assertEqual(client.trace[-1]["evidence_ref"], expected["fact_id"])

    async def test_denies_wrong_role_and_unevaluated_arguments(self):
        async with open_evidence_mcp("customer", self.outputs) as client:
            with self.assertRaisesRegex(EvidenceMCPError, "not available"):
                await client.call("forecast")
            raw = await client._session.call_tool("forecast", {})
            self.assertTrue(raw.isError, "Server must reject an unregistered capability itself")
            with self.assertRaisesRegex(EvidenceMCPError, "Unexpected arguments"):
                await client.call("cohorts", horizon_days=30, role="sales")
            with self.assertRaises(EvidenceMCPError):
                await client.call("cohorts", horizon_days=15)
            self.assertEqual([row["status"] for row in client.trace], ["failed"] * 3)
            self.assertEqual((await client.call("scope"))["currency"], "BRL")

    async def test_integrity_failure_is_closed(self):
        (self.outputs / "daily_sales.csv").write_text("changed after export")
        async with open_evidence_mcp("data", self.outputs) as client:
            self.assertEqual(set(client.tools), {"scope", "calendar", "validate_sources"})
            with self.assertRaisesRegex(EvidenceMCPError, "来源已变化"):
                await client.call("validate_sources")
            with self.assertRaises(EvidenceMCPError):
                await client.call("calendar")

    async def test_sales_and_reviews_provide_real_facts(self):
        async with open_evidence_mcp("sales", self.outputs) as client:
            self.assertEqual(set(client.tools), {"scope", "anomalies", "forecast", "intervals"})
            self.assertEqual((await client.call("anomalies", dimension="customer_state"))["values"]["decline_candidates"], 1)
            self.assertEqual((await client.call("forecast"))["values"]["test_days"], 56)
        async with open_evidence_mcp("satisfaction", self.outputs) as client:
            self.assertEqual(set(client.tools), {"scope", "satisfaction"})
            self.assertEqual((await client.call("satisfaction"))["fact_id"], "satisfaction.overall")


    async def test_monthly_diagnosis_preserves_scope_and_direct_reference(self):
        write_diagnosis_fixture(self.outputs)
        request = DiagnosisRequest("2018-06", categories=("X",))
        evidence, trace = await monthly_evidence(request, self.outputs)
        self.assertEqual(evidence, run_reference(self.outputs, request)["evidence"])
        self.assertEqual(evidence["facts"]["sales.change_brl"], 40.)
        self.assertEqual(trace["calls"][0]["tool"], "monthly_diagnosis")
        self.assertEqual(trace["calls"][0]["transport"], "mcp/stdio")
        self.assertEqual(trace["calls"][0]["evidence_ref"], "diagnosis.monthly")
        self.assertTrue(trace["protocol"])
        async with open_evidence_mcp("sales", self.outputs) as client:
            result = await client._session.call_tool("monthly_diagnosis", {"month": "2018-06"})
            self.assertTrue(result.isError)

    async def test_supervisor_followup_matches_scope_and_skips_clean_requests(self):
        write_diagnosis_fixture(self.outputs)
        # Pad the fixture before May so it does not count as a boundary month.
        orders_path = self.outputs / "orders_prepared.csv"
        orders = pd.read_csv(orders_path)
        earlier = orders.iloc[[0]].assign(order_id="e", purchase_date="2018-04-30")
        pd.concat([orders, earlier], ignore_index=True).to_csv(orders_path, index=False)
        request = DiagnosisRequest("2018-06", ("SP",))
        evidence, trace = await monthly_evidence(request, self.outputs, supervisor_review=True)
        self.assertEqual(trace["supervisor_review"]["status"], "not_needed")
        self.assertEqual(len(trace["calls"]), 1)
        self.assertNotIn("quality.monthly_coverage", evidence["facts"])

        # Smaller monthly total but larger mean per calendar day; do not
        # report the total trend as a daily trend or widen SP to all states.
        lines = self.outputs / "items_prepared.csv"
        items = pd.read_csv(lines)
        items.loc[items.order_id == "c", "price"] = 98
        items.to_csv(lines, index=False)
        evidence, trace = await monthly_evidence(request, self.outputs, supervisor_review=True)
        self.assertEqual(trace["supervisor_review"]["reasons"], ["monthly_daily_direction_mismatch"])
        self.assertEqual(trace["supervisor_review"]["status"], "verified")
        self.assertEqual([c["tool"] for c in trace["calls"]], ["monthly_diagnosis", "monthly_coverage"])
        rows = evidence["facts"]["quality.monthly_coverage"]
        self.assertEqual(rows["previous"]["source_record_days"], 2)
        self.assertEqual(rows["previous"]["scoped_sales_days"], 1)
        self.assertEqual(rows["current"]["scoped_orders"], 1)

    async def test_supervisor_checks_sparse_coverage_and_server_blocks_wrong_role(self):
        write_diagnosis_fixture(self.outputs)
        request = DiagnosisRequest("2018-08", ("SP",))
        evidence, trace = await monthly_evidence(request, self.outputs, supervisor_review=True)
        self.assertIn("coverage_or_sparse_orders", trace["supervisor_review"]["reasons"])
        self.assertTrue(evidence["warnings"])
        self.assertEqual(evidence["facts"]["quality.monthly_coverage"]["current"]["source_record_days"], 0)
        async with open_evidence_mcp("sales", self.outputs) as client:
            response = await client._session.call_tool("monthly_coverage", {"month": "2018-08"})
            self.assertTrue(response.isError)
        packet = dict(fact_id="quality.monthly_coverage", request=evidence["request"], sources=[],
                      periods=evidence["facts"]["quality.monthly_coverage"])
        with self.assertRaisesRegex(ValueError, "来源不一致"):
            _validate_coverage(packet, evidence, evidence["request"])

    async def test_monthly_diagnosis_rejects_bad_filter_closed(self):
        write_diagnosis_fixture(self.outputs)
        request = DiagnosisRequest("2018-06", states=("XX",))
        with self.assertRaisesRegex(EvidenceMCPError, "未知州"):
            await monthly_evidence(request, self.outputs)
