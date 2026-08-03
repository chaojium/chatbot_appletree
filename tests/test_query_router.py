import unittest
from unittest.mock import patch

from app.query_router import (
    RouteAdjudication,
    parse_route_decision,
    resolve_ambiguous_route,
    safe_for_general_rag,
)
from app.rag_core import QueryIntent, build_answer


class QueryRouterTests(unittest.TestCase):
    @patch("app.rag_core.build_catalog_answer")
    @patch("app.rag_core.build_rag_answer")
    @patch("app.rag_core.resolve_ambiguous_route")
    @patch("app.rag_core.classify_query_intent")
    @patch("app.rag_core.build_state_scope_clarification_answer", return_value=None)
    def test_low_confidence_resolution_reaches_general_rag(
        self,
        _mock_clarification,
        mock_classify,
        mock_resolve,
        mock_build_rag,
        mock_build_catalog,
    ):
        mock_classify.return_value = QueryIntent(route="catalog")
        mock_resolve.return_value = RouteAdjudication(
            route="rag",
            confidence=0.50,
            source="low_confidence_fallback",
            reason="Ambiguous specialized routing.",
        )
        mock_build_rag.return_value = {"answer_mode": "llm"}
        index = type("IndexStub", (), {"states": []})()

        response = build_answer(
            "Which states submitted reports with community activities?",
            index,
        )

        self.assertEqual(response["answer_mode"], "llm")
        mock_build_rag.assert_called_once()
        mock_build_catalog.assert_not_called()

    @patch("app.query_router.generate_route_decision")
    @patch("app.query_router.llm_is_configured", return_value=True)
    def test_high_confidence_llm_adjudicates_ambiguous_route(
        self,
        _mock_configured,
        mock_generate,
    ):
        mock_generate.return_value = (
            '{"route":"cross_state_summary","confidence":0.86,'
            '"reason":"The question asks for content evidence across states."}'
        )

        decision = resolve_ambiguous_route(
            "Which states submitted reports with vapor intrusion activities?",
            [],
            "rag",
        )

        self.assertEqual(decision.route, "cross_state_summary")
        self.assertEqual(decision.source, "llm")

    @patch("app.query_router.generate_route_decision")
    @patch("app.query_router.llm_is_configured", return_value=True)
    def test_low_confidence_ambiguous_route_falls_back_to_rag(
        self,
        _mock_configured,
        mock_generate,
    ):
        mock_generate.return_value = (
            '{"route":"catalog","confidence":0.42,"reason":"Ambiguous wording."}'
        )

        decision = resolve_ambiguous_route(
            "Which reports provided information about community work?",
            [],
            "catalog",
        )

        self.assertEqual(decision.route, "rag")
        self.assertEqual(decision.source, "low_confidence_fallback")

    @patch("app.query_router.generate_route_decision")
    @patch("app.query_router.llm_is_configured", return_value=True)
    def test_invalid_llm_output_safely_falls_back_to_rag(
        self,
        _mock_configured,
        mock_generate,
    ):
        mock_generate.return_value = "not json"

        decision = resolve_ambiguous_route(
            "Which reports provided information about community work?",
            [],
            "catalog",
        )

        self.assertEqual(decision.route, "rag")
        self.assertEqual(decision.source, "low_confidence_fallback")

    @patch("app.query_router.generate_route_decision")
    @patch("app.query_router.llm_is_configured", return_value=True)
    def test_protected_route_never_calls_llm(
        self,
        _mock_configured,
        mock_generate,
    ):
        decision = resolve_ambiguous_route(
            "How many completed health consultations did every state report?",
            [],
            "structured_analytics",
        )

        self.assertEqual(decision.route, "structured_analytics")
        self.assertEqual(decision.source, "rule")
        mock_generate.assert_not_called()

    def test_general_rag_fallback_rejects_exact_and_complete_questions(self):
        self.assertFalse(
            safe_for_general_rag(
                "How many completed activities did every state report?"
            )
        )
        self.assertFalse(
            safe_for_general_rag(
                "Which states had no vapor intrusion activities?"
            )
        )
        self.assertTrue(
            safe_for_general_rag(
                "What do the reports say about community engagement?"
            )
        )

    def test_route_parser_rejects_unknown_route(self):
        with self.assertRaises(ValueError):
            parse_route_decision(
                '{"route":"unrestricted_llm","confidence":0.99,"reason":"No."}'
            )


if __name__ == "__main__":
    unittest.main()
