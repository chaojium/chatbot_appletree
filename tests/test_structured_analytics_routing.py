import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.rag_core import (
    AprIndex,
    SearchResult,
    add_answer_citations,
    build_answer,
    build_state_scope_clarification_answer,
    classify_query_intent,
    expand_state_markdown_headings,
    ensure_visible_metric_review_flags,
    filter_topic_candidates_locally,
    format_state_label,
    infer_report_years,
    needs_strict_metric_table_validation,
    requested_bounded_state_count,
    summarize_nonqualifying_metric_status,
    synthesize_cross_state_batch_summaries,
    validate_topic_candidates_with_llm,
)


class StructuredAnalyticsRoutingTests(unittest.TestCase):
    @patch("app.rag_core.generate_analyst_answer")
    @patch("app.rag_core.llm_is_configured", return_value=True)
    def test_cross_state_final_synthesis_adapts_to_original_question(
        self,
        _mock_configured,
        mock_generate,
    ):
        result = SearchResult(
            state="CA",
            source_file="CA APR.pdf",
            page=8,
            text="Provided technical assistance for site assessment.",
            score=5.0,
            categories=["TA"],
        )
        mock_generate.return_value = (
            "Types identified in the validated evidence include site-assessment "
            "support [CA APR.pdf, page 8]."
        )

        answer = synthesize_cross_state_batch_summaries(
            "What are the different types of Technical Assistance provided across all states?",
            "technical assistance",
            {"CA": [result]},
            [
                (
                    1,
                    [("CA", [result])],
                    "### California (CA)\n- Site-assessment support [CA APR.pdf, page 8].",
                )
            ],
            [],
        )

        self.assertIn("Types identified", answer)
        synthesis_prompt = mock_generate.call_args.args[0]
        self.assertIn("original user question", synthesis_prompt)
        self.assertIn("group related evidence thematically", synthesis_prompt)
        self.assertIn("California (CA)", synthesis_prompt)
        synthesis_evidence = mock_generate.call_args.args[1]
        self.assertEqual(synthesis_evidence[0]["evidence_type"], "validated_summary")

    def test_cross_state_scan_adds_vector_candidates_per_state(self):
        documents = [
            {
                "state": "CA",
                "source_file": "CA APR.pdf",
                "page": 1,
                "text": "The program completed a vapor intrusion investigation.",
            },
            {
                "state": "CA",
                "source_file": "CA APR.pdf",
                "page": 2,
                "text": "The team assessed contaminant migration from below grade into occupied structures.",
            },
            {
                "state": "NY",
                "source_file": "NY APR.pdf",
                "page": 4,
                "text": "Staff evaluated upward contaminant migration into residences.",
            },
        ]
        vector_calls = []

        def vector_search(query, allowed_indices=None, limit=3):
            vector_calls.append((query, allowed_indices, limit))
            return [(1, 0.82), (2, 0.76), (0, 0.41)]

        index = AprIndex.__new__(AprIndex)
        index.docs = documents
        index.states = ["CA", "NY"]
        index.doc_indices_by_state = {"CA": {0, 1}, "NY": {2}}
        index.vector_index = SimpleNamespace(search=vector_search)

        grouped = index.scan_topic(
            "vapor intrusion",
            max_per_state=8,
            vector_query="Which states investigated vapor entering occupied buildings?",
        )

        self.assertEqual(len(vector_calls), 1)
        self.assertIsNone(vector_calls[0][1])
        self.assertEqual(vector_calls[0][2], len(documents))
        self.assertEqual({result.page for result in grouped["CA"]}, {1, 2})
        self.assertEqual({result.page for result in grouped["NY"]}, {4})
        vector_only = next(result for result in grouped["NY"] if result.page == 4)
        self.assertEqual(vector_only.retrieval_methods, ["vector"])

        filtered, rejected = filter_topic_candidates_locally(
            "vapor intrusion",
            grouped,
            max_per_state=8,
        )
        self.assertIn("NY", filtered)
        self.assertNotIn("NY", rejected)

    @patch("app.rag_core.llm_is_configured", return_value=False)
    def test_vector_only_cross_state_candidate_requires_llm_validation(self, _mock_llm):
        keyword_result = SearchResult(
            state="CA",
            source_file="CA APR.pdf",
            page=1,
            text="The program completed a vapor intrusion investigation.",
            score=10.0,
            categories=[],
            retrieval_methods=["keyword_profile"],
        )
        vector_result = SearchResult(
            state="NY",
            source_file="NY APR.pdf",
            page=4,
            text="Staff evaluated upward contaminant migration into residences.",
            score=3.0,
            categories=[],
            retrieval_methods=["vector"],
        )

        confirmed, rejected, notes = validate_topic_candidates_with_llm(
            "Which states investigated vapor intrusion?",
            "vapor intrusion",
            {"CA": [keyword_result], "NY": [vector_result]},
        )

        self.assertEqual(list(confirmed), ["CA"])
        self.assertEqual(rejected, {})
        self.assertEqual(notes, [])

    def test_report_year_falls_back_to_explicit_apr_title(self):
        documents = [
            {
                "source_file": "TN Save As PDF Test.pdf",
                "page": 1,
                "chunk": 1,
                "text": (
                    "Tennessee APPLETREE Annual Performance Report (APR), "
                    "November 26, 2025. Form expiration date 10/31/2026."
                ),
            }
        ]
        self.assertEqual(
            infer_report_years("TN Save As PDF Test.pdf", documents),
            ["2025"],
        )

    def test_report_year_uses_reporting_period_end_not_start(self):
        documents = [
            {
                "source_file": "State report.pdf",
                "page": 2,
                "chunk": 1,
                "text": (
                    "During the reporting period from October 1, 2024, "
                    "through September 30, 2025, the program completed its work."
                ),
            }
        ]
        self.assertEqual(
            infer_report_years("State report.pdf", documents),
            ["2025"],
        )

    def test_filename_year_remains_authoritative(self):
        documents = [
            {
                "source_file": "RI APR 2024.pdf",
                "page": 1,
                "chunk": 1,
                "text": "Work plan includes activities scheduled in 2026.",
            }
        ]
        self.assertEqual(
            infer_report_years("RI APR 2024.pdf", documents),
            ["2024"],
        )

    def test_related_metric_inline_citation_is_added_to_clickable_payload(self):
        page_result = SearchResult(
            state="UT",
            source_file="UT APR 2025_edits.pdf",
            page=20,
            text="Made progress on two health consultations.",
            score=0.0,
            categories=["HC/PHA"],
        )
        index = SimpleNamespace(
            find_page=lambda source_file, page: (
                page_result
                if source_file == page_result.source_file and page == page_result.page
                else None
            )
        )
        citations = add_answer_citations(
            "Related evidence [UT APR 2025_edits.pdf, page 20]",
            [],
            index,
        )
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0]["source_file"], "UT APR 2025_edits.pdf")
        self.assertEqual(citations[0]["page"], 20)

    def test_nonqualifying_status_is_concise_and_metric_agnostic(self):
        raw = (
            "Actively worked on three of five projected deliverables. "
            "Completed a draft of one deliverable."
        )
        reason = summarize_nonqualifying_metric_status(raw, "requested deliverables")
        self.assertIn("progress/ongoing", reason)
        self.assertIn("draft", reason)
        self.assertIn("planned/projected", reason)
        self.assertNotIn("three of five", reason)
        self.assertNotIn("Actively worked", reason)

    @staticmethod
    def multi_year_index():
        states = ["AK", "GA", "RI", "WA", "WI"]
        state_to_files = {
            state: [f"{state} 2025.pdf"] for state in states
        }
        file_to_years = {
            f"{state} 2025.pdf": ["2025"] for state in states
        }
        for state in ["AK", "RI", "WA", "WI"]:
            state_to_files[state].append(f"{state} 2024.pdf")
            file_to_years[f"{state} 2024.pdf"] = ["2024"]
        return SimpleNamespace(
            states=states,
            state_to_files=state_to_files,
            file_to_years=file_to_years,
        )

    def test_all_four_states_without_scope_requests_clarification(self):
        response = build_answer(
            "Across all four states, what challenges recur year after year?",
            self.multi_year_index(),
        )
        self.assertEqual(response["answer_mode"], "clarification_required")
        self.assertEqual(response["clarification"]["expected_count"], 4)
        self.assertEqual(
            response["clarification"]["original_question"],
            "Across all four states, what challenges recur year after year?",
        )
        self.assertEqual(
            response["clarification"]["suggested_states"],
            ["AK", "RI", "WA", "WI"],
        )

    def test_bounded_scope_with_wrong_selected_count_requests_clarification(self):
        response = build_answer(
            "Across all four states, what challenges recur year after year?",
            self.multi_year_index(),
            ["AK", "RI", "WA"],
        )
        self.assertEqual(response["answer_mode"], "clarification_required")
        self.assertIn("I identified 3", response["answer"])

    def test_bounded_scope_with_matching_selected_count_proceeds(self):
        completed = {
            "answer": "comparison",
            "states": ["AK", "RI", "WA", "WI"],
            "citations": [],
            "results": [],
            "answer_mode": "llm",
        }
        with patch(
            "app.rag_core.build_rag_answer",
            return_value=completed,
        ):
            response = build_answer(
                "Across all four states, summarize recurring challenges.",
                self.multi_year_index(),
                ["AK", "RI", "WA", "WI"],
            )
        self.assertEqual(response["answer_mode"], "llm")

    def test_global_all_states_is_not_treated_as_missing_bounded_scope(self):
        self.assertIsNone(
            build_state_scope_clarification_answer(
                "Across all states, summarize recurring challenges.",
                self.multi_year_index(),
                [],
            )
        )

    def test_anaphoric_these_states_without_context_requests_clarification(self):
        response = build_state_scope_clarification_answer(
            "Compare these states year after year.",
            self.multi_year_index(),
            [],
        )
        self.assertIsNotNone(response)
        self.assertEqual(response["answer_mode"], "clarification_required")

    def test_numeric_bounded_state_scope_is_detected(self):
        self.assertEqual(
            requested_bounded_state_count("Compare outcomes across all 4 states."),
            4,
        )

    def test_state_label_uses_full_name_then_code(self):
        self.assertEqual(format_state_label("AK"), "Alaska (AK)")

    def test_code_only_markdown_heading_is_expanded(self):
        answer = "### AK\nEvidence text\n\n### RI: Finding"
        expanded = expand_state_markdown_headings(answer, ["AK", "RI"])
        self.assertIn("### Alaska (AK)", expanded)
        self.assertIn("### Rhode Island (RI): Finding", expanded)

    def test_annual_metric_table_requires_cell_level_validation(self):
        self.assertTrue(
            needs_strict_metric_table_validation(
                "Generate a markdown table showing annual counts for each uploaded year."
            )
        )

    def test_simple_metric_question_does_not_force_second_validation(self):
        self.assertFalse(
            needs_strict_metric_table_validation(
                "Which state reported the highest completed consultation count?"
            )
        )

    def test_conflicted_metric_cell_gets_visible_review_marker(self):
        answer = (
            "| State | soilSHOP |\n"
            "|---|---|\n"
            "| Georgia | 3 completed versus five held; conflicting evidence requires human review |"
        )
        revised = ensure_visible_metric_review_flags(answer)
        self.assertIn("⚠ REVIEW REQUIRED:", revised)

    def test_unlocated_conflict_gets_visible_review_section(self):
        answer = (
            "| State | soilSHOP |\n|---|---|\n| Georgia | 3 |\n\n"
            "The evidence is conflicting and needs human review."
        )
        revised = ensure_visible_metric_review_flags(answer)
        self.assertIn("## ⚠ Human review required", revised)

    def test_exact_activity_question_never_uses_summary_rag(self):
        intent = classify_query_intent("Which states have exactly one activity?", [])
        self.assertEqual(intent.route, "structured_analytics")

    def test_completed_metric_count_uses_structured_analytics(self):
        intent = classify_query_intent("How many completed health consultations did each state report?", [])
        self.assertEqual(intent.route, "structured_analytics")

    def test_inventory_report_count_stays_catalog(self):
        intent = classify_query_intent("How many APR reports are available?", [])
        self.assertEqual(intent.route, "catalog")

    def test_positive_topic_listing_stays_evidence_discovery(self):
        intent = classify_query_intent("List all states with vapor intrusion activities", [])
        self.assertEqual(intent.route, "cross_state_summary")

    def test_absence_listing_uses_structured_analytics(self):
        intent = classify_query_intent("List every state with no vapor intrusion activity", [])
        self.assertEqual(intent.route, "structured_analytics")

    def test_named_state_exact_comparison_uses_structured_analytics(self):
        intent = classify_query_intent(
            "How many completed Health Consultations and Public Health Assessments "
            "did the two programs report?",
            ["RI", "WA"],
        )
        self.assertEqual(intent.route, "structured_analytics")

    def test_annual_metric_table_uses_structured_analytics(self):
        intent = classify_query_intent(
            "Generate a markdown table with annual counts of completed soilSHOP "
            "activities and technical-assistance requests.",
            ["RI", "WA", "WI"],
        )
        self.assertEqual(intent.route, "structured_analytics")

    def test_cross_state_recurring_theme_question_uses_evidence_discovery(self):
        intent = classify_query_intent(
            "Across all states, summarize recurring public-health challenges "
            "and how strategies changed year after year.",
            [],
        )
        self.assertEqual(intent.route, "cross_state_summary")

    def test_cross_state_metric_ranking_uses_structured_analytics(self):
        intent = classify_query_intent(
            "Which state reported the highest completed health consultation count?",
            [],
        )
        self.assertEqual(intent.route, "structured_analytics")

    def test_cross_state_activity_types_use_evidence_discovery(self):
        intent = classify_query_intent(
            "What types of technical assistance were described across all states?",
            [],
        )
        self.assertEqual(intent.route, "cross_state_summary")

    def test_year_inventory_count_uses_catalog(self):
        intent = classify_query_intent("How many APR reports are available for 2025?", [])
        self.assertEqual(intent.route, "catalog")

    def test_named_state_metric_change_uses_structured_analytics(self):
        intent = classify_query_intent(
            "How did the total completed Health Consultation and Public Health "
            "Assessment count change from the first funding year to the most recent year?",
            ["RI"],
        )
        self.assertEqual(intent.route, "structured_analytics")

    def test_named_state_program_history_uses_rag(self):
        intent = classify_query_intent(
            "Did the program expand over the funding cycle? Give a year-by-year "
            "summary of its Choose Safe Places work.",
            ["RI"],
        )
        self.assertEqual(intent.route, "rag")

    def test_named_state_success_story_uses_rag(self):
        intent = classify_query_intent(
            "Summarize the success stories and major progress in the report.",
            ["TN"],
        )
        self.assertEqual(intent.route, "rag")

    def test_metric_peak_with_driver_uses_rag(self):
        intent = classify_query_intent(
            "Compare people reached over 2023-2025. Which year had the maximum "
            "reach, and what drove that peak?",
            ["RI"],
        )
        self.assertEqual(intent.route, "rag")

    def test_all_year_report_inventory_uses_catalog(self):
        intent = classify_query_intent(
            "Summarize the number of reports for each available fiscal year.",
            [],
        )
        self.assertEqual(intent.route, "catalog")

    def test_cross_state_metric_returns_provisional_llm_result_before_review(self):
        provisional = {
            "answer": "validated batch result",
            "states": ["CT"],
            "citations": [],
            "results": [],
            "answer_mode": "cross_state_metric",
        }
        index = SimpleNamespace(states=["CT", "RI"])
        with patch(
            "app.rag_core.build_cross_state_metric_answer",
            return_value=provisional,
        ):
            response = build_answer(
                "Which state reported the highest completed Health Consultation count?",
                index,
            )
        self.assertTrue(response["provisional"])
        self.assertTrue(response["review_required"])
        self.assertEqual(response["answer_mode"], "provisional_llm_validated_metric")
        self.assertIn("validated batch result", response["answer"])

    def test_named_state_metric_returns_provisional_llm_result_before_review(self):
        provisional = {
            "answer": "validated comparison",
            "states": ["RI", "WA"],
            "citations": [],
            "results": [],
            "answer_mode": "llm_provisional_metric",
        }
        index = SimpleNamespace(states=["RI", "WA"])
        with patch("app.rag_core.build_rag_answer", return_value=provisional):
            response = build_answer(
                "How many completed Health Consultations did RI report compared with WA?",
                index,
                ["RI", "WA"],
            )
        self.assertTrue(response["provisional"])
        self.assertTrue(response["review_required"])
        self.assertIn("validated comparison", response["answer"])


if __name__ == "__main__":
    unittest.main()
