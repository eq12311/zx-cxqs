"""Focused tests for depth-box cut-seam endpoint geometry."""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

import cv2
import numpy as np

from unboxing_vision.camera.frame import CameraFrame, CameraIntrinsics
from unboxing_vision.vision.box_recognition import (
    BoxRecognizer,
    _CutSeamSelectionDiagnostics,
    _estimate_cut_seam_boundary_endpoint,
    _fill_missing_cut_seam_depths,
    logger,
)


class CutSeamBoundaryGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.box_quad = np.asarray(
            [
                (100.0, 100.0),
                (900.0, 150.0),
                (850.0, 650.0),
                (50.0, 600.0),
            ],
            dtype=np.float32,
        )

    def test_left_and_right_sides_use_tilted_quadrilateral(self) -> None:
        edges = np.zeros((720, 1280), dtype=np.uint8)

        left = _estimate_cut_seam_boundary_endpoint(
            box_quad=self.box_quad,
            seam_slope=0.05,
            seam_intercept=310.0,
            box_lr=0,
            edges=edges,
        )
        right = _estimate_cut_seam_boundary_endpoint(
            box_quad=self.box_quad,
            seam_slope=0.05,
            seam_intercept=310.0,
            box_lr=1,
            edges=edges,
        )

        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        assert left is not None and right is not None
        self.assertAlmostEqual(left.final[0], 78.6, delta=1.0)
        self.assertAlmostEqual(right.final[0], 879.6, delta=1.0)
        self.assertFalse(left.vertical_refined)
        self.assertFalse(right.vertical_refined)

    def test_extends_short_candidate_line_to_carton_boundary(self) -> None:
        endpoint = _estimate_cut_seam_boundary_endpoint(
            box_quad=self.box_quad,
            seam_slope=0.05,
            seam_intercept=310.0,
            box_lr=1,
            edges=np.zeros((720, 1280), dtype=np.uint8),
        )

        self.assertIsNotNone(endpoint)
        assert endpoint is not None
        self.assertGreater(endpoint.final[0], 850.0)

    def test_nearby_side_aligned_edge_refines_geometric_intersection(self) -> None:
        edges = np.zeros((720, 1280), dtype=np.uint8)
        cv2.line(edges, (880, 300), (880, 410), 255, 1)

        endpoint = _estimate_cut_seam_boundary_endpoint(
            box_quad=self.box_quad,
            seam_slope=0.05,
            seam_intercept=310.0,
            box_lr=1,
            edges=edges,
        )

        self.assertIsNotNone(endpoint)
        assert endpoint is not None
        self.assertTrue(endpoint.vertical_refined)
        self.assertAlmostEqual(endpoint.final[0], 880.0, delta=2.0)

    def test_missing_local_edge_keeps_geometric_intersection(self) -> None:
        endpoint = _estimate_cut_seam_boundary_endpoint(
            box_quad=self.box_quad,
            seam_slope=0.05,
            seam_intercept=310.0,
            box_lr=1,
            edges=np.zeros((720, 1280), dtype=np.uint8),
        )

        self.assertIsNotNone(endpoint)
        assert endpoint is not None
        self.assertEqual(endpoint.final, endpoint.geometric)

    def test_invalid_endpoint_depth_does_not_move_boundary_and_is_filled(self) -> None:
        endpoint = _estimate_cut_seam_boundary_endpoint(
            box_quad=self.box_quad,
            seam_slope=0.05,
            seam_intercept=310.0,
            box_lr=1,
            edges=np.zeros((720, 1280), dtype=np.uint8),
        )
        filled_depths = _fill_missing_cut_seam_depths([None, 458.0, 462.0])

        self.assertIsNotNone(endpoint)
        assert endpoint is not None
        self.assertEqual(endpoint.final, endpoint.geometric)
        self.assertEqual(filled_depths, [458.0, 458.0, 462.0])

    def test_does_not_accept_intersection_outside_selected_side_segment(self) -> None:
        endpoint = _estimate_cut_seam_boundary_endpoint(
            box_quad=self.box_quad,
            seam_slope=0.0,
            seam_intercept=50.0,
            box_lr=1,
            edges=np.zeros((720, 1280), dtype=np.uint8),
        )

        self.assertIsNone(endpoint)


class CutSeamBoundaryIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.height = 720
        self.width = 1280
        self.frame = CameraFrame(
            color=np.zeros((self.height, self.width, 3), dtype=np.uint8),
            depth=np.zeros((self.height, self.width), dtype=np.uint16),
            intrinsics=CameraIntrinsics(
                self.width,
                self.height,
                self.width * 0.9,
                self.height * 1.6,
                self.width / 2,
                self.height / 2,
            ),
        )
        self.hough_lines = np.asarray([[[0, 60, 1000, 60]]], dtype=np.int32)
        self.selection = _CutSeamSelectionDiagnostics(
            line=(100, 360, 900, 360),
            contrast=60.0,
            vertical_gradient=30.0,
            quality_penalty=0.0,
            rgb_score=100.0,
            has_high_quality_competitor=True,
        )
        self.box_quad = np.asarray(
            [(100, 200), (900, 200), (900, 600), (100, 600)],
            dtype=np.float32,
        )

    def _run_right_cut_seam(self, box_mask_and_contour, samples, refined_box=None):
        recognizer = BoxRecognizer.__new__(BoxRecognizer)
        with ExitStack() as stack:
            stack.enter_context(
                patch("unboxing_vision.vision.box_recognition.cv2.HoughLinesP", return_value=self.hough_lines)
            )
            stack.enter_context(
                patch(
                    "unboxing_vision.vision.box_recognition._select_cut_seam_line_with_anchor",
                    return_value=self.selection,
                )
            )
            stack.enter_context(
                patch("unboxing_vision.vision.box_recognition._fit_cut_seam_line_ransac", return_value=None)
            )
            stack.enter_context(
                patch(
                    "unboxing_vision.vision.box_recognition._build_box_locate_depth_mask",
                    return_value=box_mask_and_contour,
                )
            )
            stack.enter_context(
                patch(
                    "unboxing_vision.vision.box_recognition._sample_cut_seam_depth_randomized",
                    side_effect=samples,
                )
            )
            depth_supported = stack.enter_context(
                patch(
                    "unboxing_vision.vision.box_recognition._find_cut_seam_depth_supported_endpoint",
                    side_effect=lambda frame, slope, intercept, endpoint_x, **kwargs: endpoint_x - 20,
                )
            )
            if refined_box is not None:
                stack.enter_context(
                    patch(
                        "unboxing_vision.vision.box_recognition._refine_box_quadrilateral",
                        return_value=refined_box,
                    )
                )
                stack.enter_context(
                    patch("unboxing_vision.vision.box_recognition.cv2.contourArea", return_value=10000.0)
                )
            info_log = stack.enter_context(patch.object(logger, "info"))
            result = recognizer._detect_box_cut_seam(self.frame, box_lr=1)
        return result, depth_supported, info_log

    def test_missing_depth_quad_uses_legacy_depth_supported_endpoint(self) -> None:
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        contour = np.asarray([[[0, 0]], [[100, 0]], [[100, 100]], [[0, 100]]], dtype=np.int32)
        result, depth_supported, info_log = self._run_right_cut_seam(
            (mask, None),
            lambda frame, px, py, **kwargs: 450.0,
        )

        self.assertIsNotNone(result)
        depth_supported.assert_called_once()
        self.assertEqual(result[0][-1][3:5], [880, 360])
        endpoint_log = next(
            call.args
            for call in info_log.call_args_list
            if "切缝端点来源" in call.args[0]
        )
        self.assertEqual(endpoint_log[2], "legacy_hough")
        self.assertEqual(endpoint_log[3], "depth_contour_missing")

    def test_depth_quad_keeps_endpoint_pixel_when_endpoint_sample_is_missing(self) -> None:
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        contour = np.asarray([[[0, 0]], [[100, 0]], [[100, 100]], [[0, 100]]], dtype=np.int32)
        result, depth_supported_mock, _ = self._run_right_cut_seam(
            (mask, contour),
            lambda frame, px, py, **kwargs: None if px == 900 else 450.0,
            refined_box=self.box_quad,
        )

        self.assertIsNotNone(result)
        depth_supported_mock.assert_not_called()
        self.assertEqual(result[0][-1][3:5], [900, 360])
        self.assertEqual(result[0][-1][2], result[0][-2][2])


if __name__ == "__main__":
    unittest.main()
