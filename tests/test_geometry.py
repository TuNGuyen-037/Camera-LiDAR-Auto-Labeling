import unittest

import numpy as np

from src.geometry import (
    box_corners,
    points_in_box,
    pose_matrix,
    project_box,
    project_points,
    transform_points,
)


class GeometryTests(unittest.TestCase):
    def test_pose_and_point_transform(self):
        transform = pose_matrix(
            {"rotation": [1, 0, 0, 0], "translation": [1, 2, 3]}
        )
        np.testing.assert_allclose(
            transform_points(transform, np.array([[0, 0, 0]])),
            np.array([[1, 2, 3]]),
        )

    def test_box_corners_and_membership_respect_yaw(self):
        box = np.array([0, 0, 0, 4, 2, 2, np.pi / 2])
        corners = box_corners(box)
        self.assertEqual(corners.shape, (8, 3))
        inside = points_in_box(
            np.array([[0, 1.5, 0], [1.5, 0, 0], [0, 0, 1.1]]),
            box,
        )
        np.testing.assert_array_equal(inside, [True, False, False])

    def test_project_box_clips_and_projects_in_front(self):
        intrinsic = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
        transform = np.eye(4)
        transform[2, 3] = 5
        result = project_box(
            [0, 0, 0, 2, 2, 2, 0],
            transform,
            intrinsic,
            image_width=100,
            image_height=100,
        )
        self.assertIsNotNone(result)
        _, box2d = result
        np.testing.assert_allclose(box2d, [25, 25, 75, 75])

    def test_project_box_clips_edges_at_near_plane(self):
        intrinsic = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
        result = project_box(
            [0, 0, 0.5, 1, 1, 1, 0],
            np.eye(4),
            intrinsic,
            image_width=100,
            image_height=100,
        )
        self.assertIsNotNone(result)
        lines, _ = result
        self.assertTrue(all(np.isfinite(line).all() for line in lines))

    def test_project_points_excludes_behind_and_outside_points(self):
        intrinsic = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
        points = np.array([[0, 0, 5], [0, 0, -5], [10, 0, 5]])
        indices, pixels, depths = project_points(
            points, np.eye(4), intrinsic, image_width=100, image_height=100
        )
        np.testing.assert_array_equal(indices, [0])
        np.testing.assert_array_equal(pixels, [[50, 50]])
        np.testing.assert_allclose(depths, [5])


if __name__ == "__main__":
    unittest.main()
