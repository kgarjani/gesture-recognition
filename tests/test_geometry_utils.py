"""Tests for geometry utility functions."""

import math
import numpy as np
import pytest

from src.gesture_classifier import angle_3pts, distance


class TestAngle3Pts:
    """Tests for the angle_3pts function."""

    def test_right_angle(self):
        """90-degree angle."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 0.0])
        angle = angle_3pts(a, b, c)
        assert abs(angle - 90.0) < 1.0

    def test_straight_line(self):
        """180-degree angle (straight line)."""
        a = np.array([-1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([1.0, 0.0, 0.0])
        angle = angle_3pts(a, b, c)
        assert abs(angle - 180.0) < 1.0

    def test_zero_angle(self):
        """0-degree angle (same direction)."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([2.0, 0.0, 0.0])
        angle = angle_3pts(a, b, c)
        assert abs(angle - 0.0) < 1.0

    def test_45_degree_angle(self):
        """45-degree angle."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([1.0, 1.0, 0.0])
        angle = angle_3pts(a, b, c)
        assert abs(angle - 45.0) < 1.0

    def test_degenerate_zero_length(self):
        """Degenerate case: point at vertex."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])  # same as a
        c = np.array([0.0, 1.0, 0.0])
        angle = angle_3pts(a, b, c)
        assert angle == 0.0

    def test_3d_angle(self):
        """Angle in 3D space."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 0.0, 1.0])
        angle = angle_3pts(a, b, c)
        assert abs(angle - 90.0) < 1.0


class TestDistance:
    """Tests for the distance function."""

    def test_zero_distance(self):
        a = np.array([1.0, 2.0, 3.0])
        assert distance(a, a) == 0.0

    def test_unit_distance(self):
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        assert abs(distance(a, b) - 1.0) < 1e-6

    def test_3d_distance(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 6.0, 3.0])
        expected = math.sqrt(9 + 16)  # 5.0
        assert abs(distance(a, b) - expected) < 1e-6
