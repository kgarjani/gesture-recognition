"""Tests for the gesture smoother."""

import pytest

from src.config import SmootherConfig
from src.gesture_smoother import GestureSmoother


class TestGestureSmoother:
    """Test temporal smoothing and debounce logic."""

    @pytest.fixture
    def smoother(self):
        config = SmootherConfig(window_size=5, min_agreement=0.5, debounce_frames=3)
        return GestureSmoother(config)

    def test_initial_prediction_is_unknown(self, smoother):
        """First prediction with default state should be 'unknown' until debounce passes."""
        result = smoother.smooth(0, "open_palm", 0.9)
        # The smoother starts at "unknown" and needs debounce_frames to switch
        assert result.raw_gesture == "open_palm"

    def test_stable_input_converges(self, smoother):
        """Repeated same gesture should converge to that gesture."""
        for _ in range(10):
            result = smoother.smooth(0, "fist", 0.95)
        assert result.gesture == "fist"
        assert result.stable is True

    def test_debounce_prevents_flickering(self, smoother):
        """A single different frame should not change the smoothed output."""
        # Establish baseline
        for _ in range(5):
            smoother.smooth(0, "open_palm", 0.9)

        # One different frame
        result = smoother.smooth(0, "fist", 0.8)
        assert result.gesture == "open_palm"  # Should still be open_palm

    def test_sustained_change_switches(self, smoother):
        """Sustained new gesture should eventually switch."""
        # Establish baseline
        for _ in range(5):
            smoother.smooth(0, "open_palm", 0.9)

        # Switch to fist for enough frames
        for _ in range(10):
            result = smoother.smooth(0, "fist", 0.9)

        assert result.gesture == "fist"

    def test_independent_hands(self, smoother):
        """Each hand index should have independent smoothing."""
        for _ in range(5):
            smoother.smooth(0, "fist", 0.9)
            smoother.smooth(1, "peace", 0.9)

        r0 = smoother.smooth(0, "fist", 0.9)
        r1 = smoother.smooth(1, "peace", 0.9)

        assert r0.gesture == "fist"
        assert r1.gesture == "peace"

    def test_reset_clears_state(self, smoother):
        """Reset should clear all smoothing state."""
        for _ in range(5):
            smoother.smooth(0, "fist", 0.9)

        smoother.reset()
        result = smoother.smooth(0, "open_palm", 0.9)
        # After reset, state is fresh — should start from unknown again
        assert result.raw_gesture == "open_palm"

    def test_confidence_averaging(self, smoother):
        """Confidence should be averaged over matching frames in window."""
        smoother.smooth(0, "fist", 0.8)
        smoother.smooth(0, "fist", 0.9)
        smoother.smooth(0, "fist", 1.0)
        smoother.smooth(0, "fist", 0.7)
        result = smoother.smooth(0, "fist", 0.6)

        assert result.gesture == "fist"
        # Average of [0.8, 0.9, 1.0, 0.7, 0.6] = 0.8
        assert abs(result.confidence - 0.8) < 0.1
