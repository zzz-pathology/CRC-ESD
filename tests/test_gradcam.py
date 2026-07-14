import numpy as np

from crc_esd.gradcam import minmax


def test_minmax_constant_scores_are_neutral() -> None:
    assert np.allclose(minmax(np.array([3.0, 3.0])), [0.5, 0.5])


def test_minmax_scales_range() -> None:
    assert np.allclose(minmax(np.array([-2.0, 2.0])), [0.0, 1.0])

