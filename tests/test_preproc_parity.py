import numpy as np
import pytest

torch = pytest.importorskip("torch")
ck = pytest.importorskip("docguard_ai.models.cnn_kaggle")
from docguard_ai.inference.onnx_infer import grid_origins, pad_to, patch_to_array  # noqa: E402


def test_normalisation_matches_training():
    rng = np.random.default_rng(0)
    patch = (rng.random((224, 224, 3)) * 255).astype(np.uint8)
    ref = ck.to_tensor(patch).numpy()
    got = patch_to_array(patch)
    assert ref.shape == got.shape
    assert np.abs(ref - got).max() < 1e-5


def test_padding_matches_training():
    img = (np.random.default_rng(1).random((100, 150, 3)) * 255).astype(np.uint8)
    assert np.array_equal(ck.pad_to(img, 224), pad_to(img, 224))


def test_grid_covers_image():
    o = grid_origins(500, 700, 224)
    assert max(y for _, y in o) == 500 - 224 and max(x for x, _ in o) == 700 - 224
