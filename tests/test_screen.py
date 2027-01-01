from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from btmri import screen as screen_module
from btmri import signatures


def test_screen_flags_a_mirrored_copy(tmp_path, monkeypatch):
    noise = gaussian_filter(np.random.default_rng(0).normal(size=(3, 128, 128)), (0, 4, 4))
    scans = np.uint8(255 * (noise - noise.min()) / (noise.max() - noise.min()))
    folder = tmp_path / "raw/new/glioma"
    folder.mkdir(parents=True)
    Image.fromarray(scans[0][:, ::-1]).save(folder / "copy.png")
    Image.fromarray(scans[1]).save(folder / "new.png")
    Image.fromarray(scans[2]).save(tmp_path / "other.png")
    Image.fromarray(scans[0]).save(tmp_path / "known.png")

    monkeypatch.setattr(signatures, "DATA", tmp_path)
    monkeypatch.setattr(screen_module, "DATA", tmp_path)
    # Threads, because worker processes would not see the patched data folder.
    monkeypatch.setattr(screen_module, "ProcessPoolExecutor", ThreadPoolExecutor)
    fake_cnn = lambda x: np.random.default_rng(len(x)).normal(size=(len(x), 256))  # noqa: E731
    monkeypatch.setattr(screen_module, "cnn_features", fake_cnn)

    known = [signatures.signature(name) for name in ("known.png", "other.png")]
    images = pd.DataFrame({"dataset": "bdneuro", "path": ["known.png", "other.png"],
                           "label": "glioma", "md5": [k[0] for k in known]})
    sig = {"thumb": np.stack([k[2] for k in known]).reshape(-1, 64, 64),
           "feat": np.random.default_rng(9).normal(size=(2, 256)),
           "phash": np.array([k[1] for k in known], np.uint64)}
    monkeypatch.setattr(screen_module, "load_images", lambda: (images, sig))

    cand, _ = screen_module.screen(tmp_path / "raw/new")
    assert dict(zip(cand["path"], cand["copy in bdneuro"])) == {
        "raw/new/glioma/copy.png": True, "raw/new/glioma/new.png": False,
    }
