import numpy as np
import pytest
from PIL import Image

from cvtr.data import check_masks, find_pairs, split_pairs


def _make(tmp_path, names, mask_value=1, mode="L"):
    images, masks = tmp_path / "img", tmp_path / "msk"
    images.mkdir()
    masks.mkdir()
    for n in names:
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(images / f"{n}.jpg")
        arr = np.full((8, 8), mask_value, np.uint8)
        if mode == "RGB":
            arr = np.stack([arr] * 3, -1)
        Image.fromarray(arr).save(masks / f"{n}.png")
    return images, masks


def test_pairs_matched_by_name_and_sorted(tmp_path):
    images, masks = _make(tmp_path, ["b", "a", "c"])
    pairs = find_pairs(images, masks)
    assert [p[0].stem for p in pairs] == ["a", "b", "c"]
    assert all(i.stem == m.stem for i, m in pairs)


def test_image_without_mask_is_skipped_with_warning(tmp_path):
    images, masks = _make(tmp_path, ["a", "b"])
    (masks / "b.png").unlink()
    with pytest.warns(UserWarning):
        pairs = find_pairs(images, masks)
    assert [p[0].stem for p in pairs] == ["a"]


def test_split_has_no_overlap_and_is_reproducible():
    pairs = [(f"i{k}", f"m{k}") for k in range(20)]
    tr1, va1 = split_pairs(pairs, 0.2, seed=1)
    tr2, va2 = split_pairs(pairs, 0.2, seed=1)
    assert (tr1, va1) == (tr2, va2)
    assert not set(tr1) & set(va1)
    assert len(tr1) + len(va1) == 20 and len(va1) == 4


def test_check_masks_rejects_out_of_range_values(tmp_path):
    images, masks = _make(tmp_path, ["a"], mask_value=255)
    pairs = find_pairs(images, masks)
    with pytest.raises(ValueError, match="binarize"):
        check_masks(pairs, num_classes=2)
    assert check_masks(pairs, num_classes=2, binarize=True) == [255]


def test_check_masks_rejects_rgb(tmp_path):
    images, masks = _make(tmp_path, ["a"], mode="RGB")
    with pytest.raises(ValueError, match="одноканальный"):
        check_masks(find_pairs(images, masks), num_classes=2)
