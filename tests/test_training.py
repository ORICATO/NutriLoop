"""Official data must come from a reviewed, frozen training version."""

import pytest


def test_only_ten_start_then_twenty_no_holdout():
    from nutri.studio.cold import assigned
    from scripts.assets import HOME

    start = assigned(HOME, "start")
    next20 = assigned(HOME, "prefill")
    assert len(start) == 10 and len(next20) == 20 and not set(start) & set(next20)
    assert all(r["batch"] == "start" and r["usage"] == "cold" for r in start.values())
    assert all(r["batch"] == "prefill" and r["usage"] == "cold" for r in next20.values())
    with pytest.raises(ValueError):
        assigned(HOME, "test")
    with pytest.raises(ValueError):
        assigned(HOME, "validation")


def test_input_batch_must_be_training():
    from nutri.train.pair import check_dataset

    with pytest.raises(ValueError):
        check_dataset({"training_eligible": False, "scope": "training", "ids": ["x"]}, "warm")
    with pytest.raises(ValueError):
        check_dataset({"training_eligible": True, "scope": "training", "ids": ["x"] * 10}, "warm")


def test_optimizer_resume_exact_and_config_bound():
    from nutri.train.pair import Resume

    info = Resume("abc", "recipe", "source", 4, 7)
    assert info.resume_step("abc", "recipe", "source", 7) == 4
    for wrong in [
        ("new", "recipe", "source", 7),
        ("abc", "recipe", "new", 7),
        ("abc", "new", "source", 7),
        ("abc", "recipe", "source", 6),
    ]:
        with pytest.raises(ValueError):
            info.resume_step(*wrong)


def test_card_needs_both_weights_and_code():
    from nutri.train.pair import validate_card

    with pytest.raises(ValueError):
        validate_card({"weights": {"det": "x"}})


def test_train_order_and_schedule_independent_of_restart():
    from nutri.train.common import indices, lr_at

    original = [indices(10, 4, i, 17) for i in range(200)]
    assert original[118:] == [indices(10, 4, i, 17) for i in range(118, 200)]
    assert sorted(sum(original[:5], [])) == sorted(list(range(10)) * 2)
    assert original != [indices(10, 4, i, 43) for i in range(200)]
    assert lr_at(0, 100, 0.001) < lr_at(9, 100, 0.001) and lr_at(99, 100, 0.001) < 0.0002


def test_training_only_compiles_the_actual_approved_batch(tmp_path):
    from nutri.train.pair import training_data

    with pytest.raises((ValueError, FileNotFoundError)):
        training_data(tmp_path, "warm")
    with pytest.raises(ValueError):
        training_data(tmp_path, "test")


def test_preprocessing_clamps_boxes_and_keeps_pixels():
    import numpy as np

    from nutri.train.preprocess import detector_view, project_back, rec_view

    im = np.full((126, 321, 3), 100, np.uint8)
    pixels, m = detector_view(im, 640)
    assert pixels.shape == (640, 640, 3)
    assert np.allclose(
        project_back([m[1], m[2], m[1] + 321 * m[0], m[2] + 126 * m[0]], m, 321, 126),
        [0, 0, 321, 126],
    )
    assert rec_view(im).shape == (3, 48, 320)
    with pytest.raises(ValueError):
        rec_view(im[:0])


def test_augmented_labels_remain_positive_and_in_view():
    import numpy as np

    from nutri.train.preprocess import augment_det

    im = np.full((300, 600, 3), 178, np.uint8)
    boxes = np.array([[0, 0, 0, 599, 299], [2, 10, 10, 35, 25], [3, 48, 14, 59, 25]], np.float32)
    for i in range(22):
        arr, label = augment_det(im, boxes, 320, np.random.default_rng(i))
        assert arr.shape == (320, 320, 3) and len(label) == 3
        assert (label[:, 3:5] > 0).all() and (label[:, 1:5] <= 1.00001).all()


def test_checkpoint_integrity_never_skips_a_step(tmp_path):
    from nutri.train.common import checkpoint_pointer, load_pointer

    p = tmp_path / "step7.pt"
    p.write_bytes(b"train")
    checkpoint_pointer(tmp_path, p, 7, "binding")
    assert load_pointer(tmp_path, "binding") == (p, 7)
    with pytest.raises(ValueError):
        load_pointer(tmp_path, "changed")
    p.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        load_pointer(tmp_path, "binding")


def test_no_gpu_without_foreground_window():
    from nutri.train.common import require_worker

    with pytest.raises(PermissionError):
        require_worker("unrelated")


def test_framework_named_losses_survive_curve_recording():
    import numpy as np

    from nutri.train.det import component_values

    assert component_values({"box_loss": np.array(0.25), "cls_loss": 0.5}) == {
        "box_loss": 0.25,
        "cls_loss": 0.5,
    }
    assert component_values(np.array([0.5, 0.25, 0.125])) == [0.5, 0.25, 0.125]


def test_recipe_freeze_blocks_threshold_edit_and_unreviewed_validation(tmp_path):
    from nutri.train.pair import freeze_recipe

    conf = {"gate": {"minimum_field_f1": 0.7, "max_p95_gpu_ms": 1000}, "seeds": [17, 43, 89]}
    trial = dict(scope="validation", version="v", images=30, mode="warm", model="warm17")
    with pytest.raises(ValueError):
        freeze_recipe(tmp_path, conf, dict(trial, scope="test"))
    assert freeze_recipe(tmp_path, conf, trial) == freeze_recipe(tmp_path, conf, trial)
    with pytest.raises(ValueError):
        freeze_recipe(tmp_path, {**conf, "gate": {"minimum_field_f1": 0.2}}, trial)


def test_existing_training_receipt_is_bound_to_dataset_and_seed(tmp_path):
    from nutri.train.pair import confirmed_receipt

    obj = dict(mode="baseline", dataset="original", models={"17": "a", "43": "b", "89": "c"})
    with pytest.raises(ValueError):
        confirmed_receipt(obj, "new", "baseline", [17, 43, 89], tmp_path)
    with pytest.raises(ValueError):
        confirmed_receipt(obj, "original", "warm", [17], tmp_path)
    with pytest.raises(ValueError):
        confirmed_receipt(obj, "original", "baseline", [17], tmp_path)
