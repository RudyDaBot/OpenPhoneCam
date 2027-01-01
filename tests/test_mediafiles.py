from mediafiles import frames_due


def test_first_frame_is_written_immediately():
    assert frames_due(0.0, 30, 0) == 1


def test_slow_source_duplicates_frames_to_keep_real_time():
    # 10 fps input recorded as 30 fps: each new frame covers three slots.
    written = 0
    for i in range(20):
        written += frames_due(i / 10, 30, written)
    assert 57 <= written <= 59  # 1.9 s at 30 fps


def test_fast_source_skips_frames():
    assert frames_due(0.01, 30, 1) == 0
