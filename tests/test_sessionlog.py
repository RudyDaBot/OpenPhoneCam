from sessionlog import SessionLog


def test_writes_only_while_active(tmp_path):
    log = SessionLog()
    log.write("before")
    path = log.start(tmp_path / "nested")
    log.write("during")
    log.stop()
    log.write("after")

    text = path.read_text()
    assert "during" in text
    assert "before" not in text and "after" not in text
    assert not log.active
