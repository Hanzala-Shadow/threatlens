import pytest

from scanner.docker.check_wheels import verify


@pytest.mark.parametrize("failure", [None, "version", "hash", "missing", "duplicate"])
def test_prepared_wheels_match_repository_locks(tmp_path, failure):
    original, prepared = tmp_path / "original", tmp_path / "prepared"
    original.write_text("example_package==1.0\n")
    line = "example-package==1.0 --hash=sha256:" + "a" * 64 + "\n"
    if failure == "version":
        line = line.replace("==1.0", "==2.0")
    elif failure == "hash":
        line = "example-package==1.0\n"
    elif failure == "missing":
        line = ""
    elif failure == "duplicate":
        line += line
    prepared.write_text(line)
    if failure:
        with pytest.raises(ValueError):
            verify(original, prepared)
    else:
        verify(original, prepared)
