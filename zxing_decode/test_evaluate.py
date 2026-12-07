import pytest

from zxing_decode.evaluate import validate_output_directory


def test_output_directory_must_be_new_and_within_root(tmp_path):
    root = tmp_path / 'reports'
    root.mkdir()
    output = root / 'pilot'

    assert validate_output_directory(output, root) == output.resolve()
    with pytest.raises(ValueError, match='new folder below'):
        validate_output_directory(root, root)
    with pytest.raises(ValueError, match='new folder below'):
        validate_output_directory(tmp_path / 'outside', root)
    output.mkdir()
    with pytest.raises(ValueError, match='new folder below'):
        validate_output_directory(output, root)


def test_output_directory_rejects_parent_traversal(tmp_path):
    root = tmp_path / 'reports'
    root.mkdir()

    with pytest.raises(ValueError, match='new folder below'):
        validate_output_directory(root / '..' / 'outside', root)
