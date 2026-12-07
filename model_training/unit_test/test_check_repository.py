import io
from zipfile import ZIP_DEFLATED, ZipFile

from model_training.scripts.check_repository import forbidden_paths


def matlab_notebook(output_xml):
    stream = io.BytesIO()
    with ZipFile(stream, 'w', ZIP_DEFLATED) as notebook:
        notebook.writestr('matlab/output.xml', output_xml)
    return stream.getvalue()


def test_repository_check_rejects_saved_matlab_output():
    saved = matlab_notebook(
        '<embeddedOutputs><outputArray><element /></outputArray><regionArray /></embeddedOutputs>'
    )
    clean = matlab_notebook(
        '<embeddedOutputs><outputArray /><regionArray /></embeddedOutputs>'
    )

    assert forbidden_paths(['report.mlx'], lambda _: saved) == ['report.mlx']
    assert forbidden_paths(['report.mlx'], lambda _: clean) == []


def test_repository_check_does_not_allow_report_exports():
    paths = [
        'model_training/analysis_files/batch16/test/analysis.json',
        'model_training/analysis_files/batch16/training/results.csv',
        'rapport_analyse/F1-score.png',
    ]

    assert forbidden_paths(paths, lambda _: b'') == paths
