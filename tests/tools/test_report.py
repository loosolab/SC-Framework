"""Test the method templates rendered by the report functions."""
import pytest
from jinja2 import Environment, PackageLoader, select_autoescape


# --------------------------- FIXTURES / HELPERS ------------------------------ #


def render_methods(template, annotation):
    """
    Render a method template with the given annotation entry, the same way as generate_report.

    Returns
    -------
    str
        The rendered method text.
    """
    env = Environment(
        loader=PackageLoader("sctoolbox", "data/method_templates"),
        autoescape=select_autoescape()
    )
    args = {"sctoolbox": {"version": "x"}, "annotation": annotation}

    return env.get_template(template).render(args=args)


MARKER_REPO_SENTENCE = "Cell groups were annotated using the SC-Frameworks MarkerRepo"
ARI_SENTENCE = "compared by the adjusted Rand index"


# ------------------------------ TESTS --------------------------------- #


@pytest.mark.parametrize("method, doi", [("CellTypist", "10.1126/science.abl5197"),
                                         ("scANVI", "10.15252/msb.20209620"),
                                         ("SCSA", "10.3389/fgene.2020.00490"),
                                         ("MarkerRepo", "https://github.com/loosolab/MarkerRepo")])
def test_rna_methods_annotation(method, doi):
    """Test that the RNA template names the selected annotation method and its citation."""
    text = render_methods("RNA-methods.md", {"annotation": True, "method": method, "column": "col"})

    assert method in text
    assert doi in text


def test_rna_methods_scanvi_scarches():
    """Test that the scANVI sentence cites the scArches reference mapping."""
    text = render_methods("RNA-methods.md", {"annotation": True, "method": "scANVI"})

    assert "scArches" in text
    assert "10.1038/s41587-021-01001-7" in text


@pytest.mark.parametrize("method, shown", [("CellTypist", True), ("SCSA", False)])
def test_rna_methods_model(method, shown):
    """Test that the model is named for CellTypist (and scANVI), but a stale model key is not named for marker-based methods."""
    text = render_methods("RNA-methods.md", {"annotation": True, "method": method, "model": "Healthy_Adult_Heart.pkl"})

    assert ("Healthy_Adult_Heart.pkl" in text) == shown


def test_rna_methods_scanvi_pretrained():
    """Test that scANVI with a model names the pretrained model and not the reference."""
    model = "scvi-tools/tabula-sapiens-heart-scanvi"
    text = render_methods("RNA-methods.md", {"annotation": True, "method": "scANVI", "model": model})

    assert model in text
    assert "pretrained" in text
    assert "10.15252/msb.20209620" in text
    assert "10.1038/s41587-021-01001-7" in text
    assert "from an annotated reference" not in text


@pytest.mark.parametrize("annotation", [{"model": None}, {}])
def test_rna_methods_scanvi_reference(annotation):
    """Test that scANVI without a model (null or missing) renders the reference sentence."""
    text = render_methods("RNA-methods.md", {"annotation": True, "method": "scANVI", **annotation})

    assert "from an annotated reference" in text
    assert "pretrained" not in text


@pytest.mark.parametrize("template", ["RNA-methods.md", "ATAC-methods.md"])
@pytest.mark.parametrize("compared, shown", [(True, True), (False, False), (None, False)])
def test_methods_compared(template, compared, shown):
    """Test that the ARI sentence is only rendered if the annotations were compared."""
    annotation = {"annotation": True, "method": "MarkerRepo"}
    if compared is not None:
        annotation["compared"] = compared

    text = render_methods(template, annotation)

    assert (ARI_SENTENCE in text) == shown


@pytest.mark.parametrize("template", ["RNA-methods.md", "ATAC-methods.md"])
def test_methods_old_method_yml(template):
    """Test that an old method.yml without method renders the MarkerRepo sentence."""
    text = render_methods(template, True)

    assert MARKER_REPO_SENTENCE in text
    assert ARI_SENTENCE not in text


@pytest.mark.parametrize("method, expected", [("SCSA", "10.3389/fgene.2020.00490"),
                                              ("MarkerRepo", MARKER_REPO_SENTENCE)])
def test_atac_methods_annotation(method, expected):
    """Test that the ATAC template names the selected marker-based method."""
    text = render_methods("ATAC-methods.md", {"annotation": True, "method": method})

    assert expected in text
