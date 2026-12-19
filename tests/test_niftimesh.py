"""Core tests. The `independent` and `naive` modes need only numpy/scipy/vtk;
the `csg` test is skipped when meshlib is not installed."""

import numpy as np
import pytest

import niftimesh
from niftimesh import build_naive, reconstruct


def _two_blocks():
    """A 40^3 volume with two adjacent labelled blocks (share a face)."""
    seg = np.zeros((40, 40, 40), dtype=np.uint8)
    seg[8:32, 8:32, 8:20] = 1
    seg[8:32, 8:32, 20:32] = 2
    return seg, (1.0, 1.0, 1.0)


def _poly_ok(poly):
    return poly is not None and poly.GetNumberOfPoints() > 0 and poly.GetNumberOfCells() > 0


# -- package surface -------------------------------------------------------
def test_version():
    assert isinstance(niftimesh.__version__, str)
    assert niftimesh.__version__.count(".") >= 2


# -- reconstruction modes --------------------------------------------------
def test_naive_per_label():
    seg, spacing = _two_blocks()
    meshes = build_naive(seg, spacing)
    assert set(meshes) == {1, 2}
    assert all(_poly_ok(p) for p in meshes.values())


def test_independent_mode():
    seg, spacing = _two_blocks()
    meshes = reconstruct(seg, spacing, mode="independent")
    assert set(meshes) == {1, 2}
    assert all(_poly_ok(p) for p in meshes.values())


def test_empty_volume_returns_empty():
    seg = np.zeros((16, 16, 16), dtype=np.uint8)
    assert reconstruct(seg, (1, 1, 1), mode="independent") == {}
    assert build_naive(seg, (1, 1, 1)) == {}


def test_bad_mode_raises():
    seg, spacing = _two_blocks()
    with pytest.raises(ValueError):
        reconstruct(seg, spacing, mode="nope")


def test_meshlib_conversion_drops_unused_face_rows():
    from types import SimpleNamespace
    from niftimesh.builder import CSGMeshBuilder

    vertices = np.eye(3)
    faces = np.array([[0, 0, 0], [0, 1, 2], [2, 2, 1]], dtype=np.int32)
    builder = CSGMeshBuilder()
    builder._mn = SimpleNamespace(getNumpyVerts=lambda mesh: vertices,
                                  getNumpyFaces=lambda topology: faces)
    points, triangles = builder._from_mm(SimpleNamespace(topology=None))
    np.testing.assert_array_equal(points, vertices)
    np.testing.assert_array_equal(triangles, [[0, 1, 2]])


@pytest.mark.skipif(
    pytest.importorskip("meshlib", reason="csg mode needs meshlib") is None,
    reason="meshlib missing")
def test_csg_mode_shares_seam():
    seg, spacing = _two_blocks()
    meshes = reconstruct(seg, spacing, mode="csg")
    assert set(meshes) == {1, 2}
    assert all(_poly_ok(p) for p in meshes.values())


@pytest.mark.parametrize("sizes", [(18, 9), (9, 18)])
def test_csg_cli_preserves_disconnected_parts_of_same_label(tmp_path, sizes):
    pytest.importorskip("meshlib", reason="csg mode needs meshlib")
    import nibabel as nib
    import vtk
    from niftimesh.cli import main

    # NIfTI array axes are (x, y, z). Both cubes use the same label and
    # survive smoothing individually. Swap which cube is scanned last.
    seg = np.zeros((64, 52, 52), dtype=np.uint8)
    for x, size in zip((7, 35), sizes):
        seg[x:x + size, 10:10 + size, 10:10 + size] = 1
    source = tmp_path / "parts.nii.gz"
    nib.save(nib.Nifti1Image(seg, np.eye(4)), source)

    output = tmp_path / "stl"
    assert main([str(source), str(output), "--mode", "csg"]) == 0
    assert sorted(p.name for p in output.glob("*.stl")) == ["label_1.stl"]

    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(output / "label_1.stl"))
    reader.Update()
    regions = vtk.vtkPolyDataConnectivityFilter()
    regions.SetInputConnection(reader.GetOutputPort())
    regions.SetExtractionModeToAllRegions()
    regions.Update()
    assert regions.GetNumberOfExtractedRegions() == 2
    xmin, xmax = reader.GetOutput().GetBounds()[:2]
    assert xmin < 8 and xmax > 42

    edges = vtk.vtkFeatureEdges()
    edges.SetInputConnection(reader.GetOutputPort())
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.BoundaryEdgesOn()
    edges.NonManifoldEdgesOn()
    edges.Update()
    assert edges.GetOutput().GetNumberOfCells() == 0


# -- file I/O round trip ---------------------------------------------------
def test_save_meshes_writes_named_files(tmp_path):
    seg, spacing = _two_blocks()
    meshes = reconstruct(seg, spacing, mode="independent")
    written = niftimesh.save_meshes(
        meshes, tmp_path, spacing, origin=(0, 0, 0),
        label_names={1: "block_a", 2: "block_b"}, suffix="_3d")
    names = {p.split("/")[-1] for p in written}
    assert names == {"block_a_3d.stl", "block_b_3d.stl"}
    for p in written:
        assert (tmp_path / p.split("/")[-1]).stat().st_size > 0
