# Third-party notices

The MIT license covers the original Mechanical SLAM source. The release
distributes source code and synthetic example data. External libraries
and their dependencies are installed separately under their own terms.

| Dependency | Upstream terms |
| --- | --- |
| OpenCV | [OpenCV licensing](https://opencv.org/license/) |
| Qt | [Qt licensing](https://doc.qt.io/qt-6/licensing.html) |
| VTK | [VTK license](https://gitlab.kitware.com/vtk/vtk/-/blob/master/Copyright.txt) |
| NumPy | [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| SciPy | [SciPy license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| Pillow | [Pillow license](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| Matplotlib | [Matplotlib license](https://matplotlib.org/stable/project/license.html) |
| pytest | [pytest license](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |

The optional research adapters use external solvers and learned models
through the parent workspace. ContinuumFEM and the SpatialInference adapter's
sequential mechanics dependency retain the terms at their pinned sources.
The standalone viewer and unit tests do not require these optional inputs.

The downloadable replay examples are original synthetic output from
*Revisiting Mechanical Hypotheses with Deformable RGB-D Maps*. Credit
Íñigo Cirauqui-Viloria and cite this release when reusing them under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The separate scientific companion records the attributions for the
external physical datasets used in the article. Those datasets are
distributed by their original providers. [Companion DOI](https://doi.org/10.57967/hf/11873)
