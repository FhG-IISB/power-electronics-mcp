"""FFT-accelerated voxel PEEC for PCB switch cells (fft-peec, 2026-11; verified stages 0–4, see tools/peec/card.md).
  from lepy.layout.peec import PEEC, voxelize, Box, PortSpec
  p = PEEC(voxelize(boxes, h, ports=[port], ...), guard=SysGuard(), spec_dtype=np.float32); p.prepare_batched(); r = p.solve(f)
Modules: solver (PEEC: MNA, GMRES + Schur-LU preconditioner, FFT matvec loop|batched), voxel (boxes → voxels, z_split for skin
across copper layers), kernels (Hoer–Love exact/far), fields (layer J, via currents, switchcell reader), atlas (LE-Atlas data set),
gpu (optional torch matvec, run only in the le-gpurun cage), surfimp (NOT verified skin correction for thick bodies, D-019), testgeoms
(analytic test geometries)."""
from .solver import PEEC  # noqa: F401
from .voxel import Box, PortSpec, Voxels, voxelize, z_levels  # noqa: F401
