"""GPU matvec L·I for the FFT-PEEC solver. Same discretisation and kernel spectra as PEEC.Lmul (CPU), only the
operator application moves to the GPU (torch, ROCm/CUDA). Runs only in the GPU run cage.

Per orientation o with levels k = 0..nl−1:
  G[k]   = scatter of the element currents of level k onto the Px × Py grid          (complex64)
  F      = fft2(G)                                                                     (nl, Px, Py)
  acc[k] = Σ_k' K[k, k'] ⊙ F[k']     → one batched matmul over all X = Px·Py points:  Kt (X, nl, nl) @ [Re F, Im F] (X, nl, 2)
  out    = gather of ifft2(acc) at the element positions
Kt is the full symmetric level-pair matrix of real spectra (float32): bytes = 4 · X · Σ_o nl_o² (checked against the VRAM cap).
Batching keeps each kernel launch short (display GPU): the bmm runs in chunks of `chunk` grid points."""

import numpy as np
import torch

ORI = ("x", "y", "z")


class GpuL:
    def __init__(self, p, device, guard=None, chunk=1 << 16):
        self.p, self.d, self.guard, self.chunk = p, device, guard, chunk
        Px, Py = p.Px, p.Py
        X = Px * Py
        self.o = {}
        need = 4 * X * sum(len(p.el[o]["levels"]) ** 2 for o in ORI if p.el[o]["n"])
        self.bytes_K = need
        if guard and torch.device(device).type == "cuda":
            guard.check(
                need_bytes=int(need * 1.3),
                own_bytes=torch.cuda.memory_reserved(device),
                label="upload spectra",
            )
        for o in ORI:
            e = p.el[o]
            if not e["n"]:
                continue
            ks = [int(k) for k in e["levels"]]
            nl = len(ks)
            li = {k: n for n, k in enumerate(ks)}
            Kt = torch.empty((X, nl, nl), dtype=torch.float32, device=device)
            for a, k1 in enumerate(ks):
                for b in range(a, nl):
                    s = torch.from_numpy(
                        np.ascontiguousarray(
                            p._K(o, k1, ks[b]), dtype=np.float32
                        ).ravel()
                    ).to(device)
                    Kt[:, a, b] = s
                    if b != a:
                        Kt[:, b, a] = s
            lev = torch.from_numpy(
                np.array([li[int(k)] for k in e["k"]], dtype=np.int64)
            ).to(device)
            flat = torch.from_numpy((e["i"] * Py + e["j"]).astype(np.int64)).to(device)
            self.o[o] = dict(Kt=Kt, nl=nl, idx=lev * X + flat, off=e["off"], n=e["n"])
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    def Lmul_t(self, I):
        """I: complex64 tensor (n_el,) on the device → L·I (complex64 tensor)."""
        p = self.p
        Px, Py = p.Px, p.Py
        X = Px * Py
        out = torch.zeros(p.n_el, dtype=torch.complex64, device=self.d)
        for o, q in self.o.items():
            nl = q["nl"]
            G = torch.zeros(nl * X, dtype=torch.complex64, device=self.d)
            G[q["idx"]] = I[q["off"] : q["off"] + q["n"]]
            F = torch.fft.fft2(G.view(nl, Px, Py)).view(nl, X)  # (nl, X)
            Fr = (
                torch.stack((F.real, F.imag), dim=-1).permute(1, 0, 2).contiguous()
            )  # (X, nl, 2)
            acc = torch.empty_like(Fr)
            for c0 in range(0, X, self.chunk):
                acc[c0 : c0 + self.chunk] = torch.bmm(
                    q["Kt"][c0 : c0 + self.chunk], Fr[c0 : c0 + self.chunk]
                )
            A = (
                torch.complex(acc[..., 0], acc[..., 1])
                .permute(1, 0)
                .contiguous()
                .view(nl, Px, Py)
            )
            g = torch.fft.ifft2(A).reshape(-1)
            out[q["off"] : q["off"] + q["n"]] = g[q["idx"]]
        return out

    def Lmul(self, I_np):
        """numpy interface (drop-in for PEEC.Lmul): complex128 in/out, computed in complex64 on the GPU."""
        I = torch.from_numpy(np.asarray(I_np, dtype=np.complex64)).to(self.d)
        y = self.Lmul_t(I)
        return y.cpu().numpy().astype(complex)
