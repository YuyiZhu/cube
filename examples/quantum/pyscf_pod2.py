#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.24", "scipy>=1.10", "pyscf>=2.8,<3"]
# ///
"""用一次中性闭壳层二聚体 SCF 计算 POD2 空穴和电子转移积分。

输入分别是二聚体中分子 A、B 的单帧 XYZ，单位 Å。
两组坐标须保留原二聚体中的相对位置和取向。脚本直接拼接坐标。
    uv run pyscf_pod2.py mol1.xyz mol2.xyz > coupling.tsv
已有 GPU4PySCF 环境时，使用该环境的 python 并附加 --gpu。SCF 在 GPU 上运行，
最终片段本征问题在 CPU 上求解。默认使用 B3LYP/6-31G(d,p) 和密度拟合。

POD2（Projection Operator Diabatization），逐轨道对的重叠校正见 Ghan et al., Eq. (10)：
https://doi.org/10.1021/acs.jctc.0c00887
https://www.votca.org/xtp/podcoupling.html
"""

import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np
from scipy.linalg import eigh
from pyscf import dft, gto, lib, scf
from pyscf.data.nist import HARTREE2EV


def read_xyz(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 3 or not lines[0].strip().isdigit():
        raise ValueError(f"{path} 须含原子数、注释行和一个构型的坐标")
    rows = [line.split() for line in lines[2:] if line.strip()]
    if not rows or len(rows) != int(lines[0]):
        raise ValueError(f"{path} 的原子数与坐标行数不符，请提供单帧 XYZ")
    atoms = []
    for i, row in enumerate(rows, 1):
        if len(row) != 4 or not re.fullmatch(r"[A-Z][a-z]?", row[0]):
            raise ValueError(f"原子 {i} 应为四列：元素符号 x y z")
        xyz = tuple(map(float, row[1:]))
        if not np.all(np.isfinite(xyz)) or gto.charge(row[0]) <= 0:
            raise ValueError(f"原子 {i} 的坐标或元素无效")
        atoms.append((row[0], xyz))
    return atoms


def fragment_levels(fock, overlap, aos):
    """原子轨道仅在各自片段内求广义本征解 F_XX C_X = S_XX C_X eps_X。"""
    block = np.ix_(aos, aos)
    metric = overlap[block]
    eig_s = np.linalg.eigvalsh(metric)
    if eig_s[0] <= 1e-8 * eig_s[-1]:
        raise ValueError("片段 AO 重叠矩阵近奇异，请检查几何和基组")
    energies, coeff = eigh(fock[block], metric)
    # 每个轨道绝对值最大的 AO 系数取正，用于固定非简并轨道的输出相位。
    peak = coeff[np.argmax(np.abs(coeff), axis=0), np.arange(len(energies))]
    coeff *= np.where(peak < 0, -1.0, 1.0)
    return energies, coeff


def frontier(energies, nocc, carrier, tol_ev):
    if not 0 < nocc <= len(energies):
        raise ValueError("片段电子数与所用基组不相容")
    indices = (np.arange(nocc) if carrier == "hole"
               else np.arange(nocc, len(energies)))
    if not len(indices):
        raise ValueError("片段基组中没有虚轨道，无法选取 LUMO")
    edge = indices[-1] if carrier == "hole" else indices[0]
    return indices[np.abs(energies[indices] - energies[edge]) * HARTREE2EV <= tol_ev]


def pod2(mol, fock, overlap, groups, nocc, carriers, tol_ev):
    """返回带符号的逐对 J。输出轨道号从 1 开始，依片段块轨道能量升序。"""
    slices = mol.aoslice_by_atom()[:, 2:4]
    ao_a, ao_b = [np.concatenate([np.arange(*slices[i]) for i in group])
                  for group in groups]
    ea, ca = fragment_levels(fock, overlap, ao_a)
    eb, cb = fragment_levels(fock, overlap, ao_b)
    ab = np.ix_(ao_a, ao_b)
    rows = []
    for carrier in carriers:
        ia = frontier(ea, nocc[0], carrier, tol_ev)
        ib = frontier(eb, nocc[1], carrier, tol_ev)
        left, right = ca[:, ia], cb[:, ib]
        s = left.T @ overlap[ab] @ right
        h = left.T @ fock[ab] @ right
        denom = 1.0 - s**2
        if np.any(denom <= 1e-8):
            raise ValueError("两片段轨道重叠近奇异，无法作双态正交化")
        # 两态 Löwdin 校正；输入 Fock 和 eps 均为 Hartree。
        j = (h - 0.5 * (ea[ia, None] + eb[None, ib]) * s) / denom * HARTREE2EV
        if not np.isfinite(j).all():
            raise ValueError("POD2 耦合含非有限值")
        for a, i in enumerate(ia):
            for b, k in enumerate(ib):
                value = j[a, b]
                rows.append((carrier, i + 1, k + 1, ea[i] * HARTREE2EV,
                             eb[k] * HARTREE2EV, s[a, b], h[a, b] * HARTREE2EV,
                             value, value * 1000, abs(value) * 1000))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mol1", type=Path, help="二聚体中的分子 A，XYZ 坐标单位 Å")
    parser.add_argument("mol2", type=Path, help="同一坐标系下的分子 B，XYZ 坐标单位 Å")
    parser.add_argument("--method", default="b3lyp", help="PySCF 泛函名称或 HF")
    parser.add_argument("--basis", default="6-31G(d,p)")
    parser.add_argument("--auxbasis", default="def2-universal-jkfit",
                        help="密度拟合辅助基组；填 none 使用常规积分")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu", action="store_true", help="由 GPU4PySCF 运行二聚体 SCF")
    parser.add_argument("--carrier", choices=["both", "hole", "electron"], default="both")
    parser.add_argument("--degeneracy-ev", type=float, default=0.01,
                        help="同一占据或虚轨道子空间的前沿能量窗口，单位 eV")
    args = parser.parse_args()
    if args.threads < 1 or not np.isfinite(args.degeneracy_ev) or args.degeneracy_ev < 0:
        parser.error("threads 必须为正，degeneracy-ev 必须是非负有限数")
    atoms_a = read_xyz(args.mol1)
    atoms_b = read_xyz(args.mol2)
    if {pos for _, pos in atoms_a}.intersection(pos for _, pos in atoms_b):
        raise ValueError("两个分子有原子坐标完全重合，请检查两个 XYZ 是否保留了二聚体的相对位置")
    atoms = atoms_a + atoms_b
    groups = (range(len(atoms_a)), range(len(atoms_a), len(atoms)))
    electrons = [sum(gto.charge(symbol) for symbol, _ in fragment)
                 for fragment in (atoms_a, atoms_b)]
    if any(n % 2 for n in electrons):
        raise ValueError("此脚本按中性闭壳层选轨道，两个输入分子各须为偶电子")
    lib.num_threads(args.threads)
    mol = gto.M(atom=atoms, basis=args.basis, unit="Angstrom", charge=0, spin=0, verbose=0)
    if args.method.lower() == "hf":
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol, xc=args.method)
        mf.grids.level = 3
    if args.auxbasis.lower() != "none":
        mf = mf.density_fit(auxbasis=args.auxbasis)
    if args.gpu:
        mf = mf.to_gpu()
    mf.conv_tol = 1e-10
    mf.max_cycle = 100
    mf.direct_scf_tol = 1e-13
    energy = mf.kernel()
    if not mf.converged or not np.isfinite(float(energy)):
        raise RuntimeError("二聚体 SCF 未收敛，停止 POD2 投影")
    print(f"{args.method}/{args.basis}, auxbasis={args.auxbasis}, "
          f"{type(mf).__module__}, E_AB={float(energy):.12f} Eh", file=sys.stderr)
    # 从最终密度重建 Fock/KS 矩阵；PySCF 用户接口遵循输入几何的 AO 顺序。
    fock = mf.get_fock(dm=mf.make_rdm1())
    overlap = mf.get_ovlp()
    if args.gpu:
        import cupy
        fock, overlap = cupy.asnumpy(fock), cupy.asnumpy(overlap)
    carriers = ("hole", "electron") if args.carrier == "both" else (args.carrier,)
    rows = pod2(mol, fock, overlap, groups, [n // 2 for n in electrons], carriers,
                args.degeneracy_ev)
    table = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    table.writerow(("carrier", "orb_A", "orb_B", "eps_A_eV", "eps_B_eV", "S_AB",
                    "H_AB_eV", "J_eV", "J_meV", "abs_J_meV"))
    for carrier, i, k, *numbers in rows:
        table.writerow((carrier, i, k, *(f"{v:.12g}" for v in numbers)))


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        sys.exit(f"POD2: {exc}")
