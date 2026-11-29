#!/usr/bin/env python3
"""Reference PEX88096 Hardware PCIe Multicast Controller for 9-GPU Blackwell Cascade.

WARNING — HOST-SPECIFIC HARDWARE SCRIPT:
  The PCIe BDFs in GPU_BDFS, GPU_LEAF_PORTS, and build_phys_9group_routing() below
  match the reference dual Broadcom PEX88096 5|4 cascade topology (24 multicast ports).
  DO NOT run this script verbatim on a different PCIe topology!
  - If your 9-GPU rig does not use a dual PEX88096 cascade, simply export with
    B12X_PCIE_MCAST=0 (the default in scripts/export.sh); neither this helper nor
    /dev/mem / CAP_SYS_RAWIO is used.
  - If you do have a PEX88096 cascade, adapt GPU_BDFS, GPU_LEAF_PORTS,
    build_phys_9group_routing(), and MCAST_HOLE_PHYS (in both FlashInfer's
    _mcast_pex88096.py and Flare's helios/src/runtime_package/pcie_mcast.rs) to an
    unallocated 128 MiB-aligned 64-bit PCIe MMIO hole on your system, then install
    at /usr/local/sbin/pcie-mcast-ctl (chmod 0755).

Usage:
  pcie-mcast-ctl enable --window-phys 0x15800000000 --group-mb 8 --num-groups 16 \
      --map 0:0000:0c:00.0:0x16030000000,1:0000:0d:00.0:0x1c030000000,...
  pcie-mcast-ctl disable
  pcie-mcast-ctl scan --bdf 0000:09:00.0 --sentinel 0x66bb000000000000 --size-mb 128 [--scan-gb 12]
  pcie-mcast-ctl status
"""
import argparse
import mmap
import os
import struct
import subprocess
import sys

# Reference rig physical GPU BDFs & Dual Broadcom PEX88096 cascade ports
GPU_BDFS = [
    "0000:09:00.0",  # phys 0 (Sw2 solo leaf -> logical rank 8)
    "0000:0c:00.0",  # phys 1 (Sw2 leaf A    -> logical rank 0)
    "0000:0d:00.0",  # phys 2 (Sw2 leaf A    -> logical rank 1)
    "0000:10:00.0",  # phys 3 (Sw2 leaf B    -> logical rank 2)
    "0000:11:00.0",  # phys 4 (Sw2 leaf B    -> logical rank 3)
    "0000:19:00.0",  # phys 5 (Sw1 leaf C    -> logical rank 4)
    "0000:1a:00.0",  # phys 6 (Sw1 leaf C    -> logical rank 5)
    "0000:1d:00.0",  # phys 7 (Sw1 leaf D    -> logical rank 6)
    "0000:1e:00.0",  # phys 8 (Sw1 leaf D    -> logical rank 7)
]

GPU_LEAF_PORTS = [
    "0000:08:10.0",  # phys 0
    "0000:0b:00.0",  # phys 1
    "0000:0b:10.0",  # phys 2
    "0000:0f:00.0",  # phys 3
    "0000:0f:10.0",  # phys 4
    "0000:18:00.0",  # phys 5
    "0000:18:10.0",  # phys 6
    "0000:1c:00.0",  # phys 7
    "0000:1c:10.0",  # phys 8
]

# PEX88096 Multicast Extended Capability (0x0012) at 0xe00
MC_BASE = 0xE00
MC_CTL = MC_BASE + 0x06
MC_BAR_LO = MC_BASE + 0x08
MC_RCV_LO = MC_BASE + 0x10
MC_BLK_LO = MC_BASE + 0x18
MC_BU_LO = MC_BASE + 0x20
MC_OVL_LO = MC_BASE + 0x28


def build_phys_9group_routing() -> dict[str, int]:
    """Loop-free 24-port MC_RCV routing table for the reference dual-PEX88096 5|4 cascade."""
    all9 = 0x1FF
    sw2 = 0b000011111  # phys 0..4
    sw1 = 0b111100000  # phys 5..8
    leaf_children = {
        "0000:07:00.0": 0b000000001,  # phys 0
        "0000:0a:00.0": 0b000000110,  # phys 1,2
        "0000:0e:00.0": 0b000011000,  # phys 3,4
        "0000:17:00.0": 0b001100000,  # phys 5,6
        "0000:1b:00.0": 0b110000000,  # phys 7,8
    }
    return {
        # Switch 1 root upstream (to CPU) -> NEVER receive any multicast!
        "0000:01:00.0": 0,
        # Switch 1 root downstream ports:
        "0000:02:00.0": sw1,
        "0000:02:04.0": all9 & ~leaf_children["0000:17:00.0"],
        "0000:02:08.0": all9 & ~leaf_children["0000:1b:00.0"],
        # Cascade virtual bridge inside Switch 1:
        "0000:03:00.0": sw2,
        "0000:04:10.0": sw1,
        # Switch 2 root upstream:
        "0000:05:00.0": sw2,
        # Switch 2 root downstream ports:
        "0000:06:00.0": all9 & ~leaf_children["0000:07:00.0"],
        "0000:06:04.0": all9 & ~leaf_children["0000:0a:00.0"],
        "0000:06:08.0": all9 & ~leaf_children["0000:0e:00.0"],
        # Leaf upstream ports (carry ONLY their own child GPUs going UP):
        "0000:07:00.0": leaf_children["0000:07:00.0"],
        "0000:0a:00.0": leaf_children["0000:0a:00.0"],
        "0000:0e:00.0": leaf_children["0000:0e:00.0"],
        "0000:17:00.0": leaf_children["0000:17:00.0"],
        "0000:1b:00.0": leaf_children["0000:1b:00.0"],
        # Leaf GPU downstream ports (self-no-loopback):
        "0000:08:10.0": all9 & ~(1 << 0),
        "0000:0b:00.0": all9 & ~(1 << 1),
        "0000:0b:10.0": all9 & ~(1 << 2),
        "0000:0f:00.0": all9 & ~(1 << 3),
        "0000:0f:10.0": all9 & ~(1 << 4),
        "0000:18:00.0": all9 & ~(1 << 5),
        "0000:18:10.0": all9 & ~(1 << 6),
        "0000:1c:00.0": all9 & ~(1 << 7),
        "0000:1c:10.0": all9 & ~(1 << 8),
    }


def _setpci(bdf: str, expr: str) -> str:
    return subprocess.check_output(["setpci", "-s", bdf, expr], text=True).strip()


def pci_write16(bdf: str, offset: int, val: int) -> None:
    _setpci(bdf, f"{offset:x}.w={val & 0xFFFF:04x}")


def pci_write32(bdf: str, offset: int, val: int) -> None:
    _setpci(bdf, f"{offset:x}.l={val & 0xFFFFFFFF:08x}")


def pci_write64(bdf: str, offset: int, val: int) -> None:
    pci_write32(bdf, offset, val & 0xFFFFFFFF)
    pci_write32(bdf, offset + 4, (val >> 32) & 0xFFFFFFFF)


def pci_read16(bdf: str, offset: int) -> int:
    return int(_setpci(bdf, f"{offset:x}.w"), 16)


def reset_all_ports() -> None:
    ports = list(build_phys_9group_routing().keys())
    for bdf in ports:
        if not os.path.exists(f"/sys/bus/pci/devices/{bdf}"):
            continue
        pci_write16(bdf, MC_CTL, 0x0000)
        for off in (MC_BAR_LO, MC_RCV_LO, MC_BLK_LO, MC_BU_LO, MC_OVL_LO):
            pci_write64(bdf, off, 0)


def cmd_disable(_args) -> int:
    reset_all_ports()
    return 0


def cmd_enable(args) -> int:
    window_phys = int(args.window_phys, 0)
    group_bytes = args.group_mb * 1024 * 1024
    num_groups = args.num_groups
    window_bytes = group_bytes * num_groups
    if (group_bytes & (group_bytes - 1)) != 0 or (window_bytes & (window_bytes - 1)) != 0:
        raise SystemExit("group_bytes and window_bytes must be powers of two")
    if (window_phys & (window_bytes - 1)) != 0:
        raise SystemExit(f"window_phys {window_phys:#x} not aligned to {window_bytes:#x}")
    index_pos = group_bytes.bit_length() - 1
    overlay_size = window_bytes.bit_length() - 1

    entries = [e.strip() for e in args.map.split(",") if e.strip()]
    if len(entries) != 9:
        raise SystemExit(f"expected 9 rank mappings, got {len(entries)}")
    rank_to_phys = {}
    rank_to_recv = {}
    for entry in entries:
        parts = entry.split(":")
        # format: rank:0000:0c:00.0:0x16030000000
        if len(parts) != 5:
            raise SystemExit(f"invalid map entry {entry!r}")
        r = int(parts[0])
        bdf = f"{parts[1]}:{parts[2]}:{parts[3]}".lower()
        recv_phys = int(parts[4], 0)
        if bdf not in GPU_BDFS:
            raise SystemExit(f"unknown GPU BDF {bdf}")
        if (recv_phys & (window_bytes - 1)) != 0:
            raise SystemExit(f"rank {r} recv_phys {recv_phys:#x} not aligned to {window_bytes:#x}")
        rank_to_phys[r] = GPU_BDFS.index(bdf)
        rank_to_recv[r] = recv_phys
    if sorted(rank_to_phys.keys()) != list(range(9)) or len(set(rank_to_phys.values())) != 9:
        raise SystemExit("mapping must be a bijection of ranks 0..8 to all 9 GPUs")

    phys_to_rank = {p: r for r, p in rank_to_phys.items()}
    phys_rcv = build_phys_9group_routing()
    logical_rcv = {
        port: sum((1 << phys_to_rank[p]) for p in range(9) if pmask & (1 << p))
        for port, pmask in phys_rcv.items()
    }

    reset_all_ports()
    for bdf, rcv_mask in logical_rcv.items():
        if not os.path.exists(f"/sys/bus/pci/devices/{bdf}"):
            continue
        if rcv_mask == 0 and bdf in ("0000:02:0c.0", "0000:06:0c.0"):
            continue
        pci_write64(bdf, MC_BAR_LO, window_phys | index_pos)
        pci_write64(bdf, MC_RCV_LO, rcv_mask)
    for r in range(9):
        leaf = GPU_LEAF_PORTS[rank_to_phys[r]]
        pci_write64(leaf, MC_OVL_LO, rank_to_recv[r] | overlay_size)
    for bdf in logical_rcv:
        if not os.path.exists(f"/sys/bus/pci/devices/{bdf}"):
            continue
        if bdf in ("0000:02:0c.0", "0000:06:0c.0"):
            continue
        pci_write16(bdf, MC_CTL, 0x8000 | (num_groups - 1))
    return 0


def cmd_scan(args) -> int:
    bdf = args.bdf.lower()
    sentinel = int(args.sentinel, 0) & 0xFFFFFFFFFFFF0000
    size_mb = args.size_mb
    n_chunks = size_mb // 2
    scan_bytes = args.scan_gb << 30
    res_lines = open(f"/sys/bus/pci/devices/{bdf}/resource").read().splitlines()
    bar1_base = int(res_lines[2].split()[0], 16)
    bar1_end = int(res_lines[2].split()[1], 16)
    bar1_size = bar1_end - bar1_base + 1
    scan_bytes = min(scan_bytes, bar1_size)

    res_path = f"/sys/bus/pci/devices/{bdf}/resource2_wc"
    if not os.path.exists(res_path):
        res_path = f"/sys/bus/pci/devices/{bdf}/resource2"
    fd = os.open(res_path, os.O_RDONLY)
    try:
        found = {}

        def scan_span(base_off: int, win: int) -> None:
            if len(found) == n_chunks or win < (2 << 20):
                return
            try:
                mm = mmap.mmap(fd, win, mmap.MAP_SHARED, mmap.PROT_READ, offset=base_off)
            except OSError:
                if win <= (2 << 20):
                    return
                half = win // 2
                half = (half >> 21) << 21
                if half < (2 << 20):
                    return
                scan_span(base_off, half)
                if len(found) < n_chunks:
                    scan_span(base_off + half, win - half)
                return
            try:
                for off in range(0, win, 2 << 20):
                    val = struct.unpack_from("<Q", mm, off)[0]
                    if (val & 0xFFFFFFFFFFFF0000) == sentinel:
                        idx = val & 0xFFFF
                        if idx < n_chunks:
                            found[idx] = base_off + off
                            if len(found) == n_chunks:
                                break
            finally:
                mm.close()

        chunk_bytes = 16 << 30
        for base_off in range(0, scan_bytes, chunk_bytes):
            win = min(chunk_bytes, scan_bytes - base_off)
            scan_span(base_off, win)
            if len(found) == n_chunks:
                break
    finally:
        os.close(fd)

    if len(found) != n_chunks:
        raise SystemExit(f"scan found only {len(found)}/{n_chunks} chunks in first {args.scan_gb}GB of {bdf}")
    p0 = bar1_base + found[0]
    contig = all(found[j] == found[0] + (j << 21) for j in range(n_chunks))
    align_bytes = size_mb << 20
    aligned = contig and ((p0 % align_bytes) == 0)
    gap_mb = 0 if aligned else ((align_bytes - (p0 % align_bytes)) >> 20)
    print(f"{p0:#x} {int(contig)} {int(aligned)} {gap_mb}")
    return 0


def cmd_status(_args) -> int:
    ports = list(build_phys_9group_routing().keys())
    enabled = 0
    for bdf in ports:
        if not os.path.exists(f"/sys/bus/pci/devices/{bdf}"):
            continue
        ctl = pci_read16(bdf, MC_CTL)
        if ctl & 0x8000:
            enabled += 1
    print(f"enabled_ports={enabled}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_en = sub.add_parser("enable")
    p_en.add_argument("--window-phys", required=True)
    p_en.add_argument("--group-mb", type=int, default=8)
    p_en.add_argument("--num-groups", type=int, default=16)
    p_en.add_argument("--map", required=True)
    p_en.set_defaults(func=cmd_enable)

    p_dis = sub.add_parser("disable")
    p_dis.set_defaults(func=cmd_disable)

    p_sc = sub.add_parser("scan")
    p_sc.add_argument("--bdf", required=True)
    p_sc.add_argument("--sentinel", required=True)
    p_sc.add_argument("--size-mb", type=int, default=128)
    p_sc.add_argument("--scan-gb", type=int, default=16)
    p_sc.set_defaults(func=cmd_scan)

    p_st = sub.add_parser("status")
    p_st.set_defaults(func=cmd_status)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
