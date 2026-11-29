# Host Topology, GPU Rank Order, and PCIe Configuration

This document describes the exact hardware, PCIe topology, GPU rank ordering,
kernel boot parameters, and NVIDIA driver settings of the reference 9-GPU
production host (`gb202-tp9-202611290705`).

## 1. Reference Hardware

- **GPUs:** 9× NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GiB GDDR7 each: 1× Workstation Edition + 8× Max-Q Workstation Edition)
- **PCIe Fabric:** Dual Broadcom PEX88096 Gen4 x16 cascaded switches behind a single root port (5|4 split; all GPU-to-GPU pairs are `PIX` or `PXB`, zero `PHB`/`SYS` hops)
- **CPU / Host:** Single-socket AMD Ryzen 9 7950X (AM5)
- **OS / Driver / CUDA:** Ubuntu Linux `6.8.0-151-generic`, NVIDIA Open Kernel Module `595.99.02`, CUDA `13.4` (`V13.4.59`)

## 2. GPU Rank Order Contract (`CUDA_VISIBLE_DEVICES`)

The TP9 PCIe collectives in `b12x/comm/pcie` (`pair_gather_roles`, `lse_quad_roles`,
and switch-tree / side-entry reductions) assume a **5|4 switch-aligned logical rank layout**:

- **Switch A (5 GPUs):** leaf pair `(0, 1)`, leaf pair `(2, 3)`, and solo leaf rank `8`
- **Switch B (4 GPUs):** leaf pair `(4, 5)` and leaf pair `(6, 7)`

On the reference host, physical GPU 0 sits on the solo leaf port while physical
GPUs `(1,2)`, `(3,4)`, `(5,6)`, `(7,8)` are the four `PIX` leaf pairs:

| Logical Rank (`--gpus 0..8`) | Reference Physical GPU | PCIe BDF | Switch / Leaf | Pair Role |
|---:|---:|---|---|---|
| `0` | GPU 1 | `0000:0c:00.0` | Switch 2, Leaf A | Pair `(0,1)` |
| `1` | GPU 2 | `0000:0d:00.0` | Switch 2, Leaf A | Pair `(0,1)` |
| `2` | GPU 3 | `0000:10:00.0` | Switch 2, Leaf B | Pair `(2,3)` |
| `3` | GPU 4 | `0000:11:00.0` | Switch 2, Leaf B | Pair `(2,3)` |
| `4` | GPU 5 | `0000:19:00.0` | Switch 1, Leaf C | Pair `(4,5)` |
| `5` | GPU 6 | `0000:1a:00.0` | Switch 1, Leaf C | Pair `(4,5)` |
| `6` | GPU 7 | `0000:1d:00.0` | Switch 1, Leaf D | Pair `(6,7)` |
| `7` | GPU 8 | `0000:1e:00.0` | Switch 1, Leaf D | Pair `(6,7)` |
| `8` | GPU 0 | `0000:09:00.0` | Switch 2, Solo Leaf | Solo `8` |

Therefore, both `ignition export` and `flare run` set `CUDA_VISIBLE_DEVICES` in
physical order **`1,2,3,4,5,6,7,8,0`** (using `GPU-...` UUIDs from `nvidia-smi -L`
to guard against bus renumbering across boots), and pass logical `--gpus 0-8` /
`--gpus 0,1,2,3,4,5,6,7,8`.

> **Adapting to another 9-GPU rig:** Run `nvidia-smi topo -m` on your machine.
> Group `PIX` pairs together as logical `(0,1)`, `(2,3)`, `(4,5)`, `(6,7)`,
> put the two pairs on one switch/NUMA side as `0..3` and the two pairs on the
> other side as `4..7`, and place the odd 9th GPU as logical rank `8` (ideally
> on the same switch as `0..3`). Pass those 9 GPU UUIDs (or indices) in that
> order via `CUDA_VISIBLE_DEVICES`.

## 3. Kernel Boot Parameters & NVIDIA Driver Options

Reference `/proc/cmdline` PCIe / CPU settings:

```text
processor.max_cstate=1 iommu=pt acpi_enforce_resources=lax pcie_aspm=off mitigations=off pci=pcie_bus_safe,disable_acs_redir=pci:1000:c010
```

- `disable_acs_redir=pci:1000:c010` disables PCIe Access Control Services (ACS) on
  Broadcom PEX88096 switch ports (`1000:c010`) at boot so peer-to-peer DMA stays
  inside the switch fabric rather than bouncing through the CPU root complex.
- BIOS/PCIe link features enabled on the reference rig: `IOMMU=Enabled` (with
  `iommu=pt`), `PCIe ARI=Enabled`, `10BitTagReq+`, `ASPM=Disabled`, `MPS=256B`,
  `MRRS=4096B`, Resizable BAR enabled, `kernel.sched_autogroup_enabled=0`.

Reference `/etc/modprobe.d/nvidia-p2p-override.conf` (NVIDIA Open RM `595.99.02`):

```conf
options nvidia \
  NVreg_EnableStreamMemOPs=1 \
  NVreg_DynamicPowerManagement=0 \
  NVreg_InitializeSystemMemoryAllocations=0 \
  NVreg_RegistryDwords="ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1;EnableResizableBar=1;RM64KBBAR1Mappings=1;RMForceStaticBar1=1"
```

## 4. PCIe Relaxed Ordering (`NVreg_EnablePCIERelaxedOrderingMode=0`)

**PCIe Relaxed Ordering was OFF (`NVreg_EnablePCIERelaxedOrderingMode=0`) for every
production release and benchmark**, including both the earlier `gb202-tp9-202611220106`
(`137.74 wall tok/s` single-request run) and the current `gb202-tp9-202611290705` release.

When `NVreg_EnablePCIERelaxedOrderingMode=1` was explicitly tested on this AM5 +
dual-PEX880xx rig (NVIDIA Open RM `595.99.02`, matched 250 W cap):

1. **Zero P2P collective gain (0.99×–1.02×), −14.2% regression on `ring9_bidir`:**
   - `TP9 AllReduce` BF16 CUDA-graph replay: `1×7168` `5.76 → 5.66 µs` (`1.02×`), `4×7168` `10.69 → 10.61 µs` (`1.01×`), `16×7168` `29.53 → 29.55 µs` (`1.00×`), `32×7168` `64.56 → 64.55 µs` (`1.00×`), `256×7168` `661.5 → 661.8 µs` (`1.00×`), `1024×7168` `2788.8 → 2783.1 µs` (`1.00×`).
   - `DmaAllReduce bf16-direct (4608×7168)`: `6269.8 → 6262.1 µs` (`1.00×`).
   - `PCIe CE ring9_bidir (16 MB/pair)`: `227.80 → 195.53 GB/s` (**−14.2%**).
2. **Severe GPU→Host D2H and CUDA-event reordering on AM5 + dual PEX880xx:**
   - Although GPU-to-GPU P2P VRAM results stayed 3,600/3,600 bit-exact, `cuMemcpyDtoHAsync`
     to pinned host memory raced past completion signals (`114–270 / 1,800` torn or all-zero
     host reads), and even pure local CUDA graphs with zero P2P produced negative
     `cudaEventElapsedTime` on `44–45 / 270` samples across all 9 GPUs.
   - Flare's native server immediately aborted on the first request because peer ranks read
     all-zero `CompletionRecord` structs from pinned host RAM after the copy event fired.

Therefore, keep `NVreg_EnablePCIERelaxedOrderingMode=0` (default) on AM5 / PEX880xx hosts.

## 5. Optional Hardware PCIe Multicast (`B12X_PCIE_MCAST`)

The reference deployment uses Broadcom PEX88096 hardware PCIe multicast
(`B12X_PCIE_MCAST=1`) across 24 switch ports (`enabled_ports=24`) via:
- `flashinfer/experimental/b12x/comm/pcie/_mcast_pex88096.py`
- `helios/src/runtime_package/pcie_mcast.rs`
- `/usr/local/sbin/pcie-mcast-ctl` (reference copy in [`scripts/pcie-mcast-ctl.py`](../scripts/pcie-mcast-ctl.py))
- `systemd/40-pcie-mcast.conf` (`CAP_SYS_RAWIO`, `CAP_DAC_OVERRIDE`, `CAP_SYS_ADMIN`, `LimitMEMLOCK=infinity`)

**For other 9-GPU rigs (recommended default):**
- Leave `B12X_PCIE_MCAST=0` (default in `scripts/export.sh`).
- The exported package omits `pcie-mcast-aperture` and `pcie-mcast-recv`, uses direct
  BAR1 P2P + DMA ring collectives, and runs without `/dev/mem`, without
  `pcie-mcast-ctl`, and without elevated Linux capabilities.

## 6. CPU Affinity Note (`FLARE_DISABLE_CCD_PIN`)

Commit `489e7970` (`helios/src/execution/threaded.rs`) pins rank control threads
`0..8` to Linux logical CPUs `[0, 1, 2, 3, 4, 5, 6, 7, 16]` (CCD0 on a 16-core /
32-thread Ryzen 9 7950X) to avoid cross-CCD Infinity Fabric hops. On Intel, EPYC,
Threadripper, or other CPU layouts, export `FLARE_DISABLE_CCD_PIN=1` when running
`flare run`.
