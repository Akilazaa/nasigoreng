# HASH256 Multi-GPU CLI Miner (Node.js + C)

CLI miner untuk HASH256 token (`0xAC7b5d06fa1e77D08aea40d46cB7C5923A87A0cc`) di Ethereum mainnet. Mendukung **multi-GPU OpenCL** dispatch — 1 process Node.js, 1 wallet, semua GPU di sistem dipakai paralel.

## Fitur Utama

- **Multi-GPU otomatis** — enumerate semua OpenCL GPU device, spawn 1 child process per GPU dengan nonce sub-space non-overlapping (offset 2^48 per device). Hashrate di-aggregate.
- **CPU fallback** — kalau GPU gagal init (driver tidak ada / OpenCL belum terpasang), otomatis pakai CPU worker threads.
- **EIP-1559 gas tuning** — `PRIORITY_FEE_GWEI` env var. Auto-estimate gas limit.
- **Native C binary** — kernel OpenCL di-compile sekali ke `bin/hash256-opencl`, dipanggil via `child_process.spawn`. Tidak butuh native npm addon (lebih portable).
- **Vast.ai ready** — script `scripts/setup-vastai.sh` otomatis install semua dependency dan build.

## Expected Performance

| Hardware | Hashrate (per GPU) | Notes |
|---|---|---|
| RTX 3060 | ~700 MH/s | |
| RTX 3070 | ~1.4 GH/s | |
| RTX 3090 | ~2.0 GH/s | |
| RTX A5000 | ~1.9 GH/s | workstation |
| RTX 4070 | ~1.8 GH/s | |
| **RTX 4080** | **~2.7 GH/s** | tested |
| RTX 4090 | ~5.0 GH/s | |
| RTX 5090 | ~7.5 GH/s | |
| CPU (16-core) | ~20 MH/s | fallback |

Multi-GPU hashrate = **sum of all devices** (linear scaling — Keccak compute-bound, ngga PCIe-bound).

## Peringatan

- Mining di Ethereum mainnet butuh ETH untuk gas.
- **JANGAN pakai private key wallet utama**. Bikin wallet baru khusus mining.
- **JANGAN commit `.env`**. `.gitignore` udah handle.
- Verifikasi kontrak: `https://etherscan.io/address/0xAC7b5d06fa1e77D08aea40d46cB7C5923A87A0cc`

---

## Quick Start: Vast.ai (Multi-GPU)

Sewa Vast.ai instance dengan template **`nvidia/cuda:12.x-devel-ubuntu22.04`** dan ≥ 1 GPU NVIDIA (rekomendasi multi-GPU: 2-4× RTX 4080/4090/A5000).

```bash
# 1. SSH ke Vast.ai
# 2. Clone repo + jalanin auto-setup
git clone https://github.com/USERNAME/REPO_KAMU.git
cd REPO_KAMU
bash scripts/setup-vastai.sh

# 3. Edit .env, isi PRIVATE_KEY
nano .env

# 4. Run di tmux
tmux new -s miner
npm start

# Detach: Ctrl+B lalu D
# Attach: tmux attach -t miner
```

Setup script otomatis:
- Install dependencies (`build-essential`, `ocl-icd-opencl-dev`, `clinfo`, `tmux`, Node.js 20.x)
- Konfigurasi NVIDIA OpenCL ICD (`/etc/OpenCL/vendors/nvidia.icd`)
- Verifikasi GPU + OpenCL detection (multi-device)
- `npm install` semua dependency Node.js
- Build OpenCL binary (`sh scripts/build-opencl.sh`)
- Test `--list-devices` untuk konfirmasi semua GPU detect

---

## Install Manual

### Linux (Ubuntu/Debian)

```bash
# System dependencies
sudo apt update
sudo apt install -y build-essential ocl-icd-opencl-dev clinfo

# (NVIDIA) Pastikan driver + ICD aktif
# Cek: nvidia-smi (must show your GPUs)
# Cek: clinfo -l (must show OpenCL devices)

# Clone + install
git clone https://github.com/USERNAME/REPO_KAMU.git
cd REPO_KAMU
npm install

# Build OpenCL binary
sh scripts/build-opencl.sh

# Setup .env
cp .env.example .env
nano .env  # isi PRIVATE_KEY

# Run
npm start
```

### Windows

Install salah satu:
- MSYS2/MinGW + OpenCL SDK, atau
- Visual Studio Build Tools + OpenCL SDK dari vendor GPU

```powershell
git clone https://github.com/USERNAME/REPO_KAMU.git
cd REPO_KAMU
npm install
npm run build:opencl

copy .env.example .env
notepad .env

npm start
```

---

## Environment Variables

Lihat [`.env.example`](./.env.example) untuk dokumentasi lengkap. Ringkasannya:

| Var | Default | Keterangan |
|---|---|---|
| `PRIVATE_KEY` | _(wajib)_ | **WAJIB**. Wallet mining (64 hex, prefix 0x). |
| `RPC_URL` | `https://ethereum-rpc.publicnode.com` | Endpoint Ethereum mainnet. |
| `MINER_BACKEND` | `auto` | `auto` / `opencl` / `cpu`. |
| `GPU_BATCH_SIZE` | `67108864` | Nonces/dispatch per GPU (67M). |
| `GPU_DEVICE_LIMIT` | _(all)_ | Batas jumlah GPU yang dipakai. |
| `OPENCL_MINER_BIN` | `./bin/hash256-opencl` | Custom path binary. |
| `CPU_WORKERS` | _(cores-1)_ | Banyak CPU thread (fallback mode). |
| `CPU_BATCH_SIZE` | `50000` | Nonces per CPU batch. |
| `PRIORITY_FEE_GWEI` | `2` | Tip ke validator (EIP-1559). |
| `KEEP_MINING` | `true` | Set `false` buat berhenti setelah 1 mint. |

---

## Mode Run

```bash
# Auto (default) — GPU dulu, fallback CPU kalau gagal
npm start

# Wajib GPU (error kalau GPU gagal)
npm run start:gpu

# CPU only
npm run start:cpu

# Stop setelah 1 mint sukses
node miner.js --once

# Limit ke 2 GPU saja (dari 4 yang detected)
node miner.js --gpu-devices 2

# Naikin batch GPU ke 128M (kalau util < 90%)
node miner.js --gpu-batch 134217728

# Check state kontrak dulu (tanpa run miner)
npm run check
```

---

## Tuning untuk Multi-GPU

Setelah miner jalan, monitor saturasi GPU di tmux pane lain:

```bash
tmux new -s monitor
watch -n 2 'nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used --format=csv,noheader'
```

**Target**:
- GPU util ≥ **95%** di semua device
- Power draw ≈ TGP tiap GPU (RTX 4080 = 320W)

Kalau util < 90%:
```bash
# Naikin batch per GPU
node miner.js --gpu-batch 134217728   # 128M
node miner.js --gpu-batch 268435456   # 256M
```

Kalau out-of-memory atau process hang:
```bash
node miner.js --gpu-batch 33554432    # 32M
node miner.js --gpu-batch 16777216    # 16M
```

---

## Output Saat Multi-GPU Aktif

Startup:
```
Wallet: 0x6b71...73bD
Contract: 0xAC7b5d06fa1e77D08aea40d46cB7C5923A87A0cc
Backend: auto
...
OpenCL binary: /root/hash256-mine/bin/hash256-opencl
GPU devices detected: 4
   [0] NVIDIA RTX A5000
   [1] NVIDIA RTX A5000
   [2] NVIDIA RTX A5000
   [3] NVIDIA RTX A5000
GPU batch per device: 67108864 nonces/dispatch
Combined dispatch: 268435456 nonces/round across 4 GPU(s)

opencl x4 7.50 GH/s | 1234567... hashes
```

Saat solusi ditemukan:
```
FOUND via opencl on GPU#2 (NVIDIA RTX A5000)
Nonce: 12345678...
Hash: 0xabcd...
TX sent: 0x...
Success block: ...
```

`nvidia-smi`:
```
0, 95 %, 228 W
1, 96 %, 230 W
2, 95 %, 229 W
3, 96 %, 230 W
```

---

## Security

- **JANGAN commit `.env`** ke git. `.gitignore` udah handle.
- **JANGAN pakai wallet utama** untuk mining. Bikin wallet baru, top up 0.05-0.15 ETH.
- **VPS = trust pihak ketiga**. Operator Vast.ai punya akses fisik ke disk + RAM. Sweep saldo HASH ke wallet utama secara berkala.
- **RPC publik bisa di-MITM atau rate-limit**. Pakai Alchemy/Infura/MEV Blocker punya sendiri.
- **Mainnet mining = probabilistik**. Pertimbangkan `currentDifficulty()` × hashrate-mu vs expected reward × harga HASH. Hentikan kalau cost > expected reward.

---

## Troubleshooting

### `OpenCL miner belum ada`
Binary belum dibuild. Run:
```bash
sh scripts/build-opencl.sh    # Linux
npm run build:opencl          # Windows
```

### `--list-devices exit 1: no OpenCL GPU device found`
Driver OpenCL atau ICD belum konek. Fix:
```bash
nvidia-smi              # cek driver
clinfo -l               # cek OpenCL detection
echo "libnvidia-opencl.so.1" > /etc/OpenCL/vendors/nvidia.icd
```

### Salah satu GPU tidak dipakai
- Cek `clinfo -l` — pastikan semua GPU muncul di OpenCL device list.
- Cek `GPU_DEVICE_LIMIT` env var — pastikan tidak di-set lebih rendah dari jumlah GPU.
- Cek child process error: kalau ada GPU error spesifik, akan muncul di stderr saat miner start.

### `Transaction reverted (status=0)` / `InsufficientWork`
Tx kalah race dengan miner lain, atau epoch sudah berganti. Naikin priority fee:
```bash
PRIORITY_FEE_GWEI=10 npm start
```

### `insufficient funds`
Wallet kehabisan ETH untuk gas. Top up minimal 0.05 ETH.

### `GenesisNotComplete`
Kontrak belum buka mining. Tunggu, jangan run miner (akan revert).

### Hashrate jauh dari expected
- Cek `nvidia-smi` — pastikan semua GPU util ≥ 95%.
- Naikin `GPU_BATCH_SIZE` (default 67M → coba 128M atau 256M).
- Pastikan thermal throttling tidak terjadi (cek `power.draw` ≈ TGP).
- Multiple Vast.ai instance VPS-nya bisa lambat karena shared host — coba host lain.

---

## Architecture (untuk yang penasaran)

```
miner.js                           (orchestrator JS)
  └── findSolution()
        └── OpenClMiner.search()   (lib/opencl-miner.js — multi-process manager)
              ├── spawn bin/hash256-opencl --list-devices  (sync, detect N GPUs)
              ├── spawn bin/hash256-opencl <args> 0 <baseN+0>  (child 1: GPU#0)
              ├── spawn bin/hash256-opencl <args> 1 <baseN+2^48>  (child 2: GPU#1)
              ├── spawn bin/hash256-opencl <args> 2 <baseN+2*2^48>  (child 3: GPU#2)
              └── spawn bin/hash256-opencl <args> 3 <baseN+3*2^48>  (child 4: GPU#3)

bin/hash256-opencl                 (native/hash256_opencl.c — single GPU C binary)
  └── enumerate_devices() → pick devices[device_index]
        └── OpenCL kernel loop: keccak256 dispatch
              └── stdout JSON lines: {"type":"progress",...} or {"type":"found",...}
```

Each child process emits progress JSON every ~0.5s. JS layer aggregates hashrates, displays combined throughput. First child to emit `{"type":"found",...}` wins — JS kills all sibling processes and returns the solution.

---

## License

MIT — risiko ditanggung sendiri. Tidak ada garansi profitabilitas.
