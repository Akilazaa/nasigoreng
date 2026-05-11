/*
 * OpenClMiner — multi-GPU orchestrator.
 *
 * Spawns one C binary process per GPU device. Each process mines an
 * independent nonce sub-space (offset = device_index * 2^48) so two
 * GPUs never hash the same nonce. The first child to emit "found" wins:
 * its result is returned and all sibling children are killed.
 *
 * Hashrate progress is aggregated — caller's onProgress callback receives
 * the SUM of hashrates across all live children, so the displayed value
 * already reflects the full multi-GPU throughput.
 */

const fs = require("fs");
const path = require("path");
const { spawn, spawnSync } = require("child_process");

/* Per-device nonce sub-space offset. 2^48 ≈ 281T nonces, plenty of headroom
 * even at 10 GH/s for hours of mining without sub-space exhaustion. */
const PER_DEVICE_NONCE_OFFSET = 1n << 48n;
const U64_MASK = (1n << 64n) - 1n;

class OpenClMiner {
  constructor({ binary, batchSize, onProgress, deviceLimit }) {
    this.binary = binary || defaultBinary();
    this.batchSize = batchSize;
    this.onProgress = onProgress;
    this.deviceLimit = (deviceLimit && deviceLimit > 0) ? deviceLimit : null;
    this.children = [];
    this._cachedDevices = null;
  }

  available() {
    return fs.existsSync(this.binary);
  }

  /* Synchronously enumerate GPU devices via --list-devices flag.
   * Caches result so repeated calls are cheap. */
  listDevices() {
    if (this._cachedDevices) return this._cachedDevices;
    if (!this.available()) {
      throw new Error(`OpenCL miner belum dibuild: ${this.binary}`);
    }
    const result = spawnSync(this.binary, ["--list-devices"], { encoding: "utf8" });
    if (result.error) {
      throw new Error(`--list-devices spawn failed: ${result.error.message}`);
    }
    if (result.status !== 0) {
      const stderr = (result.stderr || "").trim();
      throw new Error(`--list-devices exit ${result.status}: ${stderr || "no stderr"}`);
    }
    const lines = (result.stdout || "").trim().split(/\r?\n/).filter(Boolean);
    if (lines.length === 0) {
      throw new Error("--list-devices produced no output");
    }
    let parsed;
    try {
      parsed = JSON.parse(lines[lines.length - 1]);
    } catch (e) {
      throw new Error(`--list-devices output not JSON: ${e.message}\n${result.stdout}`);
    }
    if (!parsed.count || parsed.count <= 0) {
      throw new Error("No OpenCL GPU device detected by binary");
    }
    this._cachedDevices = parsed;
    return parsed;
  }

  /* How many GPUs will actually be used (after applying deviceLimit). */
  effectiveDeviceCount() {
    const info = this.listDevices();
    if (this.deviceLimit && this.deviceLimit < info.count) return this.deviceLimit;
    return info.count;
  }

  search({ challenge, difficulty }) {
    if (!this.available()) {
      throw new Error(`OpenCL miner belum dibuild: ${this.binary}`);
    }

    const info = this.listDevices();
    const useCount = this.effectiveDeviceCount();
    const diffHex = difficultyHex(difficulty);
    const startNonce = randomU64();

    return new Promise((resolve, reject) => {
      const lastHashrate = new Array(useCount).fill(0);
      const childErrors = new Array(useCount).fill("");
      let totalHashes = 0n;
      let resolved = false;
      let liveCount = useCount;

      const cleanupAll = () => {
        for (const c of this.children) {
          try { c.kill(); } catch (_) { /* ignore */ }
        }
        this.children = [];
      };

      const fireProgress = () => {
        if (!this.onProgress) return;
        const sum = lastHashrate.reduce((a, b) => a + b, 0);
        this.onProgress({
          backend: "opencl",
          hashes: totalHashes,
          hashrate: sum,
          devices: useCount,
          perDevice: lastHashrate.slice()
        });
      };

      for (let idx = 0; idx < useCount; idx++) {
        const baseNonce = (startNonce + (BigInt(idx) * PER_DEVICE_NONCE_OFFSET)) & U64_MASK;
        const args = [
          challenge,
          diffHex,
          this.batchSize.toString(),
          idx.toString(),
          baseNonce.toString()
        ];
        const child = spawn(this.binary, args, { stdio: ["ignore", "pipe", "pipe"] });
        this.children.push(child);

        child.stderr.on("data", (chunk) => {
          childErrors[idx] += chunk.toString();
        });

        let stdoutBuf = "";
        child.stdout.on("data", (chunk) => {
          stdoutBuf += chunk.toString();
          let nl;
          while ((nl = stdoutBuf.indexOf("\n")) !== -1) {
            const line = stdoutBuf.slice(0, nl).trim();
            stdoutBuf = stdoutBuf.slice(nl + 1);
            if (!line) continue;
            let msg;
            try { msg = JSON.parse(line); } catch (_) { continue; }

            if (msg.type === "progress") {
              totalHashes += BigInt(msg.hashes);
              lastHashrate[idx] = Number(msg.hashrate) || 0;
              fireProgress();
            } else if (msg.type === "found" && !resolved) {
              resolved = true;
              cleanupAll();
              resolve({
                backend: "opencl",
                nonce: msg.nonce,
                hash: msg.hash,
                hashes: totalHashes.toString(),
                devices: useCount,
                foundOnIndex: msg.index ?? idx,
                deviceName: info.devices[msg.index ?? idx] || "<unknown>"
              });
            } else if (msg.type === "info") {
              /* Per-child startup announce — silent here, miner.js logs the list. */
            }
          }
        });

        child.on("error", (err) => {
          if (resolved) return;
          childErrors[idx] += `[spawn-error] ${err.message}\n`;
          liveCount--;
          if (liveCount === 0) {
            cleanupAll();
            reject(new Error(`All ${useCount} OpenCL child processes failed:\n${formatErrors(childErrors)}`));
          }
        });

        child.on("close", (code) => {
          if (resolved) return;
          liveCount--;
          if (code !== 0) {
            childErrors[idx] += `[exit ${code}]\n`;
          }
          if (liveCount === 0 && !resolved) {
            cleanupAll();
            reject(new Error(`All ${useCount} OpenCL child processes exited without solution:\n${formatErrors(childErrors)}`));
          }
        });
      }
    });
  }

  stop() {
    for (const c of this.children) {
      try { c.kill(); } catch (_) { /* ignore */ }
    }
    this.children = [];
  }
}

function defaultBinary() {
  const exe = process.platform === "win32" ? "hash256-opencl.exe" : "hash256-opencl";
  return path.join(__dirname, "..", "bin", exe);
}

function difficultyHex(value) {
  return `0x${BigInt(value).toString(16).padStart(64, "0")}`;
}

/* Random u64 via two u32 random draws. Math.random is not crypto-grade but
 * is sufficient for nonce sub-space initialization (collisions across miners
 * sharing a wallet are wasted work, not a security issue). */
function randomU64() {
  const hi = BigInt(Math.floor(Math.random() * 0x100000000));
  const lo = BigInt(Math.floor(Math.random() * 0x100000000));
  return ((hi << 32n) | lo) & U64_MASK;
}

function formatErrors(errs) {
  return errs.map((e, i) => e ? `  GPU#${i}: ${e.trim()}` : `  GPU#${i}: <no error captured>`).join("\n");
}

module.exports = {
  OpenClMiner
};
