# 双卡按层切脚本 / Layer-Split Harness

These scripts reproduce the two-process, two-card `Qwen4-35B-A3B` layer-split setup on **2 × Intel Arc A770 (16 GB)**. They are Windows PowerShell / Python helpers and assume the local layout used during development:

- repo root: `C:\Aila\src`
- built binaries: `C:\Aila\src\build\AilaWorker.exe`, `C:\Aila\src\build-server\AilaServer.exe`
- model directory: `C:\Aila\models\Qwen4-35B-A3B-BNB-NF4` (junction to `E:\AI\models\...` is fine)

If your paths differ, edit the path variables at the top of the script before running. Outputs are written under `C:\Aila\src` by default and are ignored by `.gitignore`.

| Script | Purpose |
|---|---|
| `lsrun.ps1` | Bounded layer-split smoke / request harness with a hard timeout |
| `lsmb.ps1` | Two-process layer-split prefill benchmark (starts peer then primary and sends one request) |
| `lsmbdec.ps1` | Layer-split decode benchmark (`-mode ls` / `sc`, optional MTP / overlap / suffix) |
| `cc.ps1` | Single-process long-context chat / QSA-selector harness |
| `pfx.ps1` | Prefix-reuse probe (same long prompt sent twice, reports cached tokens) |
| `bench_decode.py` | Minimal streaming `/v1/chat/completions` decode client |
| `bench_reuse.py` | Repeated-paragraph long-context prompt client |
| `dual_bench.py` | Concurrent benchmark against two server ports (`solo` / `pair`) |

## Typical commands

```powershell
# 512K prefill smoke benchmark through the two-process layer split
pwsh -File tools/layer-split/lsmb.ps1 -tag demo -ctx 524288 -repeat 21300 -maxNew 1

# 512K decode benchmark with MTP enabled
pwsh -File tools/layer-split/lsmbdec.ps1 -tag dec512 -ctx 524288 -repeat 21300 -maxNew 64 -mtp
```

Key settings are documented in [docs/Dual_GPU_TP.md](../../docs/Dual_GPU_TP.md): primary runs layers `0..23` (`ONEAPI_DEVICE_SELECTOR=level_zero:0`), peer runs layers `24..39` (`AILA_Q4E_PEER_ROLE=1`, `level_zero:1`); the split point is controlled by `AILA_Q4E_LAYER_SPLIT=24` and the handoff uses the shared-memory mailbox `AILA_Q4E_LS_MAILBOX=mb0`.