# Contributing to Tiny-WarpGrid

Thank you for helping push **Local AI on $25–$60 single-board computers** forward!

We welcome pull requests for:
- New SBC board support & real-silicon benchmarks (Raspberry Pi 3/4/5/Zero 2W, KickPi, Banana Pi, Radxa, Orange Pi, Jetson Nano)
- New Home Hub integrations (Zigbee2MQTT, Home Assistant, Klipper/Moonraker, Chromecast/DLNA, Matter, Piper voices)
- Language packs & vocabulary-pruning recipes (ES, FR, DE, IT, JP, etc.)
- Documentation, translations, and bug fixes

---

## License & Contributor License Agreement (CLA)

Tiny-WarpGrid is distributed under the **PolyForm Noncommercial License 1.0.0**
(see [LICENSE](./LICENSE)). It is free for personal, hobbyist, educational, and
noncommercial use, while **all commercial use is reserved exclusively to
Eduardo Pin** unless covered by a separate written commercial license.

By submitting a pull request, patch, model recipe, documentation update, or any
other contribution to this repository, you agree to the following **Contributor
License Agreement (CLA)**:

1. **Original Work & Authority:** You represent that your contribution is your
   original creation (or that you hold all necessary legal rights to submit it)
   and does not infringe any third-party intellectual property.
2. **Perpetual License, Relicensing & Commercial Rights Grant:** You grant
   **Eduardo Pin** (the copyright holder and maintainer of Tiny-WarpGrid) a
   perpetual, worldwide, non-exclusive, royalty-free, irrevocable copyright and
   patent license to reproduce, prepare derivative works of, publicly display,
   publicly perform, sublicense, distribute, **relicense, and commercially sell
   or license** your contribution under the PolyForm Noncommercial License 1.0.0
   or any other open-source, source-available, or proprietary commercial license
   chosen by Eduardo Pin for current or future versions of Tiny-WarpGrid.
3. **No Obligation of Compensation:** Contributions are submitted voluntarily
   without expectation of royalties or revenue share, while full authorship
   credit remains preserved in Git commit history.
4. **Upstream WarpGrid Contributions:** Contributions targeting the core C++20
   WarpGrid inference engine itself should also be submitted upstream to
   [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid) under its
   Apache License 2.0 terms.

---

## Development Workflow

1. Fork `eduardopin/tiny-warpgrid` and create a focused branch from `main`.
2. Run the full stdlib test suite and schema grammar check locally (no GPU or SBC required):
   ```bash
   make test
   make check-schema
   make demo
   ```
3. Verify shell scripts have clean syntax:
   ```bash
   bash -n deploy/install.sh deploy/sbc-bootstrap.sh scripts/flash_sdcard.sh
   ```
4. **Zero secrets rule:** Never commit LAN IPs, Wi-Fi credentials, API tokens, device serial numbers, or personal hostnames.
5. Open a PR describing what changed, what board you tested on (if applicable), and include before/after numbers for any performance claim.

## Submitting Board Benchmarks

Have a Raspberry Pi 5, Orange Pi 5, Radxa Rock 5B, or Banana Pi? Run:
```bash
python3 scripts/bench_dogfood.py
```
and open a **Board Benchmark Report** issue so we can add your board to `docs/SUPPORTED_BOARDS.md`!
