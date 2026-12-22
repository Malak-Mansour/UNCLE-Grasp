# Runtime assets: sources, sizes, and verification

A public code link is not necessarily a licensed redistribution right. This page distinguishes verified downloads from local-only reference checksums. **Do not treat an unverified URL as a downloadable checkpoint.**

Use [`ASSET_CHECKSUMS.sha256`](ASSET_CHECKSUMS.sha256) and [`scripts/verify_asset_checksums.py`](../scripts/verify_asset_checksums.py) to verify files after obtaining them. The hashes were measured from the author's local reference copies. The simulation's referenced USD/texture dependencies are not all represented by one scene file.

| Asset | Required location | Size in local reference | Download/source status | SHA-256 |
| --- | --- | ---: | --- | --- |
| SAM 2 small checkpoint (the version expected by this checkout) | `src/strawberry_detector/resource/sam2_hiera_small.pt` | 184,309,650 bytes | [Official Meta download](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt) — direct download, Apache-2.0 project; preserve its license/notice. | `95949964d4e548409021d47b22712d5f1abf2564cc0c3c765ba599a24ac7dce3` |
| Project YOLO weights | `src/strawberry_detector/resource/yolo_model.pt` | 52,015,883 bytes | Included in this repository; [raw file](https://github.com/Malak-Mansour/UNCLE-Grasp/raw/refs/heads/main/src/strawberry_detector/resource/yolo_model.pt). Check the checkpoint's embedded Ultralytics/AGPL metadata and training-data rights before redistributing elsewhere. | `f5deff72527188a5c4392f44836db0e4268c2d5012aab7a1235fd90e9ba830bd` |
| PointAttN custom MC/no-occlusion checkpoint | `$UNCERTAINTY_GRASPING_ROOT/PointAttN-Modified_uncertainty/log/PointAttN_baseline_cd_matching_f1_MC_no_occ_cd_debug_pcn/best_f1_network.pth` | 146,744,530 bytes | **No verified public download found.** The external [model-code repository](https://github.com/Malak-Mansour/Uncertainty_aware_grasping/tree/main/PointAttN-Modified_uncertainty) documents training and links upstream PointAttN benchmark weights, but those are not this custom strawberry checkpoint. A release/approved host URL and redistribution permission are still needed. | `cc9f2b8998c00edf83d0945d77abd28e15f36533a32b2499acb7c01b6041bfbb` |
| Custom Contact-GraspNet checkpoint | `$UNCERTAINTY_GRASPING_ROOT/contact_graspnet_pytorch/contact_graspnet_pytorch/checkpoints/contact_graspnet/checkpoints/model.pt` | 26,628,146 bytes | **No verified public download found.** This checkout's `.gitignore` excludes `*.pt`; external [Contact-GraspNet code](https://github.com/Malak-Mansour/Uncertainty_aware_grasping/tree/main/contact_graspnet_pytorch) says weights are included upstream, but the path tested for this exact file returned HTTP 404. The upstream [NVlabs project](https://github.com/NVlabs/contact_graspnet) is a source/reference, not a confirmed byte-identical substitute for this PyTorch checkpoint. | `39fc3439d5814043ba64e0715c127c2e8aca6ea376c22614e11af1bc89317762` |
| Isaac Sim scene | `$UNCLE_CONTENT_ROOT/5_strawberries_0.0.usda` plus all referenced content | 3,107,813,225 bytes for the USD alone | **No public download/complete asset bundle found.** The complete local content tree is very large and contains referenced models/textures. A single USD file is not sufficient. Host a curated, license-cleared bundle and pin its version before claiming a fresh-user reproduction. | `dddf9b0c1b833c1d2769714a490068bae68b798a1f01d9ec410ac411512dc59c` |
| Isaac scene runner | `$UNCLE_CONTENT_ROOT/script/run_sim.py` | 12,251 bytes | Only present in the local external content directory; no standalone public bundle/release found. | `aef7f971c40770efe0a1bd063551053d9a71a8c35a61ce38be5aca2ff2a32025` |

## Download SAM 2

From the repository root, the main README's `curl` command downloads the official checkpoint. Verify it afterward:

```bash
sha256sum src/strawberry_detector/resource/sam2_hiera_small.pt
```

Expected SHA-256: `95949964d4e548409021d47b22712d5f1abf2564cc0c3c765ba599a24ac7dce3`.

## Required before release completeness

The custom PointAttN checkpoint, the exact PyTorch Contact-GraspNet checkpoint, and a dependency-complete scene bundle need author-approved, stable, public download locations. Once approved, add each URL, version, license/attribution, byte size, checksum, and extraction/layout instructions. GitHub release assets have a per-file size limit; the current single USD exceeds 2 GiB and must not be uploaded as one release asset. Split a curated bundle into verified parts or use approved object storage/archive hosting, preserving referenced relative paths.
