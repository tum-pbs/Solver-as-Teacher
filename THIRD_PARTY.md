# Third-party source

SaT-owned code is MIT licensed (see `LICENSE`). This grant does not replace the terms of bundled upstream source.

`solver_teacher/_vendor/models/` contains only the runtime files needed to build the supported student. Upstream training systems, datasets, notebooks, alternate architectures and checkpoints are not included. File hashes of the bundled files are listed in `_vendor/manifest.json`.

| Component | Upstream | License |
| --- | --- | --- |
| P3D | https://github.com/tum-pbs/pde-transformer/tree/p3d-dev | [Apache-2.0](solver_teacher/_vendor/models/p3d/LICENSE.txt) |

Local packaging edits keep only imported runtime modules and remove script-mode architecture demos; edited files carry a note in their first line. SaT wrapper imports resolve these files relative to the installed package.

The Exponax teacher is an external dependency installed through the `solver` extra and is not bundled.
