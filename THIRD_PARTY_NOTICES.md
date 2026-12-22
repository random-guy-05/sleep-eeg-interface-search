# Third-party resources

The pretrained model, underlying Human Sleep Project/PhysioNet data, Python dependencies and IEEE authoring template are separate works with their own terms. This release does not include pretrained model weights, individual-level data or IEEE template assets.

- Model: https://github.com/bdsp-core/philosophers-stone (repository identifies CC BY-NC 4.0 for its software/assets; consult the actual upstream license and checkpoint terms).
- Data and outcome definition: https://moody-challenge.physionet.org/2026/ and applicable Human Sleep Project access/data agreements.
- Published model-development manifests: https://github.com/bdsp-core/philosophers-stone/tree/master/paper/provenance . Linked by source and checksums, not redistributed with patient outcomes.
- IEEE Access template, delivered separately to the authors: https://ieeeaccess.ieee.org/authors/submission-guidelines/ . Downloaded official May 13, 2026 template; original class/fonts retained.
- NumPy, pandas, SciPy, scikit-learn, PyArrow, Matplotlib, PyYAML and other Python packages are installed by the package manager, not vendored as dependency source.

The release retains original research-code provenance and notices. It does not infer a license for previously unlicensed files or claim authorship of upstream model/data/template material.

## Study provenance

Arnav Mana and Ivan Habib reviewed the AI-assisted manuscript and accepted responsibility. They reported no external funding or conflicts and confirmed credentialed access under the Human Sleep Project data agreement. The source study's IRB approval does not extend to a separate review of this analysis. The authors obtained no separate review or exemption. The earlier version was accepted at the non-archival AgenticLS workshop.

Feature selection used GPT-6 Sol with medium reasoning effort and Codex CLI 0.155.1 and 0.158.0. The provider controlled sampling. The model had no access to held-out labels. A separate regression check used historical candidates and sealed labels. Those scores were excluded from prospective selection. The Claude pilot used a different controller after an MCP timeout.

The [published archive](https://github.com/random-guy-05/sleep-eeg-interface-search/releases/tag/ieee-access-v1) preserves the original files. The root checksum list describes an earlier snapshot. The archived versions of `run_trajectories.py` and `make_figures.py` differ from the [protocol freeze](agentic_search/runs/protocol_freeze.json). The archive cannot establish which versions originally ran.

The [PhysioNet template](https://github.com/physionetchallenges/python-example-2026) supplies the Challenge harness. Ivan Habib contributed the [alternative model](physionet-2026/mil/). The [main entry](physionet-2026/LICENSE) and [alternative entry](physionet-2026/mil/LICENSE) retain their licenses.
