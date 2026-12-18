# Optional upstream source checkouts

Third-party repositories are obtained separately and are not copied into this repository.

The H3 perturbation adapter expects [VLM-RobustBench](https://github.com/saxenarohit/vlm_robustbench) at `third_party/vlm_robustbench`. For a new installation:

```bash
git clone https://github.com/saxenarohit/vlm_robustbench.git third_party/vlm_robustbench
git -C third_party/vlm_robustbench checkout 8bc793d1649e574e000f91c59cb6ce7432c95073
```

This is the `upstream_commit` pinned in `evaluation/h3/configs/stability.json`. Review the upstream terms before use or redistribution.

The `magenta_rt/_vendor/sequence-layers` submodule is managed separately by the root `.gitmodules`; initialize it with `git submodule update --init --recursive` when setting up MRT2.
