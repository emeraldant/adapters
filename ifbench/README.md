# IFBench adapter: run evidence

Results behind the IFBench adapter PR. Tasks were generated from commit `71c04c4` of `ifbench-adapter`.

| File | Contents |
| --- | --- |
| `oracle-299.jsonl` | Oracle run, one line per task: reward, strict and loose result, checker errors, exception |
| `oracle-299.png` | Harbor's summary for that run, rendered to an image from the saved terminal log |
| `oracle.yaml` | Config used (local paths shortened) |
| `nop-30.jsonl` | Negative control: Harbor's `nop` agent on every tenth task |

Harbor 0.28.0, Docker, images built from the adapter's own Dockerfile.
